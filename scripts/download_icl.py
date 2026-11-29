"""Resume and verify the pinned raw ICL dataset without using the GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filelock import FileLock
import h5py


def write_json(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    for attempt in range(120):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 119:
                raise
            time.sleep(.05)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def download_command(curl, url, partial, proxy):
    command = [curl, '-4', '-sS', '-L', '--fail', '--retry', '3', '--retry-all-errors',
               '--retry-delay', '3', '--connect-timeout', '30', '--max-time', '7200',
               '--speed-limit', '1024', '--speed-time', '120', '-C', '-', '-o', str(partial)]
    environment = dict(os.environ)
    if proxy:
        command += ['--proxy', proxy]
    else:
        # Explicitly bypass proxies for redirects too, including inherited ALL_PROXY.
        command += ['--noproxy', '*', '--proxy', '']
        environment = {key: value for key, value in environment.items() if 'proxy' not in key.lower()}
    command.append(url)
    return command, environment


def download_task(task, source, raw_root, logs, proxy, curl, stride, capacity,
                  endpoint='https://huggingface.co', existing_root=None):
    target = raw_root / task['file']
    valid_target = (target.is_file() and target.stat().st_size == task['bytes']
                    and digest(target) == task['source_sha256'])
    if not valid_target and existing_root is not None:
        previous = existing_root / task['file']
        if previous.is_file() and previous.stat().st_size == task['bytes'] and digest(previous) == task['source_sha256']:
            target, valid_target = previous, True
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.partial')
    with FileLock(str(target) + '.lock', timeout=30):
        if not valid_target:
            for attempt in range(12):
                if partial.exists() and partial.stat().st_size > task['bytes']:
                    partial.unlink()
                if not partial.exists() or partial.stat().st_size != task['bytes']:
                    url = (f"{endpoint.rstrip('/')}/datasets/{source['source_repo']}/resolve/"
                           f"{source['source_revision']}/{quote(task['file'])}?download=true&attempt={int(time.time())}")
                    command, environment = download_command(curl, url, partial, proxy)
                    log = logs / (hashlib.sha256(task['file'].encode()).hexdigest()[:16] + '.log')
                    with log.open('a') as handle:
                        result = subprocess.run(command, stdout=handle, stderr=handle, env=environment,
                                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    if result.returncode:
                        time.sleep(min(60, 5 * (attempt + 1)))
                        continue
                if partial.stat().st_size == task['bytes'] and digest(partial) == task['source_sha256']:
                    partial.replace(target)
                    break
                partial.unlink(missing_ok=True)
            else:
                raise RuntimeError(f"Download failed after retries: {task['file']}")
        with h5py.File(target, 'r') as handle:
            lengths = [len(group['actions']) for group in handle['data'].values()]
        required = max(math.ceil((length - 1) / stride) + 1 for length in lengths)
        if min(lengths) < 2 or required > capacity:
            raise ValueError(f"ICL capacity check failed: {task['file']}: {required} > {capacity}")
        return dict(file=task['file'], local_file=str(target), bytes=task['bytes'], sha256=task['source_sha256'],
                    episodes=len(lengths), max_frames=max(lengths), max_observations=required)


def main(a):
    if a.workers < 1 or getattr(a, 'retry_rounds', 3) < 1:
        raise ValueError('Download workers and retry rounds must be positive')
    source = json.loads(a.source_manifest.read_text())
    a.raw_root.mkdir(parents=True, exist_ok=True)
    a.state.mkdir(parents=True, exist_ok=True)
    logs = a.state / 'files'
    logs.mkdir(exist_ok=True)
    curl = shutil.which('curl.exe' if os.name == 'nt' else 'curl')
    if not curl:
        raise RuntimeError('curl is required')
    remaining = sum(t['bytes'] for t in source['tasks'] if not any(
        root is not None and (root / t['file']).is_file() and (root / t['file']).stat().st_size == t['bytes']
        for root in [a.raw_root, a.existing_raw_root]))
    free = shutil.disk_usage(a.raw_root).free
    if free < remaining + a.reserve_gb * 10**9:
        raise OSError(f'Insufficient space: free={free / 1e9:.1f}GB; '
                      f'dataset remaining={remaining / 1e9:.1f}GB; reserve={a.reserve_gb}GB')
    completed, active, failures = {}, set(), {}
    cancelled = threading.Event()
    lock = threading.Lock()

    def report(stage='downloading', error=None):
        row = dict(stage=stage, pid=os.getpid(), total_tasks=len(source['tasks']),
                   network=dict(endpoint=a.endpoint, uses_proxy=bool(a.proxy)),
                   completed_tasks=len(completed), verified_bytes=sum(r['bytes'] for r in completed.values()),
                   total_bytes=sum(t['bytes'] for t in source['tasks']), active=sorted(active),
                   verified=list(completed.values()), error=error, updated_at=time.time())
        row['retry_pending'] = dict(failures)
        write_json(a.state / 'status.json', row)

    def run(task):
        if cancelled.is_set():
            return
        with lock:
            active.add(task['file'])
            report()
        try:
            result = download_task(task, source, a.raw_root, logs, a.proxy, curl, a.stride, a.capacity,
                                   a.endpoint, a.existing_raw_root)
        except RuntimeError as error:
            # A network failure must not discard progress or cancel unrelated task downloads.
            with lock:
                failures[task['file']] = repr(error)
                active.remove(task['file'])
                report()
            return
        except BaseException:
            cancelled.set()
            raise
        with lock:
            completed[task['file']] = result
            failures.pop(task['file'], None)
            active.remove(task['file'])
            report()
            print(json.dumps(dict(completed=len(completed), total=len(source['tasks']), **result)), flush=True)

    # Large training files first, detecting capacity issues early. Fetch test support as well.
    tasks = sorted(source['tasks'], key=lambda t: ('inverse_view' not in t['view'], -t['bytes']))
    try:
        report()
        pending = tasks
        for retry_round in range(getattr(a, 'retry_rounds', 3)):
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                for _ in pool.map(run, pending):
                    pass
            if not failures:
                break
            pending = [task for task in tasks if task['file'] in failures]
            report('retrying_failed_tasks')
            time.sleep(5)
        if failures:
            raise RuntimeError(f'{len(failures)} task downloads still failed; verified files retained')
        report('complete')
    except BaseException as error:
        with lock:
            report('failed', repr(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--existing-raw-root', type=Path, help='Reuse verified immutable files on another disk')
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--proxy')
    parser.add_argument('--endpoint', default='https://huggingface.co', help='Dataset host; no proxy unless explicitly supplied')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--retry-rounds', type=int, default=3)
    parser.add_argument('--reserve-gb', type=float, default=48)
    parser.add_argument('--stride', type=int, default=12)
    parser.add_argument('--capacity', type=int, default=64)
    main(parser.parse_args())
