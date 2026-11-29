"""Cache only the official training wrist RGB ranges with lossless compression."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlsplit, urlunsplit

import h5py
import numpy as np
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fpp.datasets import episode_directory
from fpp.range_io import RemoteHDF5, fetch_range
from scripts.download_icl import write_json


RETRYABLE_CURL_CODES = {5, 6, 7, 18, 22, 28, 35, 52, 55, 56, 92}


def wrist_ranges(data_root, episodes, interface, endpoint, range_index=None):
    for task in sorted({ep['task'] for ep in episodes}):
        rows = [ep for ep in episodes if ep['task'] == task]
        source = urlsplit(rows[0]['source_url'])
        mirror = urlsplit(endpoint)
        url = urlunsplit((mirror.scheme, mirror.netloc, source.path, source.query, ''))
        if range_index is not None:
            for ep in rows:
                offset = range_index[ep['cache']]['wrist_offset']
                if not 0 < offset <= ep['source_bytes'] - ep['rgb_bytes']:
                    raise ValueError(f'Invalid wrist range for {ep["cache"]}')
                yield ep, url, offset
            continue
        stream = RemoteHDF5(url, rows[0]['source_bytes'], data_root/f'metadata/task_{task:02d}',
                            interface=interface,direct=True)
        with h5py.File(stream, 'r') as handle:
            for ep in rows:
                obs = handle['data'][ep['episode']]['obs']
                front, wrist = obs['agentview_rgb'], obs['eye_in_hand_rgb']
                offset = wrist.id.get_offset()
                if (front.id.get_offset() != ep['rgb_offset'] or wrist.chunks is not None
                        or wrist.dtype != np.uint8 or wrist.shape != tuple(ep['rgb_shape'])
                        or offset is None or offset + ep['rgb_bytes'] > ep['source_bytes']):
                    raise ValueError(f'Unexpected wrist RGB layout for {task}:{ep["episode"]}')
                yield ep, url, offset


def cache_front_and_actions(ep, url, interface, data_root, info):
    directory = episode_directory(data_root, ep)
    fetch_range(url, ep['rgb_offset'], ep['rgb_bytes'], directory/'rgb.bin', ep['source_bytes'],
                interface=interface,direct=True)
    actions_path = directory/'actions.npy'
    if actions_path.is_file():
        actions = np.load(actions_path, allow_pickle=False)
    else:
        dtype = np.dtype(info['action_dtype'])
        if dtype.kind != 'f' or dtype.itemsize not in (4, 8):
            raise ValueError(f'Invalid raw action dtype: {dtype}')
        size = ep['length'] * 7 * dtype.itemsize
        raw = fetch_range(url, info['action_offset'], size, directory/'actions.download',
                          ep['source_bytes'], interface=interface,direct=True)
        actions = np.fromfile(raw, dtype=dtype).astype('<f4').reshape(ep['length'], 7)
        actions[actions[:, 6] == 0, 6] = -1
    if actions.shape != (ep['length'], 7) or hashlib.sha256(actions.tobytes()).hexdigest() != info['action_sha256']:
        raise ValueError(f'Actions differ from the original training cache: {actions_path}')
    if not actions_path.is_file():
        temporary = actions_path.with_suffix('.partial')
        with temporary.open('wb') as handle:
            np.save(handle, actions, allow_pickle=False)
        temporary.replace(actions_path)
        raw.unlink()


def cache_episode(job, root, interface, spare_bytes, data_root=None, range_index=None):
    ep, url, offset = job
    if data_root is not None:
        cache_front_and_actions(ep,url,interface,data_root,range_index[ep['cache']])
    target = episode_directory(root, ep)/'wrist.h5'
    if target.is_file():
        with h5py.File(target, 'r') as h:
            if (h['rgb'].shape != tuple(ep['rgb_shape']) or h.attrs['source_sha256'] != ep['source_sha256']
                    or h.attrs['source_offset'] != offset):
                raise ValueError(f'Existing wrist cache differs: {target}')
        return target.stat().st_size
    if shutil.disk_usage(root).free < spare_bytes + ep['rgb_bytes'] * 2:
        raise OSError(f'Insufficient free space for wrist cache and training checkpoints: {root}')
    raw = target.with_name('wrist.download')
    temporary = target.with_suffix('.partial')
    fetch_range(url, offset, ep['rgb_bytes'], raw, ep['source_bytes'], interface=interface,direct=True)
    with h5py.File(temporary, 'w') as h:
        h.attrs['source_sha256'] = ep['source_sha256']
        h.attrs['source_offset'] = offset
        data = np.memmap(raw, dtype='uint8', mode='r', shape=tuple(ep['rgb_shape']))
        try:
            h.create_dataset('rgb', data=data, chunks=(1, *data.shape[1:]),
                             compression='gzip', compression_opts=1, fletcher32=True)
        finally:
            del data
    temporary.replace(target)
    raw.unlink()
    return target.stat().st_size


def main(args):
    args.wrist_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.wrist_root/'prefetch.lock'), timeout=0):
        manifest = (args.data_root/'manifest.json').read_bytes()
        episodes = [ep for ep in json.loads(manifest)['episodes'] if ep['split'] == 'train']
        if len(episodes) != 861:
            raise ValueError('Complete official Mem training split required')
        status = dict(pid=os.getpid(), total_episodes=len(episodes), completed_episodes=0,
                      raw_bytes=0, compressed_bytes=0,
                      training_manifest_sha256=hashlib.sha256(manifest).hexdigest())
        range_index = None
        if args.range_index is not None:
            index = json.loads(args.range_index.read_bytes())
            range_index = index['ranges']
            if (index['training_manifest_sha256'] != status['training_manifest_sha256'] or
                    set(range_index) != {ep['cache'] for ep in episodes}):
                raise ValueError('Range index does not match the complete training split')
        if args.also_front and range_index is None:
            raise ValueError('Combined RGB/action prefetch requires --range-index')
        report = args.wrist_root/'status.json'
        write_json(report, dict(status, stage='indexing'))
        try:
            jobs = list(wrist_ranges(args.data_root, episodes, args.interface, args.endpoint, range_index))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for attempt in range(1, 9):
                    pending = {pool.submit(cache_episode, job, args.wrist_root, args.interface,
                                           args.reserve_gb * 10**9,
                                           args.data_root if args.also_front else None, range_index): job for job in jobs}
                    retry = []
                    try:
                        for future in as_completed(pending):
                            job = pending[future]
                            try:
                                size = future.result()
                            except subprocess.CalledProcessError as error:
                                if error.returncode not in RETRYABLE_CURL_CODES:
                                    raise
                                retry.append(job)
                                if len(retry) == 1 or len(retry) % 10 == 0:
                                    write_json(report, dict(status, stage='downloading', round=attempt,
                                               retry_pending=len(retry), last_curl_error=error.returncode))
                                continue
                            status['compressed_bytes'] += size
                            status['completed_episodes'] += 1
                            status['raw_bytes'] += job[0]['rgb_bytes']
                            if status['completed_episodes'] == 1 or status['completed_episodes'] % 10 == 0:
                                write_json(report, dict(status, stage='downloading', round=attempt,
                                           retry_pending=len(retry)))
                    except BaseException:
                        for future in pending:
                            future.cancel()
                        raise
                    if not retry:
                        break
                    if attempt == 8:
                        raise RuntimeError(f'{len(retry)} wrist trajectories failed after {attempt} rounds')
                    jobs = retry
                    delay = min(300, 30 * attempt)
                    write_json(report, dict(status, stage='retrying', round=attempt,
                               retry_pending=len(retry), retry_delay_seconds=delay))
                    time.sleep(delay)
            write_json(report, dict(status, stage='complete'))
        except BaseException as error:
            write_json(report, dict(status, stage='failed', error=repr(error)))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/mem')
    parser.add_argument('--wrist-root', type=Path, required=True)
    parser.add_argument('--interface', help='Optional physical IPv4 source address for a direct connection')
    parser.add_argument('--range-index', type=Path, help='Pinned training RGB and action offsets')
    parser.add_argument('--also-front', action='store_true', help='Download the matching front RGB and actions too')
    parser.add_argument('--endpoint', default='https://hf-mirror.com')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--reserve-gb', type=float, default=10)
    main(parser.parse_args())
