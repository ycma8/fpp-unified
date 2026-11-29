"""Build the fixed LIBERO-Mem evaluation plan from the benchmark's raw exports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fpp_libero_mem.data import TASK_MIN_STEPS, strip_leading, task_number
from scripts.download_icl import digest, download_command, write_json


def main(a):
    source = json.loads((ROOT/'provenance/mem-sources.json').read_bytes())['datasets'][1]
    expected = json.loads((ROOT/'provenance/mem-evaluation.json').read_bytes())['trials']
    a.output.mkdir(parents=True, exist_ok=True)
    raw = a.output/'raw'
    raw.mkdir(exist_ok=True)

    def fetch(record):
        target = raw/record['path']
        if target.is_file() and digest(target) == record['sha256']:
            return target
        partial = target.with_suffix('.partial')
        url = (f"{a.endpoint}/datasets/{source['repository']}/resolve/{source['revision']}/"
               f"{record['path']}?download=true&probe={int(time.time())}")
        command, environment = download_command('curl', url, partial, None)
        subprocess.run(command, env=environment, check=True,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if partial.stat().st_size != record['bytes'] or digest(partial) != record['sha256']:
            raise ValueError(f'Initial-state export checksum differs: {target}')
        partial.replace(target)
        print(json.dumps(dict(downloaded=target.name, bytes=record['bytes'])), flush=True)
        return target

    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(fetch, source['files']))
    plan = []
    for path in sorted(paths, key=task_number):
        task = task_number(path)
        with h5py.File(path, 'r') as handle:
            keys = sorted(handle['data'], key=lambda key: int(key.rsplit('_', 1)[-1]))
            def state(key):
                group = handle['data'][key]
                return np.asarray(group['init_state'] if 'init_state' in group else group['states'][0], dtype=np.float64)
            training = {hashlib.sha256(state(key).tobytes()).hexdigest() for key in keys[:-20]}
            for key in keys[-20:]:
                initial = state(key)
                init_sha = hashlib.sha256(initial.tobytes()).hexdigest()
                if init_sha in training:
                    raise ValueError('Training/test state overlap')
                horizon = max(TASK_MIN_STEPS[task-1], len(strip_leading(handle['data'][key]['actions'][:])) + 20)
                plan.append(dict(task=task, episode=key, initial_state=initial.tolist(), init_sha256=init_sha,
                                 horizon=horizon, source=path.name))
    trial_metadata = [{key: value for key, value in row.items() if key != 'initial_state'} for row in plan]
    if trial_metadata != expected:
        raise ValueError('Evaluation trial IDs, initial-state hashes, or horizons differ from the fixed split')
    write_json(a.output/'plan.json', dict(trials=plan))
    print(json.dumps(dict(trials=len(plan), max_horizon=max(r['horizon'] for r in plan))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'data/mem-evaluation')
    parser.add_argument('--endpoint', default='https://huggingface.co')
    main(parser.parse_args())
