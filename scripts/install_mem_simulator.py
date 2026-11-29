"""Unpack pinned simulator source to a short Windows path and audit Python hashes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

import yaml


def main(a):
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.archive) as archive:
        for member in archive.infolist():
            relative = Path(*Path(member.filename).parts[1:])
            target = (root/relative).resolve()
            if not target.is_relative_to(root):
                raise ValueError('Unsafe archive member')
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
    expected = json.loads(a.hashes.read_text())
    matched, missing, changed = [], [], []
    for name, value in expected.items():
        path = root/name
        if not path.is_file():
            missing.append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() == value:
            matched.append(name)
        else:
            changed.append(name)
    audit = dict(matched=matched, missing=missing, changed=changed)
    if os.name == 'nt':
        dll = root/'thirdparty/robosuite/robosuite/utils/mujoco.dll'
        shutil.copy2(a.config.parent/'packages/mujoco/mujoco.dll', dll)
        macros = root/'thirdparty/robosuite/robosuite/macros_private.py'
        macros.write_text('# Windows uses configured GLFW rather than Linux EGL.\nMUJOCO_GPU_RENDERING = False\n')
        audit['runtime_additions'] = {str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in [dll,macros]}
    (root/'source-audit.json').write_text(json.dumps(audit, indent=2))
    a.config.mkdir(parents=True, exist_ok=True)
    benchmark = root/'libero/libero'
    config = dict(benchmark_root=str(benchmark), bddl_files=str(benchmark/'bddl_files'),
                  init_states=str(benchmark/'init_files'), datasets=str(root/'datasets'),
                  assets=str(benchmark/'assets'))
    (a.config/'config.yaml').write_text(yaml.safe_dump(config))
    print(json.dumps(dict(matched=len(matched), missing=missing[:20], changed=changed[:20],
                          config=str(a.config/'config.yaml')), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--hashes', type=Path, required=True)
    main(parser.parse_args())
