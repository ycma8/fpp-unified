"""Summarize paired full- and limited-history runs on LIBERO-Mem."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .evaluation import summarize


def read_run(directory):
    settings = json.loads((directory / 'settings.json').read_bytes())
    history = settings.pop('history', None)
    status = json.loads((directory / 'status.json').read_bytes())
    rows = [json.loads(line) for line in (directory / 'trials.jsonl').read_bytes().splitlines()]
    per_task = Counter(row['task'] for row in rows)
    if status['status'] != 'complete' or per_task != {task: 20 for task in range(1, 11)}:
        raise ValueError(f'{directory}: expected all 200 completed LIBERO-Mem trials')
    summary = summarize(rows)
    saved_summary = json.loads((directory / 'summary.json').read_bytes())
    if summary != saved_summary:
        raise ValueError(f'{directory}: trial outcomes and recorded summary differ')
    trials = {(row['task'], row['episode']): row for row in rows}
    return settings, history, trials, summary


def compare(full_directory, window_directories):
    settings, history, full, full_summary = read_run(full_directory)
    if history is not None:
        raise ValueError('The reference run must use the full history')
    result = dict(checkpoint_sha256=settings['checkpoint_sha256'], weights=settings['weights'],
                  full=full_summary, windows={})
    cache_sources = set()
    for directory in window_directories:
        window_settings, history, window, summary = read_run(directory)
        if window_settings != settings or window.keys() != full.keys():
            raise ValueError(f'{directory}: checkpoint, rollout settings or trial IDs differ')
        if not history or history['replay'] != 'exact_window' or history['temporal_positions'] != 'absolute':
            raise ValueError(f'{directory}: expected exact-window replay with absolute positions')
        cache_sources.add(history['cache_source_sha256'])
        if len(cache_sources) != 1:
            raise ValueError(f'{directory}: cache implementation differs across windows')
        frames = history['frames']
        if frames in result['windows']:
            raise ValueError(f'{directory}: duplicate window size {frames}')
        full_only = window_only = both = 0
        for key, full_row in full.items():
            window_row = window[key]
            for field in ('init_sha256', 'seed', 'horizon', 'steps', 'subgoals_total'):
                if full_row[field] != window_row[field]:
                    raise ValueError(f'{directory}: different {field} for {key}')
            full_only += full_row['success'] and not window_row['success']
            window_only += window_row['success'] and not full_row['success']
            both += full_row['success'] and window_row['success']
        result['windows'][frames] = dict(
            summary=summary, full_only=full_only, window_only=window_only, both=both,
            neither=len(full)-full_only-window_only-both,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('full', type=Path)
    parser.add_argument('windows', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps(compare(args.full, args.windows), indent=2))


if __name__ == '__main__':
    main()
