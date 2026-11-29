"""Compare the correct and wrong prompt conditions from evaluate_icl.py."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def read_run(directory, expected_condition):
    protocol = json.loads((directory / "protocol.json").read_bytes())
    if protocol.pop("condition") != expected_condition:
        raise ValueError(f"Expected condition {expected_condition!r} in {directory}")
    if (protocol["tasks"], protocol["trials_per_task"]) != (10, 50):
        raise ValueError(f"Expected the full Spatial Combination protocol in {directory}")

    trials = {}
    for line in (directory / "trials.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["task"], row["init_index"]
        if key in trials or not isinstance(row["success"], bool):
            raise ValueError(f"Duplicate trial or invalid outcome for {key} in {directory}")
        trials[key] = row
    summary = json.loads((directory / "summary.json").read_bytes())
    successes = sum(row["success"] for row in trials.values())
    if not summary["full_suite"] or (len(trials), successes) != (summary["trials"], summary["successes"]) or len(trials) != 500:
        raise ValueError(f"Incomplete trial records or inconsistent summary in {directory}")
    return protocol, trials


def compare(correct_dir, wrong_dir):
    protocol, correct = read_run(correct_dir, "correct")
    wrong_protocol, wrong = read_run(wrong_dir, "wrong")
    if protocol != wrong_protocol or correct.keys() != wrong.keys():
        raise ValueError("The two conditions must use the same checkpoint, protocol and trial IDs")
    tasks = sorted({task for task, index in correct})
    expected = {(task, index) for task in tasks for index in range(50)}
    if len(tasks) != 10 or correct.keys() != expected:
        raise ValueError("Expected 50 distinct initial states for each of 10 tasks")
    next_task = dict(zip(tasks, tasks[1:] + tasks[:1]))

    by_task = defaultdict(list)
    for (task, index), matched_row in correct.items():
        mismatched_row = wrong[task, index]
        for field in ("initial_state_sha256", "seed"):
            if matched_row[field] != mismatched_row[field]:
                raise ValueError(f"Different {field} for {task}, state {index}")
        demo_index = index % 10
        for row, support_task in ((matched_row, task), (mismatched_row, next_task[task])):
            if not row["support_id"].endswith(f"/{support_task}:demo_{demo_index}"):
                raise ValueError(f"Unexpected demonstration for {task}, state {index}")
        by_task[task].append((matched_row["success"], mismatched_row["success"]))

    per_task = [
        dict(task=task, trials=len(by_task[task]),
             correct_successes=sum(a for a, _ in by_task[task]),
             wrong_successes=sum(b for _, b in by_task[task]))
        for task in tasks
    ]
    n = len(correct)
    correct_n = sum(row["correct_successes"] for row in per_task)
    wrong_n = sum(row["wrong_successes"] for row in per_task)
    both = sum(a and b for pairs in by_task.values() for a, b in pairs)
    return dict(trials=n, checkpoint_step=protocol["checkpoint_step"],
                checkpoint_sha256=protocol["checkpoint_sha256"], weights=protocol["weights"],
                correct_successes=correct_n, wrong_successes=wrong_n,
                correct_success_rate=correct_n/n, wrong_success_rate=wrong_n/n,
                difference_percentage_points=100*(correct_n-wrong_n)/n,
                correct_only=correct_n-both, wrong_only=wrong_n-both, both=both,
                neither=n-correct_n-wrong_n+both, per_task=per_task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("correct", type=Path)
    parser.add_argument("wrong", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.correct, args.wrong), indent=2))


if __name__ == "__main__":
    main()
