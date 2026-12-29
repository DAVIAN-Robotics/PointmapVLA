#!/usr/bin/env python
"""Aggregate evaluation results with integrity checks.

One CLI, three benchmarks. The positional argument is the run directory.

    aggregate_eval_results.py robocasa    results/robocasa
    aggregate_eval_results.py libero      results/libero/s7
    aggregate_eval_results.py libero_plus results/libero_plus/s7

Integrity comes before numbers: a run that does not cover the full benchmark
(24 tasks x 50 episodes; 4 suites x 10 tasks tiled by shards without gaps or
overlaps; LIBERO-Plus totals 2402/2518/2591/2519) is reported as INCOMPLETE and
no rate is printed unless ``--allow-partial`` is given. A missing shard would
otherwise shift the success rate silently and plausibly.

Accepted directory layouts: the JSON files directly in the directory, or
in an ``eval_json/`` (RoboCasa), ``libero/`` or ``libero_plus/`` subdirectory.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

ROBOCASA_TASKS = [
    "PnPMicrowaveToCounter", "PnPCounterToMicrowave", "TurnOffStove", "CoffeeSetupMug",
    "PnPCabToCounter", "PnPCounterToCab", "PnPCounterToSink", "PnPCounterToStove",
    "PnPStoveToCounter", "PnPSinkToCounter", "OpenDoubleDoor", "TurnOnMicrowave",
    "CoffeeServeMug", "OpenSingleDoor", "TurnOnStove", "TurnSinkSpout",
    "OpenDrawer", "TurnOffSinkFaucet", "CoffeePressButton", "CloseDoubleDoor",
    "TurnOnSinkFaucet", "TurnOffMicrowave", "CloseSingleDoor", "CloseDrawer",
]
ROBOCASA_EPISODES = 50
LIBERO_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
LIBERO_TASKS = {s: 10 for s in LIBERO_SUITES}
LIBERO_TRIALS = 50
LIBERO_PLUS_TASKS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}
LIBERO_PLUS_TRIALS = 1


class Incomplete(Exception):
    """A run does not cover the full benchmark."""


def _json_files(run_dir: str, pattern: str, subdirs) -> list:
    for sub in tuple(subdirs) + ("",):
        files = sorted(f for f in glob.glob(os.path.join(run_dir, sub, pattern))
                       if os.path.basename(f) != "summary.json")  # our own output
        if files:
            return files
    raise Incomplete(f"{run_dir}: no {pattern} files found")


def _env_to_task(env: str) -> str:
    name = env.split("/")[-1]
    return name[: -len("_PandaOmron_Env")] if name.endswith("_PandaOmron_Env") else name


def _table(first, rows, total_label, total):
    lines = [f"| {first} | Success rate (%) |", "|---|---|"]
    lines += [f"| {label} | {100 * rate:.2f} |" for label, rate in rows]
    return "\n".join(lines + [f"| **{total_label}** | **{100 * total:.2f}** |"])


# ------------------------------------------------------------------ RoboCasa
def load_robocasa_run(run_dir: str, episodes: int = ROBOCASA_EPISODES) -> dict:
    """-> {task: success_rate} for exactly the 24 tasks x `episodes` episodes."""
    per_task, problems = {}, []
    for f in _json_files(run_dir, "*.json", ("eval_json",)):
        d = json.load(open(f))
        task = _env_to_task(d["env"])
        succ = d["successes"]
        if task in per_task:
            problems.append(f"duplicate result for {task}")
        if len(succ) != episodes:
            problems.append(f"{task}: {len(succ)} episodes, expected {episodes}")
        per_task[task] = sum(bool(s) for s in succ) / max(len(succ), 1)
    missing = sorted(set(ROBOCASA_TASKS) - set(per_task))
    extra = sorted(set(per_task) - set(ROBOCASA_TASKS))
    if missing:
        problems.append(f"missing tasks: {missing}")
    if extra:
        problems.append(f"unknown tasks: {extra}")
    if problems:
        raise Incomplete(f"{run_dir}: " + "; ".join(problems))
    return per_task


def aggregate_robocasa(run_dir, episodes=ROBOCASA_EPISODES, allow_partial=False):
    try:
        per_task = load_robocasa_run(run_dir, episodes)
    except Incomplete as e:
        if not allow_partial:
            raise
        per_task = load_robocasa_run_partial(run_dir)
        print(f"WARNING (partial): {e}", file=sys.stderr)
    tasks = sorted(per_task, key=lambda t: ROBOCASA_TASKS.index(t) if t in ROBOCASA_TASKS else 99)
    per_task = {t: per_task[t] for t in tasks}
    score = statistics.mean(per_task.values())
    summary = {"benchmark": "robocasa", "run_dir": run_dir, "episodes_per_task": episodes,
               "per_task": per_task, "success_rate": score}
    return _table("Task", per_task.items(), "Average", score), summary


def load_robocasa_run_partial(run_dir: str) -> dict:
    per_task = {}
    for f in _json_files(run_dir, "*.json", ("eval_json",)):
        d = json.load(open(f))
        succ = d["successes"]
        per_task[_env_to_task(d["env"])] = sum(bool(s) for s in succ) / max(len(succ), 1)
    return per_task


# ------------------------------------------------------------------ LIBERO (shared shard logic)
def _load_shards(run_dir: str, subdir: str) -> list:
    return [json.load(open(f)) for f in _json_files(run_dir, "*_shard*.json", (subdir,))]


def _check_shards(run_dir, shards, expect_tasks, trials, require_categories):
    """Integrity: shards tile [0, n) per suite without gaps/overlaps (I1), every
    task id appears exactly once with `trials` episodes (I2), per-suite totals
    equal n_tasks x trials (I3), category counts add up to the total."""
    problems = []
    spans = defaultdict(list)
    seen = defaultdict(list)
    totals = defaultdict(lambda: [0, 0])
    by_cat = defaultdict(lambda: [0, 0])
    for s in shards:
        suite = s["task_suite"]
        if suite not in expect_tasks:
            problems.append(f"unknown suite {suite!r}")
            continue
        spans[suite].append(tuple(s["shard"]))
        totals[suite][0] += s["total_episodes"]
        totals[suite][1] += s["total_successes"]
        for tid, rec in s["per_task"].items():
            seen[suite].append(int(tid))
            if rec["episodes"] != trials:
                problems.append(f"{suite} task {tid}: {rec['episodes']} episodes, expected {trials}")
        for cat, v in (s.get("by_category") or {}).items():
            by_cat[cat][0] += v["total_count"]
            by_cat[cat][1] += v["success_count"]
    for suite, n in expect_tasks.items():
        cur, gaps, overlaps = 0, [], []
        for lo, hi in sorted(spans.get(suite, [])):
            if lo > cur:
                gaps.append((cur, lo))
            elif lo < cur:
                overlaps.append((lo, min(hi, cur)))
            cur = max(cur, hi)
        if cur < n:
            gaps.append((cur, n))
        if gaps or overlaps:
            problems.append(f"{suite}: shard gaps {gaps} overlaps {overlaps}")
        ids = seen.get(suite, [])
        if sorted(set(ids)) != list(range(n)) or len(ids) != n:
            problems.append(f"{suite}: task ids do not cover [0,{n}) exactly once ({len(set(ids))} unique, {len(ids)} total)")
        if totals[suite][0] != n * trials:
            problems.append(f"{suite}: {totals[suite][0]} episodes, expected {n * trials}")
    if require_categories:
        cat_total = sum(v[0] for v in by_cat.values())
        all_total = sum(v[0] for v in totals.values())
        if cat_total != all_total:
            problems.append(f"category counts {cat_total} != episodes {all_total}")
    if problems:
        raise Incomplete(f"{run_dir}: " + "; ".join(problems))
    return totals, by_cat


def _load_libero_like(run_dir, subdir, expect_tasks, trials, require_categories, allow_partial):
    shards = _load_shards(run_dir, subdir)
    try:
        return _check_shards(run_dir, shards, expect_tasks, trials, require_categories)
    except Incomplete as e:
        if not allow_partial:
            raise
        print(f"WARNING (partial): {e}", file=sys.stderr)
        totals = defaultdict(lambda: [0, 0])
        by_cat = defaultdict(lambda: [0, 0])
        for s in shards:
            totals[s["task_suite"]][0] += s["total_episodes"]
            totals[s["task_suite"]][1] += s["total_successes"]
            for cat, v in (s.get("by_category") or {}).items():
                by_cat[cat][0] += v["total_count"]
                by_cat[cat][1] += v["success_count"]
        return totals, by_cat


def _rate(pair):
    return pair[1] / pair[0] if pair[0] else float("nan")


def aggregate_libero(run_dir, trials=LIBERO_TRIALS, allow_partial=False):
    totals, _ = _load_libero_like(run_dir, "libero", LIBERO_TASKS, trials, False, allow_partial)
    return _libero_summary("libero", run_dir, totals, None, trials)


def aggregate_libero_plus(run_dir, trials=LIBERO_PLUS_TRIALS, allow_partial=False):
    totals, by_cat = _load_libero_like(run_dir, "libero_plus", LIBERO_PLUS_TASKS, trials, True, allow_partial)
    return _libero_summary("libero_plus", run_dir, totals, by_cat, trials)


def _libero_summary(bench, run_dir, totals, by_cat, trials):
    def rates(pairs):
        return {k: {"success_rate": _rate(p), "episodes": p[0]} for k, p in pairs}

    per_suite = rates((s, totals[s]) for s in LIBERO_SUITES if s in totals)
    overall = _rate([sum(v[0] for v in totals.values()), sum(v[1] for v in totals.values())])
    summary = {"benchmark": bench, "run_dir": run_dir, "trials_per_task": trials,
               "per_suite": per_suite, "success_rate": overall}
    table = _table("Suite", [(k, v["success_rate"]) for k, v in per_suite.items()], "Overall", overall)
    if by_cat is not None:
        summary["by_category"] = rates(sorted(by_cat.items()))
        table += "\n\n" + _table("Perturbation", [(k, v["success_rate"]) for k, v in summary["by_category"].items()],
                                 "Overall", overall)
    return table, summary


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("benchmark", choices=["robocasa", "libero", "libero_plus"])
    ap.add_argument("run_dir", help="run directory")
    ap.add_argument("--episodes", type=int, default=None,
                    help="episodes per task (RoboCasa) or trials per task (LIBERO); default = benchmark value")
    ap.add_argument("--out", default=None,
                    help="where to write the JSON summary (default: summary.json in the run directory)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="print rates even when a run does not cover the full benchmark (never for reporting)")
    a = ap.parse_args(argv)
    try:
        if a.benchmark == "robocasa":
            table, summary = aggregate_robocasa(a.run_dir, a.episodes or ROBOCASA_EPISODES, a.allow_partial)
        elif a.benchmark == "libero":
            table, summary = aggregate_libero(a.run_dir, a.episodes or LIBERO_TRIALS, a.allow_partial)
        else:
            table, summary = aggregate_libero_plus(a.run_dir, a.episodes or LIBERO_PLUS_TRIALS, a.allow_partial)
    except Incomplete as e:
        print(f"INCOMPLETE: {e}\nNo rates printed; pass --allow-partial to see partial numbers.", file=sys.stderr)
        return 1
    print(table)
    summary["partial"] = bool(a.allow_partial)
    if a.out is None:
        a.out = os.path.join(a.run_dir, "summary.json")
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
