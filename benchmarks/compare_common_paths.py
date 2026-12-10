#!/usr/bin/env python3
"""Compare separately built Integration revisions using identical workloads."""

import argparse
import csv
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

LALO = [
    "--integrator", "taylor-picard", "--equation-chart", "timed-parametric",
    "--instance", "1", "--max-step", "1/8", "--policy", "symbolic",
    "--generator-budget", "32", "--carried-sweeper", "graded-threshold-1e-9",
    "--sweeper-implementation", "legacy", "--coordinated-local-limit", "1e-7",
    "--coordinated-reach-total", "2e-7", "--coordinated-endpoint-total", "2e-7",
    "--coordinated-sweep-divisor", "32", "--coordinated-local-retries", "2",
    "--coordinated-step-retries", "2", "--coordinated-prediction", "on",
    "--coordinated-local-recovery", "off", "--step-strategy", "history",
    "--growth-interval", "4",
]
CASES = {
    **{"lalo-" + g: ("benchmark_LALO20", "1/8", LALO + [
        "--affine-geometry", g, "--affine-prediction", "off",
        "--affine-scalar-prediction", "off"])
        for g in ("none", "translate", "qr")},
    "lalo-reconditioning": ("benchmark_LALO20", "3/8", LALO + [
        "--affine-geometry", "translate", "--affine-prediction", "on",
        "--affine-scalar-prediction", "off", "--maximum-spacial-error", "2e-6",
        "--reconditioning-parameter-cap", "64"]),
    "cvdp-series": ("benchmark_CVDP", "1/8", [
        "--integrator", "graded-series", "--policy", "symbolic",
        "--generator-budget", "128", "--step-strategy", "history", "--growth-interval", "4"]),
    "robe25-3-series": ("benchmark_robe25", "1/8", [
        "--instance", "3", "--integrator", "graded-series", "--policy", "symbolic",
        "--generator-budget", "32", "--step-strategy", "history", "--growth-interval", "4"]),
}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def native_tables(log):
    """Recognize native report headers and rows, retaining all quality fields."""
    lines = ANSI.sub("", log).splitlines()
    result = []
    for i, line in enumerate(lines):
        columns = re.split(r"\s{2,}", line.strip())
        if "Status" not in columns or "Reached T" not in columns:
            continue
        rows = []
        for raw in lines[i + 1:]:
            stripped = raw.strip()
            if stripped and set(stripped) <= set("=- "):
                if rows and stripped.startswith("="):
                    break
                continue
            values = re.split(r"\s{2,}", stripped)
            if len(values) != len(columns):
                break
            rows.append(dict(zip(columns, values)))
        if rows:
            result.append((columns, rows))
    return result


def read_report(log, horizon):
    quality = [rows for cols, rows in native_tables(log) if "Steps" in cols and "Patches" in cols]
    timing = [(cols, rows) for cols, rows in native_tables(log)
              if any(c.lower().startswith("median") for c in cols)]
    if len(quality) != 1 or len(quality[0]) != 1 or len(timing) != 1:
        raise ValueError("could not identify unique native quality and timing tables")
    q = quality[0][0]
    target = float(Fraction(horizon))
    if q["Status"] != "ok" or float(q["Reached T"]) != target:
        raise ValueError("incomplete trajectory: " + repr(q))
    if q.get("Verified") not in (None, "-", "yes"):
        raise ValueError("mass verification failed")
    cols, rows = timing[0]
    median = next(c for c in cols if c.lower().startswith("median"))
    if "(us)" not in median:
        raise ValueError("unexpected native timing unit: " + median)
    timings = {}
    for row in rows:
        stage = row.get("Stage", "combined")
        if stage in timings or row["Status"] != "ok" or float(row["Reached T"]) != target:
            raise ValueError("inconsistent native timing table")
        value = float(row[median]) / 1e6
        if not math.isfinite(value) or value <= 0:
            raise ValueError("invalid native duration")
        timings[stage] = value
    if "combined" not in timings:
        raise ValueError("combined timing absent")
    return q, timings


def run_case(root, out, case, revision, phase, number, timeout):
    binary, horizon, options = CASES[case]
    profile = phase == "profile"
    command = [str(root / "benchmarks" / binary), *options, "--horizon", horizon,
               "--max-steps", "10000", "--trajectory-samples", "1", "--warmups", "0",
               "--summary", "median,count", "--profile", str(int(profile)),
               "--progress", "2" if profile else "0"]
    log_path = out / f"{case}-{revision}-{phase}-{number}.log"
    start = time.perf_counter()
    code, error = None, None
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND: " + json.dumps(command) + "\n")
        log.flush()
        try:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=timeout, check=False,
                                  env={**os.environ, "LC_ALL": "C"}).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
    wall = time.perf_counter() - start
    quality, timings = None, {}
    if code == 0:
        try:
            quality, timings = read_report(log_path.read_text(encoding="utf-8", errors="replace"), horizon)
        except (ValueError, KeyError) as exc:
            error = str(exc)
    elif error is None:
        error = f"process exited {code}"
    print(f"{case} {revision} {phase} {number}: {error or 'complete'}", flush=True)
    return dict(case=case, revision=revision, phase=phase, round=number,
                returncode=code, error=error, wall_seconds=wall, quality=quality,
                native_seconds=timings, log=log_path.name)


def summarize(runs, cases, out):
    summary = ["# Paired common-path benchmark", "",
               "Native times in seconds; median and range across independent unprofiled runs.",
               "Ratios require matching complete printed numerical outcomes.", "",
               "| Case | Stage | Baseline median [min,max] | Candidate median [min,max] | Candidate/base | Outcome |",
               "|---|---|---:|---:|---:|---|"]
    failures = False
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "stage", "baseline_median_s", "baseline_min_s", "baseline_max_s",
                         "candidate_median_s", "candidate_min_s", "candidate_max_s",
                         "candidate_over_baseline", "outcome"])
        for case in cases:
            relevant = [r for r in runs if r["case"] == case]
            measured = [r for r in relevant if r["phase"] == "measure"]
            expected = measured[0]["quality"]
            matched = expected is not None and all(
                r["error"] is None and r["quality"] == expected for r in relevant)
            stages = set(measured[0]["native_seconds"])
            matched = matched and all(set(r["native_seconds"]) == stages for r in measured)
            if not matched:
                failures = True
                summary.append(f"| {case} | - | - | - | - | inspect raw logs |")
                writer.writerow([case, "", "", "", "", "", "", "", "", "unmatched or incomplete"])
                continue
            for stage in sorted(stages):
                values = [[r["native_seconds"][stage] for r in measured if r["revision"] == rev]
                          for rev in ("baseline", "candidate")]
                stats = [(statistics.median(v), min(v), max(v)) for v in values]
                ratio = stats[1][0] / stats[0][0]
                cells = [f"{m:.6g} [{lo:.6g}, {hi:.6g}]" for m, lo, hi in stats]
                summary.append(f"| {case} | {stage} | {cells[0]} | {cells[1]} | {ratio:.4f} | matched |")
                writer.writerow([case, stage, *stats[0], *stats[1], ratio, "matched"])
    summary += ["", "Raw logs, full quality rows and per-run timings are retained.",
                "Printed equality is screening evidence, not proof of bitwise or mathematical equivalence."]
    report = "\n".join(summary) + "\n"
    (out / "summary.md").write_text(report, encoding="utf-8")
    print(report)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(report)
    return int(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-build", type=Path, required=True)
    parser.add_argument("--candidate-build", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--no-profile", action="store_true")
    args = parser.parse_args()
    if args.rounds < 3 or args.timeout <= 0:
        parser.error("at least three paired rounds and a positive timeout are required")
    roots = {"baseline": args.baseline_build.resolve(), "candidate": args.candidate_build.resolve()}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = list(dict.fromkeys(args.case or CASES))
    manifest = dict(platform=platform.platform(), machine=platform.machine(),
                    builds={k: str(v) for k, v in roots.items()}, rounds=args.rounds,
                    cases={c: CASES[c] for c in cases}, timeout=args.timeout)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    runs = []
    with (out / "runs.jsonl").open("w", encoding="utf-8") as records:
        def execute(case, rev, phase, number):
            row = run_case(roots[rev], out, case, rev, phase, number, args.timeout)
            runs.append(row)
            records.write(json.dumps(row) + "\n")
            records.flush()

        for case in cases:
            for rev in roots:
                execute(case, rev, "warmup", 0)
            for number in range(1, args.rounds + 1):
                order = list(roots) if number % 2 else list(reversed(roots))
                for rev in order:
                    execute(case, rev, "measure", number)
            if case.startswith("lalo-") and not args.no_profile:
                for rev in roots:
                    execute(case, rev, "profile", 1)
    return summarize(runs, cases, out)


if __name__ == "__main__":
    raise SystemExit(main())
