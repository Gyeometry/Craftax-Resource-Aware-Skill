"""Reproduce the Craftax follow-up from the team package."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
REPRO = ROOT / "experiments"
REFERENCE = REPRO / "execution_recovery"
SCRIPTS = ("controllers.py", "run.py", "analyze.py", "replay_branches.py", "figures.py", "PROTOCOL.md")
QUICK_SEED = 138102
QUICK_WORLD = 471290000


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_key = {(r["mode"], int(r["seed"]), int(r["world"])): r for r in rows}
    if len(rows) != len(by_key):
        raise ValueError(f"Duplicate episode keys: {path}")
    return by_key


def compare(candidate, reference, quick):
    expected_count = 96 if quick else 1536
    if len(candidate) != expected_count or len(reference) != expected_count or candidate.keys() != reference.keys():
        raise ValueError("Episode keys or expected count differ.")
    differences = []
    max_raw_error = 0.0
    for key, actual in candidate.items():
        expected = reference[key]
        if actual.keys() != expected.keys():
            raise ValueError("Episode columns differ.")
        for field, value in actual.items():
            if field == "raw":
                error = abs(float(value) - float(expected[field]))
                max_raw_error = max(max_raw_error, error)
                same = math.isfinite(error) and error <= 1e-6
            else:
                same = value == expected[field]
            if not same:
                differences.append({"key": key, "field": field, "actual": value, "expected": expected[field]})
    return {"episodes": len(candidate), "max_raw_error": max_raw_error, "mismatches": len(differences),
            "examples": differences[:20]}


def run_worker(mode, out):
    sys.path.insert(0, str(REFERENCE))
    import run
    import gated_execution
    out.mkdir(exist_ok=True)
    if mode == "C":
        rows = run.batch_complete(run.complete_controller(), QUICK_SEED, QUICK_WORLD)
    else:
        rows, _ = run.batch(QUICK_SEED, QUICK_WORLD, mode, gated_execution, run.auto_controller())
    run.write_csv(out / f"{mode}_episodes.csv", rows)


def verify():
    manifest = json.loads((ROOT / "FOLLOWUP_MANIFEST_SHA256.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        path = ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"File missing or modified: {relative}")
    return len(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "quick", "full", "_worker"))
    parser.add_argument("--mode", choices=tuple("ABC"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    os.environ["MPLBACKEND"] = "Agg"
    if args.action == "_worker":
        run_worker(args.mode, args.out)
        return
    checked = verify()
    print(f"Integrity: {checked} files", flush=True)
    if args.action == "verify":
        return
    quick = args.action == "quick"
    out = (args.out or REPRO / f"team_{args.action}_{uuid.uuid4().hex[:8]}").resolve()
    if not quick and out.parent != REPRO:
        parser.error("The full run must be a new direct child of the package experiments directory.")
    out.mkdir(exist_ok=False)
    if not quick:
        for name in SCRIPTS:
            shutil.copy2(REFERENCE / name, out / name)
    jobs = []
    for mode in "ABC":
        command = ([str(ROOT / "reproduce_followup.py"), "_worker", "--mode", mode, "--out", str(out)]
                   if quick else [str(out / "run.py"), mode])
        with (out / f"{mode}.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-B", *command], cwd=out, stdout=log, stderr=subprocess.STDOUT)
        jobs.append((mode, child))
        print(f"{mode} PID {child.pid}: {out / (mode + '.log')}", flush=True)
    failures = [mode for mode, job in jobs if job.wait() != 0]
    if failures:
        raise RuntimeError(f"Failed conditions {failures}; see {out}")
    reference = load_csv(REFERENCE / "episodes.csv")
    if quick:
        candidate = {}
        for mode in "ABC":
            candidate.update(load_csv(out / f"{mode}_episodes.csv"))
        reference = {k: v for k, v in reference.items() if k[1] == QUICK_SEED and QUICK_WORLD <= k[2] < QUICK_WORLD + 32}
    else:
        subprocess.run([sys.executable, "-B", str(out / "analyze.py")], cwd=out, check=True)
        candidate = load_csv(out / "episodes.csv")
    result = compare(candidate, reference, quick)
    (out / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if result["mismatches"]:
        raise RuntimeError("Episode comparison failed. Inspect comparison.json before interpreting results.")
    if not quick:
        for name in ("replay_branches.py", "figures.py"):
            subprocess.run([sys.executable, "-B", str(out / name)], cwd=out, check=True)
        actual = json.loads((out / "state_replay_check.json").read_text(encoding="utf-8"))
        reference_snapshot = json.loads((REFERENCE / "state_replay_check.json").read_text(encoding="utf-8"))
        keys = lambda items: {(r["seed"], r["world"], r["tick"], r["leaves"]) for r in items["cases"]}
        if keys(actual) != keys(reference_snapshot) or actual["checked"] != reference_snapshot["checked"]:
            raise ValueError("Replay states differ from the reference case list.")


if __name__ == "__main__":
    main()
