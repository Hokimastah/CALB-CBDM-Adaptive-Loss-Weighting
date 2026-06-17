"""Run CALB-DML experiment scenarios from scenario_matrix.csv.

Examples
--------
# Dataset-specific path, as in the original repo:
python scripts/run_scenarios.py --scenario ham10000_3plus2_cbdm_fixed --data-path data/ham10000 --device 0

# Dataset root. The runner will map dataset names to subfolders:
python scripts/run_scenarios.py --contains cbdm_fixed --data-root data --device 0
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path


DEFAULT_BATCH_SIZE = {
    "colorectal": "32",   # CCH5000
    "ham10000": "32",
    "diabetic": "128",    # EyePACS
}


def _read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _dataset_path(row, args):
    if args.data_path:
        return args.data_path
    if args.data_root:
        return str(Path(args.data_root) / row["dataset"])
    raise SystemExit("Use --data-path for one dataset or --data-root for scenario matrices containing multiple datasets.")


def main():
    parser = argparse.ArgumentParser("Run CALB-DML scenarios")
    parser.add_argument("--matrix", default="scenario_matrix.csv")
    parser.add_argument("--scenario", action="append", help="Exact scenario_id to run. Can be repeated.")
    parser.add_argument("--contains", help="Run all scenarios whose id contains this substring.")
    parser.add_argument("--data-path", help="Dataset root path, e.g. data/ham10000 or data/colorectal")
    parser.add_argument("--data-root", help="Root containing data/ham10000, data/colorectal, data/diabetic")
    parser.add_argument("--device", default="0", help="GPU id, or -1 for CPU")
    parser.add_argument("--workers", help="Override workers for every scenario")
    parser.add_argument("--batch-size", help="Override batch size for every scenario")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = _read_rows(args.matrix)
    if args.scenario:
        selected = [r for r in rows if r["scenario_id"] in set(args.scenario)]
    elif args.contains:
        selected = [r for r in rows if args.contains in r["scenario_id"]]
    else:
        selected = rows

    if not selected:
        raise SystemExit("No scenarios selected.")

    for r in selected:
        batch_size = args.batch_size or r.get("batch_size") or DEFAULT_BATCH_SIZE.get(r["dataset"], "128")
        workers = args.workers or r.get("workers") or "4"
        cmd = [
            sys.executable, "-m", "inclearn",
            "--options", r["method_options"], r["setting_options"], r["order_options"],
            "--data-path", _dataset_path(r, args),
            "--device", args.device,
            "--batch-size", str(batch_size),
            "--workers", str(workers),
            "--label", r["scenario_id"],
        ]
        print("\n[CALB-DML]", " ".join(cmd))
        if not args.dry_run:
            subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
