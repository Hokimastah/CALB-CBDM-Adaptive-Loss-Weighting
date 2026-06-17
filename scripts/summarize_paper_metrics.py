"""Summarize results using the Acc/Fgt protocol from the medical CIL papers.

The original training logger stores per-class accuracy after each incremental
step. This script reconstructs task-level accuracy from those per-class values,
then reports:
  Acc = (1/T) sum_t (1/t) sum_i a_{t,i}
  Fgt = (1/T) sum_t (1/(t-1)) sum_{i<t} max_{j<t} a_{j,i} - a_{t,i}

Values are printed in percent and aggregated across run_*.json files.
"""
import argparse
import json
import statistics as stats
from pathlib import Path


def _class_acc(task_result):
    acc = {}
    for k, v in task_result.get("accuracy_per_class", {}).items():
        if k == "total":
            continue
        c = int(k.split("-")[0])
        acc[c] = float(v)
    return acc


def _infer_groups(results):
    seen_counts = []
    for r in results:
        seen_counts.append(len(_class_acc(r)))
    groups = []
    start = 0
    for n in seen_counts:
        groups.append(list(range(start, n)))
        start = n
    # Convert cumulative groups to increments.
    inc_groups = []
    prev = 0
    for n in seen_counts:
        inc_groups.append(list(range(prev, n)))
        prev = n
    return inc_groups


def _group_accuracy(class_acc, group):
    vals = [class_acc[c] for c in group if c in class_acc]
    return sum(vals) / len(vals) if vals else 0.0


def paper_metrics(results):
    groups = _infer_groups(results)
    task_accs = []
    for t, r in enumerate(results):
        ca = _class_acc(r)
        task_accs.append([_group_accuracy(ca, groups[i]) for i in range(t + 1)])

    acc = sum(sum(row) / len(row) for row in task_accs) / len(task_accs)

    fgt_terms = []
    for t in range(len(task_accs)):
        if t == 0:
            fgt_terms.append(0.0)
            continue
        vals = []
        for i in range(t):
            best_before = max(task_accs[j][i] for j in range(i, t))
            vals.append(best_before - task_accs[t][i])
        fgt_terms.append(sum(vals) / len(vals) if vals else 0.0)
    fgt = sum(fgt_terms) / len(fgt_terms)
    return acc * 100.0, fgt * 100.0


def summarize(folder):
    rows = []
    for path in sorted(Path(folder).rglob("run_*.json")):
        with open(path) as f:
            obj = json.load(f)
        results = obj.get("results", [])
        if not results:
            continue
        acc, fgt = paper_metrics(results)
        rows.append({
            "file": str(path),
            "label": obj.get("config", {}).get("label", path.parent.name),
            "paper_acc": acc,
            "paper_fgt": fgt,
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", default="results")
    args = p.parse_args()
    rows = summarize(args.folder)
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)

    print("label,n,paper_acc,paper_fgt")
    for label, group in sorted(by_label.items()):
        parts = [label, str(len(group))]
        for key in ["paper_acc", "paper_fgt"]:
            vals = [g[key] for g in group]
            mean = stats.mean(vals)
            sd = stats.stdev(vals) if len(vals) > 1 else 0.0
            parts.append(f"{mean:.2f}±{sd:.2f}")
        print(",".join(parts))


if __name__ == "__main__":
    main()
