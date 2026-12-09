"""Replay the fixed-tree count-context ablation against both published endpoints."""
import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "medusa-proj-skeleton" / "src"))
from mcal.evaluate import paired_bootstrap
from mcal.traces import TraceSet
from mcal.tree import fixed_tree


class PooledCounts:
    dynamic = False

    def __init__(self, training):
        ranks = training.gold_rank
        self.rates = []
        for depth in range(training.n_heads):
            survives = (ranks[:, :depth] >= 0).all(axis=1)
            children = ranks[survives, depth]
            self.rates.append(np.array([(children == k).mean() for k in range(training.topk)]))

    def child_scores(self, traces, step, parent, score):
        return score * self.rates[len(parent)]


def accepted(ranks, paths):
    counts = np.ones(len(ranks), dtype=int)
    for path in paths:
        counts += (ranks[:, :len(path)] == path).all(axis=1)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evidence = HERE / "evidence"
    manifest = json.loads((evidence / "split_manifest.json").read_text())
    calib = TraceSet.load(args.trace_dir / "calib.npz")
    train = calib.subset(np.isin(calib.prompt_id, manifest["train_prompt_ids"]))
    test = TraceSet.load(args.trace_dir / "eval.npz")
    assert train.n_steps == 10854 and test.n_steps == 4280
    with (evidence / "tree_comparison.csv").open() as source:
        published = {(int(r["budget"]), r["method"]): float(r["accepted"]) for r in csv.DictReader(source)}
    scorer = PooledCounts(train)
    rows = []
    with zipfile.ZipFile(evidence / "models_for_step3.zip") as bundle:
        for budget in (8, 16, 32, 63, 96):
            pooled_tree = fixed_tree(scorer, train, budget)
            pooled = accepted(test.gold_rank, [path for path, _ in pooled_tree])
            endpoints = {}
            for name in ("medusa_acc", "count_cond"):
                tree = json.loads(bundle.read(f"models/fixed_tree_{name}_B{budget}.json"))
                counts = accepted(test.gold_rank, tree["choices"])
                np.testing.assert_allclose(counts.mean(), published[budget, name], rtol=0, atol=1e-12)
                endpoints[name] = counts
            for name, a, b in [("survival", pooled, endpoints["medusa_acc"]),
                               ("parent_rank", endpoints["count_cond"], pooled)]:
                delta, lo, hi = paired_bootstrap(a, b, test.prompt_id)
                rows.append(dict(budget=budget, contrast=name, baseline=b.mean(), mean=a.mean(),
                                 delta=delta, ci_lo=lo, ci_hi=hi))
    with args.out.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
