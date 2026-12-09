"""Bind full-panel timed outputs to the original MT-Bench prompts and reference IDs."""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("greedy", "medusa_acc", "count_cond", "medusa_plus", "direct", "logistic_cond")
WARMUP = "Write one sentence about the color of the sky."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with zipfile.ZipFile(HERE / "evidence/cached_reference.zip") as archive:
        prompts = json.loads(archive.read("prompts/eval_full.json"))
        reference = [json.loads(archive.read(f"cached_reference/eval/{p['prompt_id']}.json"))
                     for p in prompts]
    assert len(prompts) == len({p["prompt_id"] for p in prompts}) == 80
    original_panel = json.loads((HERE / "protocol/timing_ids.json").read_text())[1:]
    original_ids = {p["question_id"] for p in original_panel}
    overlap = np.array([p["prompt_id"] in original_ids for p in prompts])
    assert overlap.sum() == 8
    instructions = [p["instruction"] for p in prompts]
    assert WARMUP not in instructions
    digest = hashlib.sha256(json.dumps([WARMUP] + instructions).encode()).hexdigest()
    # The same resampled questions are used for each policy and its greedy comparator.
    sample = np.random.default_rng(0).integers(0, 80, size=(2000, 80))
    rows = []
    for budget in (16, 63):
        base = f"speed_B{budget}"
        meta = json.loads((args.results / f"{base}_metadata.json").read_text())
        previous = json.loads((HERE / "evidence" / f"{base}_metadata.json").read_text())
        assert meta["prompt_sha256"] == digest
        for field in ["trained_artifacts_sha256", "execution_contract", "gpu", "cuda", "packages"]:
            assert meta[field] == previous[field], field
        records = json.loads((args.results / f"{base}_prompts.json").read_text())
        assert {r["method"] for r in records} == set(METHODS)
        baseline = sorted((r for r in records if r["method"] == "greedy"), key=lambda r: r["prompt_id"])
        greedy_seconds = np.array([r["wall_s"] for r in baseline])
        greedy_tokens = np.array([r["new_tokens"] for r in baseline])
        for method in METHODS:
            subset = sorted((r for r in records if r["method"] == method), key=lambda r: r["prompt_id"])
            assert [r["prompt_id"] for r in subset] == list(range(80))
            assert all(r["draft_budget"] == (0 if method == "greedy" else budget) for r in subset)
            exact = [r["generated_ids"] == ref["generated_ids"] for r, ref in zip(subset, reference)]
            seconds = np.array([r["wall_s"] for r in subset])
            tokens = np.array([r["new_tokens"] for r in subset])
            ratio = ((tokens[sample].sum(1) / seconds[sample].sum(1)) /
                     (greedy_tokens[sample].sum(1) / greedy_seconds[sample].sum(1)))
            lo, hi = np.percentile(ratio, [2.5, 97.5])
            rows.append(dict(budget=budget, method=method, prompts=len(subset),
                             cached_reference_matches=sum(exact),
                             mismatch_question_ids=" ".join(str(p["prompt_id"]) for p, ok in zip(prompts, exact) if not ok),
                             tokens=tokens.sum(), wall_s=seconds.sum(),
                             speed_ratio=(tokens.sum()/seconds.sum())/(greedy_tokens.sum()/greedy_seconds.sum()),
                             ci_lo=lo, ci_hi=hi, faster_questions=int((seconds < greedy_seconds).sum()),
                             original_eight_tok_s=tokens[overlap].sum()/seconds[overlap].sum()))
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
