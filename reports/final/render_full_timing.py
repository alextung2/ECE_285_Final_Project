"""Render the report's full-panel table from audited timing evidence."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "evidence" / "full_panel"
POLICIES = {
    "greedy": "Cached greedy",
    "medusa_acc": "Fixed marginal",
    "count_cond": "Fixed conditional",
    "medusa_plus": "MEDUSA+",
    "direct": "Direct classifier",
    "logistic_cond": "Dynamic conditional",
}


def main():
    with (SOURCE / "full_panel_audit.csv").open() as f:
        audits = {(int(r["budget"]), r["method"]): r for r in csv.DictReader(f)}
    results = {}
    for budget in (16, 63):
        with (SOURCE / f"speed_B{budget}.csv").open() as f:
            results.update({(budget, r["method"]): r for r in csv.DictReader(f)})
    lines = [r"\begin{tabular}{lrrlrrl}\toprule",
             r"&\multicolumn{3}{c}{$B=16$}&\multicolumn{3}{c}{$B=63$}\\",
             r"Policy & Tok/s & Ratio & 95\% interval & Tok/s & Ratio & 95\% interval\\\midrule"]
    for method, label in POLICIES.items():
        cells = [label]
        for budget in (16, 63):
            audit = audits[budget, method]
            summary = results[budget, method]
            interval = ("---" if method == "greedy" else
                        f"[{float(audit['ci_lo']):.3f}, {float(audit['ci_hi']):.3f}]")
            cells.extend([f"{float(summary['tokens_per_s']):.2f}",
                          f"{float(audit['speed_ratio']):.3f}", interval])
        lines.append(" & ".join(cells) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (HERE / "tables" / "full_timing.tex").write_text("\n".join(lines) + "\n")


    profile = [r"\begin{tabular}{lrrrr}\toprule",
               r"&\multicolumn{2}{c}{$B=16$}&\multicolumn{2}{c}{$B=63$}\\",
               r"Policy & Tokens/round & Tree ms & Tokens/round & Tree ms\\\midrule"]
    for method, label in POLICIES.items():
        if method == "greedy":
            continue
        cells = [label]
        for budget in (16, 63):
            row = results[budget, method]
            cells.extend([f"{float(row['accepted']):.3f}", f"{float(row['tree_ms_profile']):.2f}"])
        profile.append(" & ".join(cells) + r"\\")
    profile.extend([r"\bottomrule", r"\end{tabular}"])
    (HERE / "tables" / "full_profile.tex").write_text("\n".join(profile) + "\n")

if __name__ == "__main__":
    main()
