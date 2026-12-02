"""Figure and Supplementary Table S6 for the matched-energy comparison
(exploratory; uses results_isoenergy.jsonl from run_isoenergy.py and the
frontier logic of analyze_isoenergy.py)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_isoenergy as A
from gen_report_r1 import COLORS, MARKERS, FIGS, MS, DS_LABEL, plt

METHODS = ["AGER", "SDN-Q+G", "SDN+G", "BranchyNet+G", "SPINN+G"]


def sweep(c, meth):
    pts = []
    for k, rs in A.agg.items():
        if k[:3] == c and k[3] == meth and len(rs) == 30:
            v = A.mean(rs, "viol")
            if v <= 0.01:
                pts.append((A.mean(rs, "e_act"), 100 * A.mean(rs, "acc")))
    return sorted(pts)


def figure():
    panels = [("mbv2ee", "cifar100", "S3"), ("mbv2ee64", "tinyimagenet", "S3")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, c in zip(axes, panels):
        for m in METHODS[::-1]:
            p = sweep(c, m)
            if not p:
                continue
            e, a = zip(*p)
            ax.plot(e, a, color=COLORS[m], lw=1.2 if m == "AGER" else 0.9,
                    marker=MARKERS[m] if m != "AGER" else "o",
                    ms=2.5, zorder=5 if m == "AGER" else 3,
                    label=m + (" (ours)" if m == "AGER" else ""))
        T = A.tun[c + ("AGER",)]
        ax.scatter([A.mean(T, "e_act")], [100 * A.mean(T, "acc")], marker="*",
                   s=140, c=COLORS["AGER"], edgecolors="black", linewidths=0.5,
                   zorder=6)
        lo = min(A.mean(T, "e_act") - 12, ax.get_xlim()[0])
        ax.set_xlim(left=max(lo, A.mean(T, "e_act") - 15))
        ya = 100 * A.mean(T, "acc")
        ax.set_ylim(ya - 4, ya + 1.0)
        ax.set_title(f"{DS_LABEL[c[1]]}, {c[2]} bursty")
        ax.set_xlabel("active energy per request (mJ)")
    axes[0].set_ylabel("on-time accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_isoenergy.pdf"))
    plt.close(fig)


def table():
    res = A.res
    lab = {("mbv2ee", "cifar10"): "CIFAR-10", ("mbv2ee", "cifar100"): "CIFAR-100",
           ("mbv2ee64", "tinyimagenet"): "Tiny ImageNet",
           ("res18ee", "cifar100"): "CIFAR-100 (R18)"}
    B = ["SDN-Q+G", "SDN+G", "BranchyNet+G", "SPINN+G"]
    f = lambda v: "--" if v is None else f"{v:+.2f}".replace("-", "$-$")
    g = lambda v: "n.r." if v is None else f"{v:+.0f}".replace("-", "$-$")
    L = ["\\begin{table}[p]",
         "\\caption{Accuracy at matched active energy (exploratory). For each"
         " threshold policy, $\\Delta A$ is AGER's on-time accuracy minus the"
         " policy's accuracy at AGER's active energy (points); $\\Delta E$ is"
         " the additional active energy, relative to AGER, that SDN-Q+G needs"
         " to reach AGER's on-time accuracy (\\%)}",
         "\\label{tab:isoenergy}", "\\centering\\scriptsize",
         "\\setlength{\\tabcolsep}{2.5pt}",
         "\\begin{tabular}{lccccccc}", "\\toprule",
         " & \\multicolumn{2}{c}{AGER} & \\multicolumn{4}{c}{$\\Delta A$ (points)}"
         " & $\\Delta E$ (\\%)\\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-8}",
         "Scen. & acc.\\ (\\%) & $E_{\\mathrm{act}}$ (mJ) & SDN-Q+G & SDN+G"
         " & BranchyNet+G & SPINN+G & SDN-Q+G\\\\", "\\midrule"]
    keys = [k for k in lab if any((r["arch"], r["dataset"]) == k for r in res)]
    for i, k in enumerate(keys):
        for s in ("S1", "S2", "S3", "S4"):
            rr = {r["baseline"]: r for r in res
                  if (r["arch"], r["dataset"]) == k and r["scenario"] == s}
            if not rr:
                continue
            r0 = next(iter(rr.values()))
            if s == "S1":
                L.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{lab[k]}}}}}\\\\")
            L.append(f"{s} & "
                     f"{r0['ager_acc']:.2f} & {r0['ager_e']:.1f} & "
                     + " & ".join(f(rr[b]["dacc"]) for b in B)
                     + f" & {g(rr['SDN-Q+G']['dener'])}\\\\")
        if i < len(keys) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule\\end{tabular}",
          "\\footnotetext{Each threshold policy keeps its tuned guard reserve"
          " (and SDN-Q+G its tuned queue slope) and sweeps its threshold over"
          " the tuning grid on the 30 evaluation runs of the main benchmark;"
          " settings whose mean violation rate exceeds 1\\% are discarded, and"
          " the accuracy--energy frontier of the remaining settings is"
          " interpolated linearly. The baselines' operating points are thus"
          " chosen with knowledge of the evaluation traces, whereas AGER is at"
          " its validation-tuned setting. --: the policy cannot run at AGER's"
          " energy within the budget; n.r.: no setting reaches AGER's accuracy"
          " within the budget.}",
          "\\end{table}"]
    open(os.path.join(MS, "tab_isoenergy.tex"), "w", encoding="utf-8").write(
        "\n".join(L) + "\n")


if __name__ == "__main__":
    figure()
    table()
    print("written fig_isoenergy.pdf and tab_isoenergy.tex")
