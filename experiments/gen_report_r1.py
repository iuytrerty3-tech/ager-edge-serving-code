"""Rebuild every R1 figure (PDF) and table (TeX) from bench_r1 outputs.

Inputs (real_runs/edge/bench_r1): numbers_r1.json (from eval_r1.py),
results_sens.jsonl, tuned_r1.json; real_runs/edge/live/live_results.jsonl
(optional, live-server validation).  Nothing is hand-entered.

Usage: python experiments/gen_report_r1.py [--timeline]
--timeline also reruns one S4 trace with per-request collection for
fig_timeline (requires the final tuned_r1.json).
"""

import argparse, json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
BENCH = os.path.join(ROOT, "real_runs", "edge", "bench_r1")
LIVE = os.path.join(ROOT, "real_runs", "edge", "live")
MS = os.environ.get("AGER_PAPER_DIR",
                    os.path.join(ROOT, "paper"))
FIGS = os.path.join(MS, "figures")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

COLORS = {
    "AGER": "#c8442c", "BranchyNet+G": "#2b8cbe", "SDN+G": "#31a354",
    "SDN-Q+G": "#08519c", "SPINN+G": "#6a51a3", "Edgent+G": "#993404",
    "DQN+G": "#fdae6b", "Oracle": "#666666", "Static-Full": "#9a9a9a",
    "AGER-oracleTable": "#e58368", "Static-First": "#bdbdbd",
    "Random": "#969696",
}
MARKERS = {"AGER": "*", "BranchyNet+G": "o", "SDN+G": "^", "SDN-Q+G": "s",
           "SPINN+G": "v", "Edgent+G": "<", "DQN+G": "D",
           "Oracle": "P", "Static-Full": "s", "AGER-oracleTable": "X",
           "Static-First": "v", "Random": "x"}
CAUSAL = ["AGER", "BranchyNet+G", "SDN+G", "SDN-Q+G", "SPINN+G",
          "Edgent+G", "DQN+G"]
REFS = ["Static-Full", "AGER-oracleTable", "Oracle"]
ABL = ["AGER", "AGER-noAnticip", "AGER-fixedPrice", "AGER-noHorizon",
       "AGER-noGuard", "AGER-noCalib", "AGER-margin", "AGER-oracleTable"]
SCEN_NAMES = {"S1": "S1 stationary", "S2": "S2 diurnal",
              "S3": "S3 bursty", "S4": "S4 flash crowd"}
DS_LABEL = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100",
            "tinyimagenet": "Tiny ImageNet"}
ARCH_DS = {"mbv2ee": ["cifar10", "cifar100"], "res18ee": ["cifar100"],
           "mbv2ee64": ["tinyimagenet"]}


def load_numbers():
    with open(os.path.join(BENCH, "numbers_r1.json")) as f:
        return json.load(f)


def load_jsonl(name, folder=BENCH):
    p = os.path.join(folder, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load_live():
    """Live-server rows on the load-normalised traces. A (scenario, trace
    seed, method) block present in the repeat file replaces the first
    session's block; the first session is kept on disk unchanged."""
    rows = load_jsonl("live_results_scaled.jsonl", LIVE)
    rep = load_jsonl("live_results_scaled_rerun.jsonl", LIVE)
    keys = {(r["scenario"], r["tseed"], r["method"]) for r in rep}
    return [r for r in rows if (r["scenario"], r["tseed"], r["method"])
            not in keys] + rep


def cell(nums, arch, ds, plat, scen):
    return nums["main"].get(f"{arch}_{ds}_{plat}_{scen}")


def stars(p):
    if p is None:
        return ""
    if p >= 0.05:
        return "$^{\\mathrm{n.s.}}$"
    if p < 1e-3:
        return "$^{***}$"
    if p < 1e-2:
        return "$^{**}$"
    return "$^{*}$"


# =============================================================== figures

def fig_tradeoff(nums, arch, ds):
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.4), sharey=True)
    for ax, scen in zip(axes.flat, ["S1", "S2", "S3", "S4"]):
        md = cell(nums, arch, ds, "gpu", scen)
        if md is None:
            continue
        for meth in CAUSAL + REFS:
            if meth not in md:
                continue
            v = max(md[meth]["viol"]["mean"] * 100, 4e-3)
            a = md[meth]["acc"]["mean"] * 100
            ref = meth in REFS
            ax.scatter(v, a, s=110 if meth == "AGER" else 50,
                       c=COLORS[meth], marker=MARKERS[meth],
                       zorder=5 if meth == "AGER" else 3,
                       alpha=0.75 if ref else 1.0,
                       edgecolors="none" if ref else "black",
                       linewidths=0.5,
                       label=meth + (" (ours)" if meth == "AGER" else ""))
        ax.axvline(1.0, color="red", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(3e-3, 60)
        ax.set_title(SCEN_NAMES[scen])
        ax.set_xlabel("deadline violation rate (%)")
    axes[0, 0].set_ylabel("on-time accuracy (%)")
    axes[1, 0].set_ylabel("on-time accuracy (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"fig_tradeoff_{ds}.pdf"))
    plt.close(fig)


def fig_timeline():
    """One S4 trace on CIFAR-100: AGER vs SDN-Q+G over time."""
    import run_r1 as R
    from serve_sim import make_trace, simulate
    arch, ds, bs = "mbv2ee", "cifar100", 0
    C = R.ctx_for(arch, ds, bs, "gpu")
    H = C["H"]
    arrivals, idx = make_trace("S4", 20000, C["dt"].correct.shape[1],
                               H["lat_seq"][-1], 0)
    runs = {}
    for name in ("AGER", "SDN-Q+G"):
        p, _ = R.tuned_params(arch, ds, bs, "gpu", name)
        pol, guard, kind = R.make(name, dict(p), C)
        runs[name] = R.run(pol, C["dt"], (arrivals, idx), H, guard, 7,
                           collect_trace=True)
    T = arrivals[-1]
    nb = 120
    edges = np.linspace(0, T, nb + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    rate = np.histogram(arrivals, edges)[0] / (edges[1] - edges[0])
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 5.6), sharex=True)
    ax = axes[0]
    ax.plot(mid, rate * H["lat_seq"][-1], c="black", lw=1.2)
    ax.axhline(1.0, color="red", ls=":", lw=0.8)
    ax.set_ylabel(r"offered load $\rho$")
    ax.set_title("S4 flash crowd, CIFAR-100, one trace")
    ax = axes[1]
    for name in ("AGER", "SDN-Q+G"):
        tr = runs[name]["trace"]
        me = np.full(nb, np.nan)
        for b in range(nb):
            m = (arrivals >= edges[b]) & (arrivals < edges[b + 1])
            if m.any():
                me[b] = tr["exits"][m].mean() + 1
        ax.plot(mid, me, c=COLORS[name], lw=1.2, label=name)
    ax.set_ylabel("mean exit index")
    ax.set_ylim(1, 4.3)
    ax.legend(frameon=False)
    ax = axes[2]
    D = H["deadline"] * 1e3
    for name in ("AGER", "SDN-Q+G"):
        tr = runs[name]["trace"]
        soj = (tr["finish"] - arrivals) * 1e3
        sv = np.full(nb, np.nan)
        for b in range(nb):
            m = (arrivals >= edges[b]) & (arrivals < edges[b + 1])
            if m.any():
                sv[b] = soj[m].mean()
        ax.plot(mid, sv, c=COLORS[name], lw=1.2, label=name)
    ax.axhline(D, color="red", ls=":", lw=0.8,
               label=f"deadline {D:.1f} ms")
    ax.set_ylabel("mean sojourn (ms)")
    ax.set_xlabel("time (s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_timeline.pdf"))
    plt.close(fig)
    # numbers for the timeline prose
    out = {}
    for name in ("AGER", "SDN-Q+G"):
        tr = runs[name]["trace"]
        soj = (tr["finish"] - arrivals) * 1e3
        crowd = (arrivals > 0.4 * T) & (arrivals < 0.6 * T)
        calm = ~crowd
        out[name] = {
            "mean_exit_calm": float(tr["exits"][calm].mean() + 1),
            "mean_exit_crowd": float(tr["exits"][crowd].mean() + 1),
            "soj_crowd_p50": float(np.percentile(soj[crowd], 50)),
            "soj_crowd_p95": float(np.percentile(soj[crowd], 95)),
            "viol": float(runs[name]["viol"] * 100),
            "acc": float(runs[name]["acc"] * 100)}
    with open(os.path.join(BENCH, "timeline_numbers.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("timeline:", json.dumps(out))


def fig_ablation(nums):
    md3 = cell(nums, "mbv2ee", "cifar100", "gpu", "S3")
    md4 = cell(nums, "mbv2ee", "cifar100", "gpu", "S4")
    labels = [m.replace("AGER-", "") if m != "AGER" else "AGER (full)"
              for m in ABL]
    x = np.arange(len(ABL))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
    for ax, md, scen in [(axes[0], md3, "S3 bursty"),
                         (axes[1], md4, "S4 flash crowd")]:
        acc = [md[m]["acc"]["mean"] * 100 for m in ABL]
        viol = [md[m]["viol"]["mean"] * 100 for m in ABL]
        cols = ["#c8442c" if m == "AGER" else "#8c8c8c" for m in ABL]
        ax.bar(x, acc, color=cols, width=0.7)
        lo = min(acc) - 0.6
        ax.set_ylim(lo, max(acc) + 0.9)
        for xi, (a, v) in enumerate(zip(acc, viol)):
            ax.text(xi, a + 0.08, f"{v:.2f}", ha="center", fontsize=7,
                    color="#b2182b" if v > 1.0 else "black")
        ax.axvline(-0.5, color="black", lw=0.5)
        ax.set_title(f"{scen} (labels: violation rate %, red = over budget)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("on-time accuracy (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_ablation.pdf"))
    plt.close(fig)


SENS_PARS = [("eta", "$\\eta$ (guard reserve)"),
             ("kappa", "$\\kappa$ (base price)"),
             ("g1", "$\\gamma_1$ (anticipation)"),
             ("g2", "$\\gamma_2$ (backlog)"),
             ("g3", "$\\gamma_3$ (debt)"),
             ("rho0", "$\\rho_0$ (rate threshold)"),
             ("rate_win", "$W$ (rate window, s)"),
             ("qnorm_div", "$\\bar Q$ (backlog norm.)")]


def fig_sens():
    rows = load_jsonl("results_sens.jsonl")
    if not rows:
        return
    data = {}
    for r in rows:
        if r["scenario"] != "S3":
            continue
        tag = r["tag"].split(":", 1)[1]
        par, val = tag.split("=")
        data.setdefault(par, []).append((float(val), r))
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.4))
    for ax, (par, label) in zip(axes.flat, SENS_PARS):
        pts = data.get(par, [])
        by = {}
        for v, r in pts:
            by.setdefault(v, []).append(r)
        xs = sorted(by)
        acc = [100 * np.mean([r["acc"] for r in by[x]]) for x in xs]
        viol = [100 * np.mean([r["viol"] for r in by[x]]) for x in xs]
        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True)
        ax.plot(xs, acc, "o-", c="#c8442c", ms=3, lw=1.2)
        ax2.plot(xs, viol, "s--", c="#08519c", ms=3, lw=1.0)
        ax2.set_yscale("log")
        ax2.set_ylim(2e-3, 30)
        ax.set_title(label, fontsize=8)
        if par in ("kappa",):
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("on-time acc. (%)", color="#c8442c")
    axes[1, 0].set_ylabel("on-time acc. (%)", color="#c8442c")
    axes[0, 3].set_ylabel("violation (%)", color="#08519c")
    axes[1, 3].set_ylabel("violation (%)", color="#08519c")
    fig.suptitle("One-at-a-time sensitivity of AGER, CIFAR-100 / S3 "
                 "(solid: accuracy, left; dashed: violation, right)",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIGS, "fig_sens.pdf"))
    plt.close(fig)


def fig_load(nums):
    sec = nums.get("load_scale")
    if not sec:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
    for ax, ds in zip(axes, ["cifar10", "cifar100"]):
        for meth in CAUSAL:
            xs, ys = [], []
            for ls in ["0.6", "0.8", "1.0", "1.2", "1.4"]:
                e = sec.get(f"{ds}_{ls}")
                if e and meth in e:
                    xs.append(float(ls))
                    ys.append(e[meth]["acc"] * 100)
            ax.plot(xs, ys, marker=MARKERS[meth], ms=3.5, lw=1.2,
                    c=COLORS[meth], label=meth)
        for meth, sty in [("Static-Full", ":"), ("Oracle", ":")]:
            xs, ys = [], []
            for ls in ["0.6", "0.8", "1.0", "1.2", "1.4"]:
                e = sec.get(f"{ds}_{ls}")
                if e and meth in e:
                    xs.append(float(ls))
                    ys.append(e[meth]["acc"] * 100)
            ax.plot(xs, ys, sty, c=COLORS[meth], lw=1.0, label=meth)
        ax.set_title(DS_LABEL[ds])
        ax.set_xlabel(r"S3 arrival-rate scale ($\times$ tuned load)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("on-time accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_load.pdf"))
    plt.close(fig)


def fig_deadline(nums):
    sec = nums.get("deadline_mult")
    if not sec:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    for meth in CAUSAL:
        xs, ys, vs = [], [], []
        for dm in ["2.0", "3.0", "4.0", "6.0", "8.0"]:
            e = sec.get(f"cifar100_{dm}")
            if e and meth in e:
                xs.append(float(dm))
                ys.append(e[meth]["acc"] * 100)
                vs.append(max(e[meth]["viol"] * 100, 2e-3))
        axes[0].plot(xs, ys, marker=MARKERS[meth], ms=3.5, lw=1.2,
                     c=COLORS[meth], label=meth)
        axes[1].plot(xs, vs, marker=MARKERS[meth], ms=3.5, lw=1.2,
                     c=COLORS[meth], label=meth)
    axes[0].set_ylabel("on-time accuracy (%)")
    axes[1].set_ylabel("violation rate (%)")
    axes[1].set_yscale("log")
    axes[1].axhline(1.0, color="red", ls=":", lw=0.8)
    for ax in axes:
        ax.set_xlabel(r"deadline ($\times\,\ell_K$), CIFAR-100 / S3")
        ax.grid(alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_deadline.pdf"))
    plt.close(fig)


def fig_live():
    rows = load_live()
    if not rows:
        return
    meths = [m for m in CAUSAL if any(r["method"] == m for r in rows)]
    modes = ["live", "sim_live_profile", "sim_paper_profile"]
    mlab = {"live": "live server", "sim_live_profile": "sim, live profile",
            "sim_paper_profile": "sim, offline profile"}
    scens = [s for s in ("S3", "S4") if any(r["scenario"] == s for r in rows)]
    fig, axes = plt.subplots(len(scens), 2, figsize=(6.8, 2.5 * len(scens)),
                             squeeze=False)
    x = np.arange(len(meths))
    w = 0.26
    for si, scen in enumerate(scens):
        for j, mode in enumerate(modes):
            acc, viol = [], []
            for m in meths:
                rs = [r for r in rows if r["method"] == m
                      and r["mode"] == mode and r["scenario"] == scen]
                acc.append(100 * np.mean([r["acc"] for r in rs]) if rs else 0)
                viol.append(100 * np.mean([r["viol"] for r in rs])
                            if rs else 0)
            axes[si, 0].bar(x + (j - 1) * w, acc, w, label=mlab[mode])
            axes[si, 1].bar(x + (j - 1) * w, viol, w, label=mlab[mode])
        axes[si, 0].set_ylabel(f"{scen}: on-time acc. (%)")
        axes[si, 1].set_ylabel(f"{scen}: violation (%)")
        axes[si, 1].axhline(1.0, color="red", ls=":", lw=0.8)
        lo = min(100 * r["acc"] for r in rows if r["method"] in meths
                 and r["scenario"] == scen)
        axes[si, 0].set_ylim(np.floor(lo) - 1, None)
        for ax in axes[si]:
            ax.set_xticks(x)
            ax.set_xticklabels(meths if si == len(scens) - 1 else [],
                               rotation=35, ha="right", fontsize=7)
            ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Live GPU server vs matched simulations (CIFAR-100)",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIGS, "fig_live.pdf"))
    plt.close(fig)

# ================================================================ tables

def tex(fh, s):
    fh.write(s + "\n")


def fmt_pm(m, sd, nd=2):
    return f"{m:.{nd}f}$\\pm${sd:.{nd}f}"


def main_table(fh, nums, arch, ds, label, caption):
    """Causal methods x 4 scenarios (acc, viol) + mean active/wall energy."""
    cells = {s: cell(nums, arch, ds, "gpu", s)
             for s in ["S1", "S2", "S3", "S4"]}
    if cells["S1"] is None:
        return False
    tex(fh, "\\begin{table}[t]")
    tex(fh, f"\\caption{{{caption}}}")
    tex(fh, f"\\label{{{label}}}")
    tex(fh, "\\centering\\footnotesize")
    tex(fh, "\\setlength{\\tabcolsep}{3pt}")
    tex(fh, "\\begin{tabular}{lcccccccccc}")
    tex(fh, "\\toprule")
    tex(fh, " & \\multicolumn{2}{c}{S1 stationary} & "
            "\\multicolumn{2}{c}{S2 diurnal} & \\multicolumn{2}{c}{S3 bursty}"
            " & \\multicolumn{2}{c}{S4 flash crowd} & \\multicolumn{2}{c}"
            "{energy (mJ)}\\\\")
    tex(fh, "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}"
            "\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}")
    tex(fh, "Method & Acc. & Viol. & Acc. & Viol. & Acc. & Viol. & Acc. &"
            " Viol. & act. & wall\\\\")
    tex(fh, "\\midrule")

    def row(meth, sig=True):
        parts = []
        for s in ["S1", "S2", "S3", "S4"]:
            st = cells[s][meth]
            a = st["acc"]
            v = st["viol"]["mean"] * 100
            flag = "$^{\\dagger}$" if v > 1.0 else ""
            sg = ""
            if sig and meth != "AGER":
                pv = cells[s]["_paired_vs_AGER"].get(meth, {})
                sg = stars(pv.get("acc", {}).get("holm_p"))
            parts.append(f"{a['mean']*100:.2f}{sg} & {v:.2f}{flag}")
        ea = np.mean([cells[s][meth]["e_active_mj"]["mean"]
                      for s in cells])
        ew = cells["S1"][meth].get("e_wall_mj")
        ewm = (f"{np.mean([cells[s][meth]['e_wall_mj']['mean'] for s in cells]):.1f}"
               if ew and ew["mean"] is not None else "--")
        name = "\\textbf{AGER (ours)}" if meth == "AGER" else meth
        tex(fh, f"{name} & " + " & ".join(parts) +
            f" & {ea:.1f} & {ewm}\\\\")

    for m in CAUSAL:
        if m in cells["S1"]:
            row(m)
    tex(fh, "\\midrule")
    for m in REFS:
        if m in cells["S1"]:
            row(m, sig=False)
    tex(fh, "\\bottomrule")
    tex(fh, "\\end{tabular}")
    tex(fh, "\\footnotetext{Acc.\\ is on-time accuracy (correct \\emph{and}"
            " within deadline) and Viol.\\ the deadline-violation rate, both"
            " in per cent; mean over 3 backbone seeds $\\times$ 10"
            " trace seeds (GPU profile, $D=4\\ell_K$, budget"
            " $\\varepsilon=1\\%$). Conditional accuracy among on-time"
            " answers equals Acc./(1$-$Viol.). act.\\ is mean active service"
            " energy per request and wall adds the measured idle board power"
            " over idle intervals (Section~\\ref{sec:model-serving}), each"
            " averaged over the four scenarios. Stars mark the Holm-adjusted"
            " $p$ of the paired difference against AGER ($^{\\mathrm{n.s.}}$"
            " $p\\ge0.05$, $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$);"
            " $^{\\dagger}$ marks a cell outside the violation budget."
            " Paired differences with bootstrap intervals and per-backbone"
            " means are given in Supplementary Tables~S1--S3.}"
    )
    tex(fh, "\\end{table}")
    return True


def ablation_table(fh, nums):
    md = {s: cell(nums, "mbv2ee", "cifar100", "gpu", s) for s in ("S3", "S4")}
    tex(fh, "\\begin{table}[t]")
    tex(fh, "\\caption{Ablation of AGER's components on CIFAR-100 under the"
            " two overload scenarios}")
    tex(fh, "\\label{tab:ablation}")
    tex(fh, "\\centering\\footnotesize")
    tex(fh, "\\setlength{\\tabcolsep}{3pt}")
    tex(fh, "\\begin{tabular}{lcccccccc}")
    tex(fh, "\\toprule")
    tex(fh, " & \\multicolumn{4}{c}{S3 bursty} & \\multicolumn{4}{c}"
            "{S4 flash crowd}\\\\")
    tex(fh, "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}")
    tex(fh, "Variant & Acc. & Cond. & Viol. & $E_{\\mathrm{act}}$ & Acc. &"
            " Cond. & Viol. & $E_{\\mathrm{act}}$\\\\")
    tex(fh, "\\midrule")
    for m in ABL:
        if m not in md["S3"]:
            continue
        parts = []
        for s in ("S3", "S4"):
            st = md[s][m]
            v = st["viol"]["mean"] * 100
            flag = "\\textbf{*}" if v > 1.0 else ""
            parts.append(f"{st['acc']['mean']*100:.2f} & "
                         f"{st['acc_cond']['mean']*100:.2f} & {v:.2f}{flag} &"
                         f" {st['e_active_mj']['mean']:.1f}")
        name = "\\textbf{AGER (full)}" if m == "AGER" else m
        tex(fh, f"{name} & " + " & ".join(parts) + "\\\\")
    tex(fh, "\\bottomrule\\end{tabular}")
    tex(fh, "\\footnotetext{Mean over 30 paired runs; every variant re-tuned"
            " with the full protocol. Acc.\\ is on-time accuracy, Cond.\\ the"
            " accuracy among on-time answers, Viol.\\ the violation rate"
            " (per cent; \\textbf{*} marks a breach of the 1\\% budget), and"
            " $E_{\\mathrm{act}}$ the mean active energy per request in mJ.}")
    tex(fh, "\\end{table}")


def small_table(fh, nums, arch, ds, plat, label, caption, scens):
    cells = {s: cell(nums, arch, ds, plat, s) for s in scens}
    if cells[scens[0]] is None:
        return False
    tex(fh, "\\begin{table}[t]")
    tex(fh, f"\\caption{{{caption}}}")
    tex(fh, f"\\label{{{label}}}")
    tex(fh, "\\centering\\footnotesize")
    tex(fh, "\\setlength{\\tabcolsep}{4pt}")
    ncols = 1 + 2 * len(scens)
    tex(fh, "\\begin{tabular}{l" + "c" * (ncols - 1) + "}")
    tex(fh, "\\toprule")
    heads = " & ".join(f"\\multicolumn{{2}}{{c}}{{{SCEN_NAMES[s]}}}"
                       for s in scens)
    tex(fh, f" & {heads}\\\\")
    cm = "".join(f"\\cmidrule(lr){{{2*i+2}-{2*i+3}}}"
                 for i in range(len(scens)))
    tex(fh, cm)
    tex(fh, "Method & " + " & ".join(["Acc. & Viol."] * len(scens)) + "\\\\")
    tex(fh, "\\midrule")
    for m in CAUSAL + REFS:
        if m not in cells[scens[0]]:
            continue
        if m in REFS and m == "AGER-oracleTable":
            continue
        parts = []
        for s in scens:
            st = cells[s][m]
            v = st["viol"]["mean"] * 100
            flag = "$^{\\dagger}$" if v > 1.0 else ""
            parts.append(f"{st['acc']['mean']*100:.2f} & {v:.2f}{flag}")
        name = "\\textbf{AGER (ours)}" if m == "AGER" else m
        if m == "Static-Full" or m == "Oracle":
            tex(fh, "\\midrule") if m == "Static-Full" else None
        tex(fh, f"{name} & " + " & ".join(parts) + "\\\\")
    tex(fh, "\\bottomrule\\end{tabular}")
    tex(fh, "\\footnotetext{As Table~\\ref{tab:main}; mean over 30"
            " paired runs (3 backbone seeds $\\times$ 10 trace seeds). $^{\\dagger}$ marks a cell outside the 1\\%"
            " budget.}")
    tex(fh, "\\end{table}")
    return True


def live_table(fh):
    rows = load_live()
    if not rows:
        return False
    rep = {(r["scenario"], r["method"]) for r in
           load_jsonl("live_results_scaled_rerun.jsonl", LIVE)}
    tex(fh, "\\begin{table}[t]")
    tex(fh, "\\caption{Live end-to-end GPU serving versus matched"
            " simulations on load-normalised traces (CIFAR-100, backbone"
            " seed 0, two trace seeds per scenario)}")
    tex(fh, "\\label{tab:live}")
    tex(fh, "\\centering\\scriptsize")
    tex(fh, "\\setlength{\\tabcolsep}{2pt}")
    tex(fh, "\\begin{tabular}{llcccccccccc}")
    tex(fh, "\\toprule")
    tex(fh, " & & \\multicolumn{3}{c}{on-time acc.\\ (\\%)} & "
            "\\multicolumn{3}{c}{violation (\\%)} & \\multicolumn{2}{c}"
            "{$E_{\\mathrm{wall}}$ (mJ)} & \\multicolumn{2}{c}{per request}\\\\")
    tex(fh, "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}"
            "\\cmidrule(lr){11-12}")
    tex(fh, "Scen. & Method & live & sim-L & sim-P & live & sim-L & sim-P &"
            " live & sim-L & syncs & ctrl ($\\mu$s)\\\\")
    tex(fh, "\\midrule")
    scens = [s for s in ("S3", "S4") if any(r["scenario"] == s for r in rows)]
    for si, scen in enumerate(scens):
        first = True
        for m in CAUSAL + ["Static-Full"]:
            sel = lambda mode: [r for r in rows if r["method"] == m and
                                r["mode"] == mode and r["scenario"] == scen]
            rl, rs, rp = sel("live"), sel("sim_live_profile"), \
                sel("sim_paper_profile")
            if not rl:
                continue
            f = lambda rr, k, s=100, nd=2: (
                f"{s*np.mean([r[k] for r in rr]):.{nd}f}"
                if rr and all(r.get(k) is not None for r in rr) else "--")
            syncs = f"{np.mean([r['sync_per_req'] for r in rl]):.1f}"
            ctrl = f"{np.mean([r['ctrl_us_mean'] for r in rl]):.0f}"
            name = "\\textbf{AGER (ours)}" if m == "AGER" else m
            if (scen, m) in rep:
                name += "$^\\dagger$"
            lab = scen if first else ""
            first = False
            tex(fh, f"{lab} & {name} & {f(rl,'acc')} & {f(rs,'acc')} &"
                    f" {f(rp,'acc')} & {f(rl,'viol')} & {f(rs,'viol')} &"
                    f" {f(rp,'viol')} & {f(rl,'e_wall_mj',1,1)} &"
                    f" {f(rs,'e_wall_mj',1,1)} & {syncs} & {ctrl}\\\\")
        if si < len(scens) - 1:
            tex(fh, "\\midrule")
    tex(fh, "\\bottomrule\\end{tabular}")
    tex(fh, "\\footnotetext{live: the segment-by-segment server of"
            " Section~\\ref{sec:res-live}, with measured service times, a"
            " real device--host synchronisation at every gate read, the"
            " controller in the loop, and board power streamed for the whole"
            " session; sim-L: the simulator on the same arrival trace with"
            " service times drawn from the live-measured service-time"
            " samples; sim-P: the simulator with the offline profile of"
            " Table~\\ref{tab:profile} on the unscaled trace. Live and sim-L"
            " arrival times, rate window and deadline are multiplied by"
            " the ratio of the live to the offline full-network median"
            " latency, so that load and $D/\\ell_K$ equal those of the"
            " benchmark. $E_{\\mathrm{wall}}$ is the energy per"
            " arriving request including idle and queueing periods (live:"
            " mean streamed board power $\\times$ session duration$/N$)."
            " syncs: device--host synchronisations per request; ctrl:"
            " host-side controller time per request (mean). Means over two"
            " trace seeds of 20{,}000 requests."
            + (" $^\\dagger$One trace seed repeated in a second session"
               " because host contention disturbed the first"
               " (Section~\\ref{sec:res-live})." if rep else "") + "}")
    tex(fh, "\\end{table}")
    return True


def energy_table(fh, nums):
    """Active and wall-clock energy per request, every causal method and
    scenario, GPU datasets."""
    tex(fh, "\\begin{table}[p]")
    tex(fh, "\\caption{Energy per request (mJ) by method and scenario on the"
            " GPU profiles: active energy $E_{\\mathrm{act}}$ / wall-clock"
            " energy $E_{\\mathrm{wall}}$}")
    tex(fh, "\\label{tab:energy}")
    tex(fh, "\\centering\\scriptsize")
    tex(fh, "\\setlength{\\tabcolsep}{1.8pt}")
    tex(fh, "\\begin{tabular}{llcccc}")
    tex(fh, "\\toprule")
    tex(fh, "Dataset & Method & S1 & S2 & S3 & S4\\\\")
    tex(fh, "\\midrule")
    combos = [("mbv2ee", "cifar10", "CIFAR-10"),
              ("mbv2ee", "cifar100", "CIFAR-100"),
              ("mbv2ee64", "tinyimagenet", "Tiny ImageNet"),
              ("res18ee", "cifar100", "CIFAR-100 (R18)")]
    combos = [c for c in combos if cell(nums, c[0], c[1], "gpu", "S1")]
    for ci, (arch, ds, lab) in enumerate(combos):
        first = True
        for m in CAUSAL + ["Static-Full", "Oracle"]:
            cs = [cell(nums, arch, ds, "gpu", s) for s in
                  ("S1", "S2", "S3", "S4")]
            if any(c is None or m not in c for c in cs):
                continue
            parts = []
            for c in cs:
                ea = c[m]["e_active_mj"]["mean"]
                ew = c[m].get("e_wall_mj", {}).get("mean")
                parts.append(f"{ea:.1f} / {ew:.1f}" if ew is not None
                             else f"{ea:.1f}")
            name = "\\textbf{AGER}" if m == "AGER" else m
            tex(fh, f"{lab if first else ''} & {name} & "
                    + " & ".join(parts) + "\\\\")
            first = False
        if ci < len(combos) - 1:
            tex(fh, "\\midrule")
    tex(fh, "\\bottomrule\\end{tabular}")
    tex(fh, "\\footnotetext{Means over 30 paired runs. $E_{\\mathrm{act}}$:"
            " measured loop power of the exit served $\\times$ its service"
            " time, averaged over requests; $E_{\\mathrm{wall}}$ adds the"
            " measured idle board power over every interval in which the"
            " queue is empty, divided by the number of arriving requests"
            " (Section~\\ref{sec:model-serving}).}")
    tex(fh, "\\end{table}")
    return True

def perbb_table(fh, nums):
    """Paired diffs AGER - baseline with CIs, per-backbone means and Holm p
    for the primary family; one table per dataset."""
    for (arch, ds) in [("mbv2ee", "cifar10"), ("mbv2ee", "cifar100"),
                       ("mbv2ee64", "tinyimagenet")]:
        if cell(nums, arch, ds, "gpu", "S1") is None:
            continue
        tex(fh, "\\begin{table}[p]")
        tex(fh, "\\caption{Paired differences (AGER $-$ baseline) in on-time"
                f" accuracy on {DS_LABEL[ds]} (GPU profile): mean,"
                " two-level-bootstrap 95\\% interval, per-backbone means, and"
                " Holm-adjusted Wilcoxon $p$}")
        tex(fh, f"\\label{{tab:perbb-{ds}}}")
        tex(fh, "\\centering\\scriptsize")
        tex(fh, "\\setlength{\\tabcolsep}{3pt}")
        tex(fh, "\\begin{tabular}{llcccccc}")
        tex(fh, "\\toprule")
        tex(fh, "Scenario & Baseline & $\\Delta$ & 95\\% CI &"
                " bb0 & bb1 & bb2 & $p$ (Holm)\\\\")
        tex(fh, "\\midrule")
        for scen in ["S1", "S2", "S3", "S4"]:
            md = cell(nums, arch, ds, "gpu", scen)
            if md is None:
                continue
            first = True
            for m in CAUSAL[1:]:
                pv = md.get("_paired_vs_AGER", {}).get(m, {}).get("acc")
                if pv is None:
                    continue
                bb = [pv["per_backbone"].get(str(b), {}).get("mean")
                      for b in (0, 1, 2)]
                bbs = " & ".join(f"{v*100:+.2f}" if v is not None else "--"
                                 for v in bb)
                ci = (f"[{pv['boot_ci'][0]*100:+.2f}, "
                      f"{pv['boot_ci'][1]*100:+.2f}]")
                p = pv.get("holm_p")
                ps = f"{p:.1e}" if p is not None and p < 1e-3 else \
                    (f"{p:.3f}" if p is not None else "--")
                lab = scen if first else ""
                tex(fh, f"{lab} & {m} & {pv['mean']*100:+.2f} &"
                        f" {ci} & {bbs} & {ps}\\\\")
                first = False
            if scen != "S4":
                tex(fh, "\\midrule")
        tex(fh, "\\bottomrule\\end{tabular}")
        tex(fh, "\\footnotetext{Differences in percentage points over the 30"
                " paired runs (positive favours AGER); bb$j$ is the mean"
                " difference on backbone seed $j$. $p$ values are"
                " Holm-adjusted over the"
                f" {nums.get('primary_family_size','--')} primary"
                " comparisons.}")
        tex(fh, "\\end{table}")
        tex(fh, "")


def _prof(arch):
    p = os.path.join(ROOT, "real_runs", "edge", "profile",
                     f"{arch}_profile.json")
    return json.load(open(p)) if os.path.exists(p) else None


def _macs(arch, ds):
    p = os.path.join(ROOT, "real_runs", "edge", "backbones",
                     f"{arch}_{ds}_s0", "metrics.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p)).get("macs_per_exit")


def profile_table(fh):
    """Measured per-exit profile of every backbone used."""
    tex(fh, "\\begin{table}[t]")
    tex(fh, "\\caption{Measured per-exit profiles at batch size 1"
            " (median of 500 timed passes; $\\pm$ gives the standard"
            " deviation used as jitter)}")
    tex(fh, "\\label{tab:profile}")
    tex(fh, "\\centering\\footnotesize")
    tex(fh, "\\setlength{\\tabcolsep}{3pt}")
    tex(fh, "\\begin{tabular}{llcccc}")
    tex(fh, "\\toprule")
    tex(fh, "Backbone & Quantity & Exit 1 & Exit 2 & Exit 3 & Exit 4\\\\")
    tex(fh, "\\midrule")
    blocks = [("mbv2ee", "cifar100", "MobileNetV2, CIFAR"),
              ("mbv2ee64", "tinyimagenet", "MobileNetV2, Tiny ImageNet"),
              ("res18ee", "cifar100", "ResNet-18, CIFAR")]
    first_block = True
    for arch, ds, lab in blocks:
        P = _prof(arch)
        if P is None:
            continue
        if not first_block:
            tex(fh, "\\midrule")
        first_block = False
        rows = []
        mac = _macs(arch, ds)
        if mac:
            rows.append(("MACs (M)", [f"{m/1e6:.1f}" for m in mac]))
        g = P["gpu_latency"]
        rows.append(("GPU seq.\\ (ms)",
                     [f"{e['median_ms']:.2f}$\\pm${e['std_ms']:.2f}"
                      for e in g["seq"]]))
        rows.append(("GPU direct (ms)",
                     [f"{e['median_ms']:.2f}" for e in g["prefix"]]))
        if "gpu_energy" in P:
            rows.append(("GPU power (W)",
                         [f"{e['loop_power_w']:.1f}" for e in P["gpu_energy"]]))
            rows.append(("GPU energy (mJ)",
                         [f"{e['loop_power_w']*s['median_ms']:.1f}"
                          for e, s in zip(P["gpu_energy"], g["seq"])]))
        if "cpu_latency" in P and arch != "res18ee":
            rows.append(("CPU seq.\\ (ms)",
                         [f"{e['median_ms']:.2f}$\\pm${e['std_ms']:.2f}"
                          for e in P["cpu_latency"]["seq"]]))
        for i, (q, vals) in enumerate(rows):
            name = lab if i == 0 else ""
            tex(fh, f"{name} & {q} & " + " & ".join(vals) + "\\\\")
        if "gpu_idle_power_w" in P:
            tex(fh, f" & GPU idle power (W) & \\multicolumn{{4}}{{c}}"
                    f"{{{P['gpu_idle_power_w']:.1f}}}\\\\")
    tex(fh, "\\bottomrule\\end{tabular}")
    tex(fh, "\\footnotetext{MACs are analytic; everything else is measured"
            " on the test laptop. Sequential (seq.) mode computes every gate"
            " head up to the exit, as adaptive policies execute; direct mode"
            " runs the prefix of the exit only. Energy per request is mean"
            " loop board power times sequential median latency. The CPU"
            " profile uses 4 threads and has no power measurement.}")
    tex(fh, "\\end{table}")

def tuned_table(fh):
    p = os.path.join(BENCH, "tuned_r1.json")
    if not os.path.exists(p):
        return False
    tuned = json.load(open(p))
    import collections
    vals = collections.defaultdict(lambda: collections.defaultdict(set))
    for cfg, md in tuned.items():
        for m, res in md.items():
            for k, v in res.get("params", {}).items():
                vals[m][k].add(round(float(v), 4))
    tex(fh, "\\begin{table}[t]")
    tex(fh, "\\caption{Tuned values selected on validation traces"
            " (all backbone seeds, datasets and latency profiles)}")
    tex(fh, "\\label{tab:tuned}")
    tex(fh, "\\centering\\footnotesize")
    tex(fh, "\\begin{tabular}{ll}")
    tex(fh, "\\toprule Method & Values selected\\\\\\midrule")
    names = {"kappa": "$\\kappa$", "eta": "$\\eta$", "theta": "$\\theta$",
             "theta0": "$\\theta_0$", "beta": "$\\beta$", "tau": "$\\tau$",
             "u": "$u$"}
    for m in CAUSAL + ["BranchyNet", "SDN", "AGER-oracleTable"] + ABL[1:-1]:
        if m not in vals:
            continue
        ps = []
        for k in ("kappa", "theta0", "beta", "theta", "tau", "u", "eta"):
            if k not in vals[m]:
                continue
            vs = sorted(vals[m][k])
            if len(vs) == 1:
                rngv = f"{vs[0]:g}"
            elif len(vs) <= 4:
                rngv = ", ".join(f"{v:g}" for v in vs)
                rngv = "$\\{" + rngv + "\\}$"
            else:
                rngv = f"{vs[0]:g}--{vs[-1]:g}"
            ps.append(f"{names[k]}: {rngv}")
        tex(fh, f"{m} & " + "; ".join(ps) + "\\\\")
    tex(fh, "\\bottomrule\\end{tabular}")
    tex(fh, "\\footnotetext{Each row spans the values selected across"
            " backbone seeds, datasets and platforms; the per-configuration"
            " values are in the released \\texttt{tuned\\_r1.json}.}")
    tex(fh, "\\end{table}")
    return True


def backbone_table(fh):
    blocks = [("mbv2ee", "cifar10", "MobileNetV2-EE / CIFAR-10"),
              ("mbv2ee", "cifar100", "MobileNetV2-EE / CIFAR-100"),
              ("mbv2ee64", "tinyimagenet", "MobileNetV2-EE / Tiny ImageNet"),
              ("res18ee", "cifar100", "ResNet18-EE / CIFAR-100")]
    tex(fh, "\\begin{table}[t]")
    tex(fh, "\\caption{Per-exit test accuracy (\\%, mean$\\pm$std over three"
            " seeds) and size of the trained multi-exit backbones}")
    tex(fh, "\\label{tab:backbone}")
    tex(fh, "\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}")
    tex(fh, "\\begin{tabular}{lccccc}")
    tex(fh, "\\toprule")
    tex(fh, "Backbone / dataset & Params (M) & Exit 1 & Exit 2 & Exit 3 &"
            " Exit 4\\\\")
    tex(fh, "\\midrule")
    for arch, ds, lab in blocks:
        accs, par = [], None
        for b in (0, 1, 2):
            p = os.path.join(ROOT, "real_runs", "edge", "backbones",
                             f"{arch}_{ds}_s{b}", "metrics.json")
            if os.path.exists(p):
                j = json.load(open(p))
                accs.append(j["test_acc"])
                par = j["params"]
        if not accs:
            continue
        a = np.array(accs) * 100
        sd = a.std(0, ddof=1) if len(a) > 1 else np.zeros(4)
        cells = " & ".join(f"{m:.2f}$\\pm${s:.2f}" for m, s in
                           zip(a.mean(0), sd))
        note = "" if len(a) == 3 else f"$^{{({len(a)}\\ \\mathrm{{seed}})}}$"
        tex(fh, f"{lab}{note} & {par/1e6:.2f} & {cells}\\\\")
    tex(fh, "\\bottomrule\\end{tabular}")
    tex(fh, "\\end{table}")


def hyper_table(fh):
    p = os.path.join(BENCH, "tuned_r1.json")
    tuned = json.load(open(p)) if os.path.exists(p) else {}
    tex(fh, "\\begin{table}[t]")
    tex(fh, "\\caption{Complete parameter settings of AGER}")
    tex(fh, "\\label{tab:hyper}")
    tex(fh, "\\centering\\footnotesize")
    tex(fh, "\\begin{tabular}{lll}")
    tex(fh, "\\toprule")
    tex(fh, "Symbol & Meaning & Value \\\\")
    tex(fh, "\\midrule")
    tex(fh, "\\multicolumn{3}{l}{\\emph{Fixed a priori from units"
            " (Section~\\ref{sec:method-pressure}); swept in"
            " Section~\\ref{sec:res-sens}}}\\\\")
    for r in ["$\\gamma_1$ & anticipation gain & 4.0",
              "$\\gamma_2$ & backlog gain & 1.0",
              "$\\gamma_3$ & debt gain & 1.0",
              "$\\rho_0$ & anticipation threshold & 0.70",
              "$W$ & arrival-rate window & 0.25\\,s",
              "$\\bar Q$ & backlog normaliser & 20 requests",
              "$\\delta$ & debt-queue step & 0.05",
              "-- & gain-table bins & 10, fallback below 20 samples"]:
        tex(fh, r + "\\\\")
    tex(fh, "\\midrule")
    tex(fh, "\\multicolumn{3}{l}{\\emph{Set by the operator}}\\\\")
    tex(fh, "$\\varepsilon$ & violation budget & 1\\%\\\\")
    tex(fh, "$D$ & relative deadline & $4\\ell_K$\\\\")
    tex(fh, "\\midrule")
    tex(fh, "\\multicolumn{3}{l}{\\emph{Tuned jointly on validation S1 and"
            " S3 traces, per backbone seed and profile}}\\\\")
    tex(fh, "$\\kappa$ & base price & 15 values, $0.002$--$2.0$\\\\")
    tex(fh, "$\\eta$ & guard reserve & 11 values, $0$--$3$\\\\")
    tex(fh, "\\midrule")
    tex(fh, "\\multicolumn{3}{l}{\\emph{Values selected for AGER across the"
            " three backbone seeds}}\\\\")
    labs = [("mbv2ee", "cifar10", "gpu", "MobileNetV2 / CIFAR-10, GPU"),
            ("mbv2ee", "cifar100", "gpu", "MobileNetV2 / CIFAR-100, GPU"),
            ("mbv2ee64", "tinyimagenet", "gpu",
             "MobileNetV2 / Tiny ImageNet, GPU"),
            ("res18ee", "cifar100", "gpu", "ResNet18 / CIFAR-100, GPU"),
            ("mbv2ee", "cifar10", "cpu", "MobileNetV2 / CIFAR-10, CPU"),
            ("mbv2ee", "cifar100", "cpu", "MobileNetV2 / CIFAR-100, CPU")]
    for arch, ds, plat, lab in labs:
        ks, es = set(), set()
        for b in (0, 1, 2):
            e = tuned.get(f"{arch}_{ds}_s{b}_{plat}", {}).get("AGER")
            if e:
                ks.add(round(float(e["params"]["kappa"]), 4))
                es.add(round(float(e["params"]["eta"]), 4))
        if not ks:
            continue
        f = lambda s: (f"{min(s):g}" if len(s) == 1 else
                       "\\{" + ",".join(f"{v:g}" for v in sorted(s)) + "\\}")
        tex(fh, f"\\multicolumn{{2}}{{l}}{{{lab}}} & $\\kappa\\in{f(ks)}$,"
                f" $\\eta\\in{f(es)}$\\\\")
    tex(fh, "\\bottomrule\\end{tabular}")
    tex(fh, "\\footnotetext{Validation traces use seeds 1000--1002 (S1) and"
            " 1500--1502 (S3) with 8{,}000 requests, disjoint from the ten"
            " evaluation trace seeds and their 20{,}000 requests. The values"
            " selected for every baseline are listed in"
            " Supplementary Table~S4.}")
    tex(fh, "\\end{table}")

# ------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", action="store_true")
    args = ap.parse_args()
    nums = load_numbers()
    fig_tradeoff(nums, "mbv2ee", "cifar100")
    fig_tradeoff(nums, "mbv2ee", "cifar10")
    fig_tradeoff(nums, "mbv2ee64", "tinyimagenet")
    fig_ablation(nums)
    fig_sens()
    fig_load(nums)
    fig_deadline(nums)
    fig_live()
    if args.timeline:
        fig_timeline()
    with open(os.path.join(MS, "tab_main_cifar100.tex"), "w") as fh:
        main_table(fh, nums, "mbv2ee", "cifar100", "tab:main",
                   "Main benchmark on CIFAR-100 across the four load regimes")
    with open(os.path.join(MS, "tab_main_cifar10.tex"), "w") as fh:
        main_table(fh, nums, "mbv2ee", "cifar10", "tab:main10",
                   "Main benchmark on CIFAR-10 across the four load regimes")
    with open(os.path.join(MS, "tab_main_tin.tex"), "w") as fh:
        main_table(fh, nums, "mbv2ee64", "tinyimagenet", "tab:maintin",
                   "Main benchmark on Tiny ImageNet ($64\\times64$) across"
                   " the four load regimes")
    with open(os.path.join(MS, "tab_ablation.tex"), "w") as fh:
        ablation_table(fh, nums)
    with open(os.path.join(MS, "tab_res18.tex"), "w") as fh:
        small_table(fh, nums, "res18ee", "cifar100", "gpu", "tab:res18",
                    "ResNet-18-EE backbone on CIFAR-100 (GPU profile)",
                    ["S1", "S2", "S3", "S4"])
    with open(os.path.join(MS, "tab_cpu.tex"), "w") as fh:
        small_table(fh, nums, "mbv2ee", "cifar100", "cpu", "tab:cpu",
                    "CPU-only latency profile on CIFAR-100",
                    ["S1", "S3", "S4"])
        fh.write("\n")
        small_table(fh, nums, "mbv2ee", "cifar10", "cpu", "tab:cpu10",
                    "CPU-only latency profile on CIFAR-10",
                    ["S1", "S3", "S4"])
        fh.write("\n")
        small_table(fh, nums, "mbv2ee64", "tinyimagenet", "cpu", "tab:cputin",
                    "CPU-only latency profile on Tiny ImageNet",
                    ["S1", "S3", "S4"])
    with open(os.path.join(MS, "tab_live.tex"), "w") as fh:
        live_table(fh)
    with open(os.path.join(MS, "tab_energy.tex"), "w") as fh:
        energy_table(fh, nums)
    with open(os.path.join(MS, "tab_perbb.tex"), "w") as fh:
        perbb_table(fh, nums)
    with open(os.path.join(MS, "tab_tuned.tex"), "w") as fh:
        tuned_table(fh)
    with open(os.path.join(MS, "tab_profile.tex"), "w") as fh:
        profile_table(fh)
    with open(os.path.join(MS, "tab_backbone.tex"), "w") as fh:
        backbone_table(fh)
    with open(os.path.join(MS, "tab_hyper.tex"), "w") as fh:
        hyper_table(fh)
    print("figures ->", FIGS)
    print("tables  ->", MS)


if __name__ == "__main__":
    main()
