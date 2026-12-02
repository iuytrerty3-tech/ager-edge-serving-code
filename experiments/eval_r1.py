"""Aggregate revision-1 results into numbers_r1.json.

Statistics (per dataset x platform x scenario):
  * mean and std over the 30 runs (3 backbone seeds x 10 trace seeds);
  * paired differences AGER - baseline: per-backbone mean with a 95% t
    interval over its 10 traces, and an overall mean with a two-level
    (hierarchical) bootstrap 95% interval that resamples backbones and
    then traces within each resampled backbone (B = 10000);
  * two-sided Wilcoxon signed-rank p over the 30 pairs, reported with
    Holm adjustment over the pre-declared primary family (AGER vs each
    causal baseline, every scenario, the three GPU datasets); all other
    comparisons are exploratory and reported unadjusted.
"""

import json, os
from collections import defaultdict

import numpy as np
from scipy.stats import t as tdist, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "real_runs", "edge", "bench_r1")
METRICS = ["acc", "acc_cond", "acc_served", "viol", "mean_lat_ms",
           "p95_lat_ms", "p99_lat_ms", "e_active_mj", "e_wall_mj",
           "mean_exit", "z_bound_slack", "max_backlog"]
BASELINES = ["BranchyNet+G", "SDN+G", "SDN-Q+G", "SPINN+G", "Edgent+G",
             "DQN+G"]
ABL = ["AGER-noAnticip", "AGER-fixedPrice", "AGER-noHorizon",
       "AGER-noGuard", "AGER-noCalib", "AGER-margin", "AGER-oracleTable"]
PRIMARY_DS = [("mbv2ee", "cifar10"), ("mbv2ee", "cifar100"),
              ("mbv2ee64", "tinyimagenet")]
B = 10000


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def holm(ps):
    """Holm step-down adjusted p-values, same order as input."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(run, 1.0)
    return adj.tolist()


def hier_boot(diff_by_bb, rng):
    """diff_by_bb: list of arrays (one per backbone) of paired diffs.
    Vectorised: resample backbones, then traces within each resampled
    backbone, for all B replicates at once."""
    arrs = [np.asarray(a) for a in diff_by_bb]
    nb = len(arrs)
    T = max(len(a) for a in arrs)
    pad = np.stack([np.resize(a, T) for a in arrs])  # [nb, T]
    bb_idx = rng.randint(0, nb, (B, nb))
    tr_idx = rng.randint(0, T, (B, nb, T))
    means = pad[bb_idx[:, :, None], tr_idx].mean(axis=(1, 2))
    return [float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5))]


def paired(rows_a, rows_b, metric, rng):
    """rows_*: dict (bseed, tseed) -> row."""
    keys = sorted(set(rows_a) & set(rows_b))
    d = np.array([rows_a[k][metric] - rows_b[k][metric] for k in keys])
    by_bb = defaultdict(list)
    for k, v in zip(keys, d):
        by_bb[k[0]].append(v)
    per_bb = {}
    for bs, v in sorted(by_bb.items()):
        v = np.array(v)
        se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        h = tdist.ppf(0.975, len(v) - 1) * se if len(v) > 1 else 0.0
        per_bb[str(bs)] = {"mean": float(v.mean()),
                           "ci": [float(v.mean() - h), float(v.mean() + h)],
                           "n": len(v)}
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return {"mean": float(d.mean()), "n": len(d),
            "boot_ci": hier_boot(list(by_bb.values()), rng),
            "per_backbone": per_bb,
            "n_bb_positive": int(sum(v["mean"] > 0
                                     for v in per_bb.values())),
            "wilcoxon_p": p}


def summarise(rows, group_keys):
    g = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        g[tuple(r[k] for k in group_keys)][r["method"]][
            (r["bseed"], r["tseed"])] = r
    return g


def stats_of(rr):
    out = {}
    for m in METRICS:
        v = np.array([r[m] for r in rr.values() if r.get(m) is not None],
                     float)
        if len(v) == 0:
            continue
        out[m] = {"mean": float(v.mean()),
                  "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        bb = defaultdict(list)
        for k, r in rr.items():
            if r.get(m) is not None:
                bb[k[0]].append(r[m])
        out[m]["per_backbone"] = {str(b): float(np.mean(x))
                                  for b, x in sorted(bb.items())}
    out["exit_frac"] = np.mean([r["exit_frac"] for r in rr.values()],
                               0).tolist()
    out["val_feasible"] = all(r.get("val_feasible", True)
                              for r in rr.values())
    out["params"] = {str(k[0]): r.get("params", {})
                     for k, r in rr.items() if k[1] == 0}
    out["budget_ok"] = out["viol"]["mean"] <= 0.01
    return out


def main():
    rng = np.random.RandomState(12345)
    numbers = {}
    rows = load("results_main.jsonl") + load(
        "results_main_tinyimagenet.jsonl")
    g = summarise(rows, ["arch", "dataset", "platform", "scenario"])
    main_out = {}
    family = []
    for key, md in sorted(g.items()):
        arch, ds, plat, scen = key
        name = f"{arch}_{ds}_{plat}_{scen}"
        e = {m: stats_of(rr) for m, rr in md.items()}
        cmp = {}
        if "AGER" in md:
            for other in BASELINES + ABL + ["Static-Full", "Oracle"]:
                if other not in md:
                    continue
                cmp[other] = {met: paired(md["AGER"], md[other], met, rng)
                              for met in ("acc", "acc_cond", "viol",
                                          "e_active_mj", "e_wall_mj")
                              if md["AGER"][(0, 0)].get(met) is not None}
                if (plat == "gpu" and (arch, ds) in PRIMARY_DS
                        and other in BASELINES):
                    family.append((name, other))
        e["_paired_vs_AGER"] = cmp
        main_out[name] = e
        print("aggregated", name, flush=True)
    ps = [main_out[n]["_paired_vs_AGER"][o]["acc"]["wilcoxon_p"]
          for n, o in family]
    adj = holm(ps) if ps else []
    for (n, o), a in zip(family, adj):
        main_out[n]["_paired_vs_AGER"][o]["acc"]["holm_p"] = a
    numbers["main"] = main_out
    numbers["primary_family_size"] = len(family)

    for fname, xkey in [("results_load.jsonl", "load_scale"),
                        ("results_deadline.jsonl", "deadline_mult")]:
        rr = load(fname)
        if not rr:
            continue
        gg = summarise(rr, ["dataset", xkey])
        sec = {}
        for (ds, x), md in sorted(gg.items()):
            e = {m: {met: stats_of(r)[met]["mean"]
                     for met in ("acc", "acc_cond", "viol", "e_active_mj",
                                 "mean_exit")}
                 for m, r in md.items()}
            if "AGER" in md:
                e["_paired_vs_AGER"] = {
                    o: paired(md["AGER"], md[o], "acc", rng)
                    for o in BASELINES if o in md}
            sec[f"{ds}_{x}"] = e
        numbers[xkey] = sec

    rr = load("results_sens.jsonl")
    if rr:
        gg = defaultdict(lambda: defaultdict(dict))
        for r in rr:
            gg[(r["scenario"], r["tag"])][r["method"]][
                (r["bseed"], r["tseed"])] = r
        sens = {}
        for (scen, tag), md in sorted(gg.items()):
            s = stats_of(md["AGER"])
            sens[f"{scen}|{tag}"] = {m: s[m] for m in
                                     ("acc", "acc_cond", "viol",
                                      "e_active_mj", "mean_exit")}
        numbers["sens"] = sens

    with open(os.path.join(OUT, "numbers_r1.json"), "w") as f:
        json.dump(numbers, f, indent=1)
    print("numbers_r1.json written")


if __name__ == "__main__":
    main()
