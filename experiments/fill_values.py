"""Compute the scalar manuscript placeholders from the benchmark outputs
and merge them into fills.json.  Manually written entries (the @...BODY@
prose paragraphs) are kept; computed entries are refreshed.

Run after eval_r1.py (numbers_r1.json), gen_report_r1.py --timeline
(timeline_numbers.json) and the live server runs (live_results.jsonl).
"""
import json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "real_runs", "edge", "bench_r1")
LIVE = os.path.join(ROOT, "real_runs", "edge", "live")
MS = os.environ.get("AGER_PAPER_DIR",
                    os.path.join(ROOT, "paper"))

nums = json.load(open(os.path.join(BENCH, "numbers_r1.json")))
MAIN = nums["main"]
GPU_DS = [("mbv2ee", "cifar10"), ("mbv2ee", "cifar100"),
          ("mbv2ee64", "tinyimagenet")]
SCENS = ["S1", "S2", "S3", "S4"]

fills = {}
fp = os.path.join(MS, "fills.json")
if os.path.exists(fp):
    fills = json.load(open(fp, encoding="utf-8"))


def cell(arch, ds, scen, plat="gpu"):
    return MAIN.get(f"{arch}_{ds}_{plat}_{scen}")


def pct_range(vals, nd=0):
    lo, hi = min(vals), max(vals)
    f = f"{{:.{nd}f}}"
    return (f.format(lo) if lo == hi else
            f.format(lo) + "--" + f.format(hi))


# ---- Tiny ImageNet exit curve (from backbone metrics)
accs = []
for b in (0, 1, 2):
    p = os.path.join(ROOT, "real_runs", "edge", "backbones",
                     f"mbv2ee64_tinyimagenet_s{b}", "metrics.json")
    if os.path.exists(p):
        accs.append(json.load(open(p))["test_acc"])
if accs:
    a = 100 * np.mean(accs, 0)
    fills["\\TINCURVE"] = (f"{a[3]-a[0]:.1f}\\,pp from exit 1 to exit 4 "
                          f"({a[0]:.1f}\\% to {a[3]:.1f}\\%)")

# ---- accuracy statement: AGER vs SDN-Q+G on the GPU datasets
diffs = []
for arch, ds in GPU_DS:
    for s in SCENS:
        md = cell(arch, ds, s)
        if md and "SDN-Q+G" in md:
            diffs.append(100 * (md["AGER"]["acc"]["mean"]
                                - md["SDN-Q+G"]["acc"]["mean"]))
if diffs:
    lo, hi = min(diffs), max(diffs)
    if lo >= -0.05:
        s = (f"never worse than the backlog-scheduled threshold "
             f"(worst cell ${lo:+.2f}$ points) and up to ${hi:+.2f}$ "
             f"points ahead")
    else:
        s = (f"within ${lo:+.2f}$ to ${hi:+.2f}$ accuracy points of the "
             f"strongest load-adaptive threshold in every cell")
    fills["@ACCSTATEMENT@"] = s

# ---- energy statement: AGER active energy vs SDN-Q+G across GPU cells
sav = []
for arch, ds in GPU_DS:
    for s in SCENS:
        md = cell(arch, ds, s)
        if md and "SDN-Q+G" in md:
            ea, eb = (md["AGER"]["e_active_mj"]["mean"],
                      md["SDN-Q+G"]["e_active_mj"]["mean"])
            sav.append(100 * (1 - ea / eb))
if sav:
    r = pct_range(sav)
    fills["@ENGSTATEMENT@"] = r + "\\%"
    fills["\\ENGCITE"] = r + "\\%"

# ---- anticipation gain: AGER minus AGER-noAnticip on overload scenarios
g = []
for s in ("S3", "S4"):
    md = cell("mbv2ee", "cifar100", s)
    if md and "AGER-noAnticip" in md:
        g.append(100 * (md["AGER"]["acc"]["mean"]
                        - md["AGER-noAnticip"]["acc"]["mean"]))
if g:
    v = f"{np.mean(g):.2f}".rstrip("0").rstrip(".")
    fills["@ANTICIPGAIN@"] = v
    fills["\\NOANTICIP"] = v

# ---- guard-free thresholds violation range under overload (CIFAR-100)
gf = []
for s in ("S3", "S4"):
    md = cell("mbv2ee", "cifar100", s)
    if md:
        for m in ("BranchyNet", "SDN"):
            if m in md:
                gf.append(100 * md[m]["viol"]["mean"])
if gf:
    fills["@GUARDFREE@"] = pct_range(gf) + "\\%"

# ---- eta-zero (per-request guard) violation on overload
ez = []
for s in ("S3", "S4"):
    md = cell("mbv2ee", "cifar100", s)
    if md and "AGER-noHorizon" in md:
        ez.append(100 * md["AGER-noHorizon"]["viol"]["mean"])
if ez:
    fills["@ETAZERO@"] = pct_range(ez, 2) + "\\%"

# ---- Static-Full violations and energy overhead
sfv, sfe = [], []
for arch, ds in GPU_DS:
    for s in SCENS:
        md = cell(arch, ds, s)
        if md and "Static-Full" in md:
            sfv.append(100 * md["Static-Full"]["viol"]["mean"])
            sfe.append(100 * (md["Static-Full"]["e_active_mj"]["mean"]
                              / md["AGER"]["e_active_mj"]["mean"] - 1))
if sfv:
    fills["@STATICFULL@"] = pct_range(sfv, 1) + "\\%"
if sfe:
    fills["@STATICFULLENG@"] = pct_range(sfe) + "\\%"

# ---- oracle references (CIFAR-100 overload scenarios)
otg, og = [], []
for s in ("S3", "S4"):
    md = cell("mbv2ee", "cifar100", s)
    if md:
        if "AGER-oracleTable" in md:
            otg.append(100 * (md["AGER-oracleTable"]["acc"]["mean"]
                              - md["AGER"]["acc"]["mean"]))
        if "Oracle" in md:
            og.append(100 * (md["Oracle"]["acc"]["mean"]
                             - md["AGER"]["acc"]["mean"]))
if otg:
    fills["\\ORACLETABLEGAP"] = pct_range(otg, 2)
if og:
    fills["\\ORAGAP"] = pct_range(og, 1)

# ---- live server numbers (load-normalised traces; repeated blocks
# replace disturbed first-session blocks, see gen_report_r1.load_live)
def _jl(name):
    p = os.path.join(LIVE, name)
    return [json.loads(l) for l in open(p, encoding="utf-8")] \
        if os.path.exists(p) else []


_rows = _jl("live_results_scaled.jsonl")
_rep = _jl("live_results_scaled_rerun.jsonl")
_keys = {(r["scenario"], r["tseed"], r["method"]) for r in _rep}
rows = [r for r in _rows if (r["scenario"], r["tseed"], r["method"])
        not in _keys] + _rep
live = [r for r in rows if r["mode"] == "live"]
if live:
    simL = [r for r in rows if r["mode"] == "sim_live_profile"]
    GUARDED = ["AGER", "BranchyNet+G", "SDN+G", "SDN-Q+G", "SPINN+G",
               "Edgent+G", "DQN+G"]

    def lm(rr, m, s, k):
        v = [r[k] for r in rr if r["method"] == m and r["scenario"] == s]
        return np.mean(v) if v else None
    scens = sorted({r["scenario"] for r in live})
    dacc = [abs(lm(live, m, s, "acc") - lm(simL, m, s, "acc"))
            for m in GUARDED for s in scens]
    fills["\\LIVEGAP"] = f"{100*np.median(dacc):.1f} accuracy points"
    fills["\\LIVEGAPMAX"] = f"{100*max(dacc):.1f}"
    av = [lm(live, "AGER", s, "viol") for s in scens]
    fills["\\LIVEAGERVIOL"] = f"{100*min(av):.2f}--{100*max(av):.2f}\\%"
    bv = [lm(live, m, s, "viol") for m in GUARDED[1:] for s in scens]
    fills["\\LIVEVIOLRANGE"] = f"{100*min(bv):.2f}--{100*max(bv):.2f}\\%"
    tie = [100 * (lm(live, "AGER", s, "acc") - lm(live, "SDN-Q+G", s, "acc"))
           for s in scens]
    fills["\\LIVETIE"] = f"${min(tie):+.2f}$ to ${max(tie):+.2f}$"
    for k in ("@LIVESTATEMENT@", "\\LIVEMAXVIOL"):
        fills.pop(k, None)
    es = [100 * (1 - lm(live, "AGER", s, "e_wall_mj")
                 / lm(live, "SDN-Q+G", s, "e_wall_mj")) for s in scens]
    fills["\\LIVEENG"] = f"{min(es):.0f}--{max(es):.0f}\\%"
    sess = os.path.join(LIVE, "live_session_scaled.json")
    if os.path.exists(sess):
        ts = json.load(open(sess, encoding="utf-8"))["time_scale"]
        fills["@LIVESLOW@"] = f"{ts:.2f} times"
    dist = [r["viol"] for r in _rows if r["mode"] == "live"
            and r["method"] != "Static-Full"
            and (r["scenario"], r["tseed"], r["method"]) in _keys]
    if dist:
        fills["@LIVEDISTMAX@"] = f"{100*max(dist):.0f}\\%"
    ctrl = [r["ctrl_us_mean"] for r in live]
    syncs = [r["sync_per_req"] for r in live
             if r["method"] not in ("Edgent+G", "Static-Full")]
    fills["\\CTRLUS"] = f"{np.mean(ctrl):.0f}\\,$\\mu$s"
    fills["\\SYNCCOST"] = (f"{min(syncs):.1f}--{max(syncs):.1f} read-backs "
                          f"per request")
json.dump(fills, open(fp, "w", encoding="utf-8"), indent=1,
          ensure_ascii=False)
print(json.dumps(fills, indent=1, ensure_ascii=False))
