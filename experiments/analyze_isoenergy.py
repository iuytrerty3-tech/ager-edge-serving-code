"""Iso-energy / iso-accuracy comparison from results_isoenergy.jsonl.

For each configuration and scenario, every method's sweep gives one
(mean active energy, mean on-time accuracy, mean violation) point per
knob value (mean over 3 backbone seeds x 10 trace seeds). Points whose
mean violation exceeds the 1% budget are dropped, the Pareto frontier is
taken, and it is interpolated linearly in energy. Reported:
  dacc  = AGER(tuned) accuracy - baseline frontier accuracy at AGER's energy
  dener = baseline frontier energy needed to reach AGER's accuracy,
          relative to AGER's energy (percent), None if unreachable."""
import json, collections, os, sys
import numpy as np
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "real_runs",
                 "edge", "bench_r1", "results_isoenergy.jsonl")
rows = [json.loads(l) for l in open(F, encoding="utf-8") if l.strip()]
agg = collections.defaultdict(list); tun = collections.defaultdict(list)
for r in rows:
    c = (r["arch"], r["dataset"], r["scenario"])
    agg[c + (r["method"], r["value"])].append(r)
    if r["tuned"]:
        tun[c + (r["method"],)].append(r)
M = ["SDN-Q+G", "SDN+G", "SPINN+G", "BranchyNet+G"]
mean = lambda rs, k: float(np.mean([x[k] for x in rs]))


def frontier(c, meth):
    pts = [(mean(rs, "e_act"), mean(rs, "acc"), mean(rs, "viol"))
           for k, rs in agg.items() if k[:3] == c and k[3] == meth and len(rs) == 30]
    pts = sorted(p for p in pts if p[2] <= 0.01)
    out, best = [], -1
    for e, a, _ in pts:
        if a > best:
            out.append((e, a)); best = a
    return out


def acc_at(fr, e):
    if not fr or e < fr[0][0]:
        return None
    if e >= fr[-1][0]:
        return fr[-1][1]
    es, as_ = zip(*fr)
    return float(np.interp(e, es, as_))


def energy_for(fr, a):
    for (e0, a0), (e1, a1) in zip(fr, fr[1:]):
        if a0 <= a <= a1:
            return e0 + (e1 - e0) * (a - a0) / (a1 - a0) if a1 > a0 else e0
    if fr and a <= fr[0][1]:
        return fr[0][0]
    return None


res = []
cells = sorted({k[:3] for k in tun})
for c in cells:
    A = tun[c + ("AGER",)]
    if len(A) != 30:
        continue
    ea, aa = mean(A, "e_act"), mean(A, "acc")
    for b in M:
        fr = frontier(c, b)
        ab = acc_at(fr, ea)
        eb = energy_for(fr, aa)
        res.append({"arch": c[0], "dataset": c[1], "scenario": c[2], "baseline": b,
                    "ager_acc": 100 * aa, "ager_e": ea,
                    "dacc": None if ab is None else 100 * (aa - ab),
                    "dener": None if eb is None else 100 * (eb / ea - 1)})
if __name__ == "__main__":
    for r in res:
        f = lambda v: "  --  " if v is None else f"{v:+6.2f}"
        print(f"{r['dataset']:13s}{r['arch']:9s}{r['scenario']} {r['baseline']:13s}"
              f" AGER {r['ager_acc']:.2f}/{r['ager_e']:.1f}  dacc {f(r['dacc'])}"
              f"  dener% {f(r['dener'])}")
    json.dump(res, open(os.path.join(os.path.dirname(F), "isoenergy_summary.json"),
                        "w"), indent=1)
