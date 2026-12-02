"""Revision-1 benchmark driver.

Changes from run_edge_benchmark.py (v1, kept for reproducibility of the
first submission):
  * primary metric is on-time accuracy (correct AND within deadline);
  * one tuning protocol for every causal policy: its own parameter(s) and
    its backlog-guard reserve eta are selected jointly on validation-logit
    traces of S1 (stationary) and S3 (bursty), maximising mean on-time
    accuracy subject to mean violation <= budget on BOTH scenarios; for
    each parameter value the smallest feasible eta is taken;
  * new load-adaptive baselines: backlog-scheduled threshold (SDN-Q+G),
    SPINN-style rate-scheduled threshold (SPINN+G), Edgent-style deadline
    exit (Edgent+G); DQN exploration schedule fixed and DQN given the same
    eta selection;
  * per-platform tuning (CPU profile tuned on the CPU profile);
  * non-causal reference AGER-oracleTable (gain tables from test logits).

Stages:
  python experiments/run_r1.py --stage dqn
  python experiments/run_r1.py --stage tune
  python experiments/run_r1.py --stage eval
  python experiments/run_r1.py --stage extra
  python experiments/run_r1.py --stage sens
"""

import argparse, json, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from policies import (AGER, BacklogThreshold, ConfThreshold, DQNPolicy,
                      DeadlineExit, EntropyThreshold, Oracle, RandomExit,
                      RateScheduledThreshold, StaticExit, TinyQNet,
                      build_gain_table, build_gain_table_2d,
                      threshold_profile, ExitData)
from serve_sim import make_trace, simulate, train_dqn
from run_edge_benchmark import load_exit_data, load_profile

OUT = os.path.join(ROOT, "real_runs", "edge", "bench_r1")
os.makedirs(OUT, exist_ok=True)

BSEEDS = [0, 1, 2]
SCENARIOS = ["S1", "S2", "S3", "S4"]
TRACE_SEEDS = list(range(10))
N_EVAL = 20000
N_TUNE = 8000
TUNE_S1 = [1000, 1001, 1002]
TUNE_S3 = [1500, 1501, 1502]
DEADLINE_MULT = 4.0
EPS = 0.01
NPROC = 13

ETA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
KAPPA_GRID = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4,
              0.5, 0.7, 1.0, 1.5, 2.0]
CONF_GRID = list(np.round(np.linspace(0.40, 0.995, 24), 4))
BETA_GRID = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4]
U_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 3.0]

# (arch, dataset, platforms)
CONFIGS = [("mbv2ee", "cifar10", ["gpu", "cpu"]),
           ("mbv2ee", "cifar100", ["gpu", "cpu"]),
           ("res18ee", "cifar100", ["gpu"]),
           ("mbv2ee64", "tinyimagenet", ["gpu", "cpu"])]

CAUSAL = ["AGER", "BranchyNet+G", "SDN+G", "SDN-Q+G", "SPINN+G",
          "Edgent+G", "DQN+G"]
REFS = ["Static-Full", "Oracle", "AGER-oracleTable"]
EXTRA = ["Static-First", "Random", "BranchyNet", "SDN", "BranchyNet+Gpr",
         "SDN+Gpr"]
ABLATIONS = ["AGER-noHorizon", "AGER-noGuard", "AGER-noAnticip",
             "AGER-fixedPrice", "AGER-noCalib", "AGER-margin"]
ALL_METHODS = CAUSAL + REFS + EXTRA + ABLATIONS


def ready(arch, ds):
    bdir = os.path.join(ROOT, "real_runs", "edge", "backbones")
    ok = all(os.path.exists(os.path.join(bdir, f"{arch}_{ds}_s{b}",
                                         "logits_test.npz"))
             for b in BSEEDS)
    return ok and os.path.exists(os.path.join(
        ROOT, "real_runs", "edge", "profile", f"{arch}_profile.json"))


def ent_grid(dataset):
    lnc = np.log({"cifar10": 10, "cifar100": 100,
                  "tinyimagenet": 200}[dataset])
    return list(np.round(np.linspace(0.01 * lnc, 0.54 * lnc, 20), 4))


# ------------------------------------------------------------- hardware

def hw(arch, platform):
    p = load_profile(arch)
    lat = p[f"{platform}_latency"]
    lat_seq = np.maximum.accumulate(
        np.array([e["median_ms"] for e in lat["seq"]]) / 1e3)
    lat_pre = np.maximum.accumulate(
        np.array([e["median_ms"] for e in lat["prefix"]]) / 1e3)
    jit = np.array([e["std_ms"] for e in lat["seq"]]) / 1e3
    if platform == "gpu":
        pw = np.array([e["loop_power_w"] for e in p["gpu_energy"]])
        en_s, en_p, p_idle = pw * lat_seq, pw * lat_pre, \
            float(p["gpu_idle_power_w"])
    else:
        en_s, en_p, p_idle = np.zeros(4), np.zeros(4), None
    return dict(lat_seq=lat_seq, lat_pre=lat_pre, jit=jit, en_s=en_s,
                en_p=en_p, p_idle=p_idle, deadline=DEADLINE_MULT
                * lat_seq[-1])


def run(pol, data, trace, H, guard, seed, **kw):
    arr, idx = trace
    return simulate(pol, data, arr, idx, H["lat_seq"], H["lat_pre"],
                    H["en_s"], H["en_p"], H["deadline"], guard=guard,
                    jitter_std=H["jit"], rng=np.random.RandomState(seed),
                    p_idle=H["p_idle"], **kw)


# ------------------------------------------------------------- context

_CACHE = {}


def ctx_for(arch, ds, bs, platform):
    key = (arch, ds, bs, platform)
    if key in _CACHE:
        return _CACHE[key]
    dv, dt, gain, temps = load_exit_data(arch, ds, bs)
    dvu, dtu, gain_u, _ = load_exit_data(arch, ds, bs, calibrated=False)
    H = hw(arch, platform)
    C = dict(arch=arch, ds=ds, bs=bs, platform=platform, dv=dv, dt=dt,
             dvu=dvu, dtu=dtu, gain=gain, gain_u=gain_u, temps=temps, H=H,
             gain2d=build_gain_table_2d(dv.conf, dv.margin, dv.correct),
             gain_test=build_gain_table(dt.conf, dt.correct),
             prof=threshold_profile(dv, H["lat_seq"], CONF_GRID))
    qp = os.path.join(OUT, f"dqn_{arch}_{ds}_s{bs}_{platform}.pkl")
    if os.path.exists(qp):
        q = TinyQNet(dv.n_exits + 5)
        with open(qp, "rb") as f:
            q.load(pickle.load(f))
        C["q"] = q
    _CACHE[key] = C
    return C


def make(name, p, C):
    """Instantiate method `name` with parameter dict p.
    Returns (policy, guard_on, data_kind)."""
    L = C["H"]["lat_seq"]
    eta = p.get("eta", 0.0)

    def G(pol):
        pol.guard_eta = eta
        return pol
    if name == "AGER":
        return G(AGER(C["gain"], L, kappa=p["kappa"],
                      rho0=p.get("rho0", 0.7), g1=p.get("g1", 4.0),
                      g2=p.get("g2", 1.0), g3=p.get("g3", 1.0))), True, "cal"
    if name == "AGER-noAnticip":
        return G(AGER(C["gain"], L, kappa=p["kappa"], g1=0)), True, "cal"
    if name == "AGER-fixedPrice":
        return G(AGER(C["gain"], L, kappa=p["kappa"], g1=0, g2=0,
                      g3=0)), True, "cal"
    if name == "AGER-noHorizon":
        return AGER(C["gain"], L, kappa=p["kappa"]), True, "cal"
    if name == "AGER-noGuard":
        return AGER(C["gain"], L, kappa=p["kappa"]), False, "cal"
    if name == "AGER-noCalib":
        return G(AGER(C["gain_u"], L, kappa=p["kappa"])), True, "uncal"
    if name == "AGER-margin":
        return G(AGER(C["gain"], L, kappa=p["kappa"],
                      gain2d=C["gain2d"])), True, "cal"
    if name == "AGER-oracleTable":
        return G(AGER(C["gain_test"], L, kappa=p["kappa"])), True, "cal"
    if name in ("BranchyNet+G", "BranchyNet+Gpr", "BranchyNet"):
        pol = EntropyThreshold([p["tau"]] * 3)
        return (G(pol) if name == "BranchyNet+G" else pol), \
            name != "BranchyNet", "cal"
    if name in ("SDN+G", "SDN+Gpr", "SDN"):
        pol = ConfThreshold(p["theta"])
        return (G(pol) if name == "SDN+G" else pol), name != "SDN", "cal"
    if name == "SDN-Q+G":
        return G(BacklogThreshold(p["theta0"], p["beta"])), True, "cal"
    if name == "SPINN+G":
        return G(RateScheduledThreshold(C["prof"], L[-1], p["u"])), \
            True, "cal"
    if name == "Edgent+G":
        return G(DeadlineExit()), True, "cal"
    if name == "DQN+G":
        return G(DQNPolicy(C["q"])), True, "cal"
    if name == "Static-Full":
        return StaticExit(3, "Static-Full"), False, "cal"
    if name == "Static-First":
        return StaticExit(0, "Static-First"), False, "cal"
    if name == "Random":
        return RandomExit(), False, "cal"
    if name == "Oracle":
        return Oracle(), True, "cal"
    raise ValueError(name)


# --------------------------------------------------------------- tuning

def param_grid(name, ds):
    if name in ("AGER", "AGER-noAnticip", "AGER-fixedPrice",
                "AGER-noHorizon", "AGER-noGuard", "AGER-noCalib",
                "AGER-margin", "AGER-oracleTable"):
        return [{"kappa": k} for k in KAPPA_GRID]
    if name.startswith("BranchyNet"):
        return [{"tau": t} for t in ent_grid(ds)]
    if name.startswith("SDN") and name != "SDN-Q+G":
        return [{"theta": t} for t in CONF_GRID]
    if name == "SDN-Q+G":
        return [{"theta0": t, "beta": b} for t in CONF_GRID
                for b in BETA_GRID]
    if name == "SPINN+G":
        return [{"u": u} for u in U_GRID]
    if name in ("Edgent+G", "DQN+G"):
        return [{}]
    return None  # untuned


# eta handling: "scan" = eta tuned jointly with the parameter value;
# "zero" = per-request guard only; "none" = no guard at all.
ETA_MODE = {m: "scan" for m in ALL_METHODS}
ETA_MODE.update({"AGER-noHorizon": "zero", "BranchyNet+Gpr": "zero",
                 "SDN+Gpr": "zero", "AGER-noGuard": "none",
                 "BranchyNet": "none", "SDN": "none"})
# Published guard-free thresholds are tuned for the nominal load (S1) only,
# as in their original papers.
S1_ONLY = {"BranchyNet", "SDN"}


def tune_job(job):
    arch, ds, bs, platform, name = job
    C = ctx_for(arch, ds, bs, platform)
    H = C["H"]
    grid = param_grid(name, ds)
    if grid is None:
        return job, {}
    oracle_tab = name == "AGER-oracleTable"
    if oracle_tab:
        dsrc, dsrc_u = C["dt"], C["dtu"]
    else:
        dsrc, dsrc_u = C["dv"], C["dvu"]
    n_pool = dsrc.correct.shape[1]
    tr1 = [make_trace("S1", N_TUNE, n_pool, H["lat_seq"][-1], s)
           for s in TUNE_S1]
    tr3 = [] if name in S1_ONLY else \
        [make_trace("S3", N_TUNE, n_pool, H["lat_seq"][-1], s)
         for s in TUNE_S3]
    mode = ETA_MODE[name]
    etas = ETA_GRID if mode == "scan" else [0.0]
    best, fallback = None, None
    log = []
    for p in grid:
        best_p, stale = None, 0
        for eta in etas:
            pp = dict(p, eta=eta)
            pol, guard, kind = make(name, pp, C)
            data = dsrc_u if kind == "uncal" else dsrc
            r1 = [run(pol, data, t, H, guard, 7 + j)
                  for j, t in enumerate(tr1)]
            r3 = [run(pol, data, t, H, guard, 17 + j)
                  for j, t in enumerate(tr3)]
            v1 = float(np.mean([r["viol"] for r in r1]))
            v3 = float(np.mean([r["viol"] for r in r3])) if r3 else 0.0
            acc = float(np.mean([r["acc"] for r in r1 + r3]))
            worst = max(v1, v3)
            log.append({**pp, "acc": acc, "viol_s1": v1, "viol_s3": v3})
            if fallback is None or worst < fallback[1]:
                fallback = (pp, worst, acc)
            if worst <= EPS:
                if best is None or acc > best[1] + 1e-12:
                    best = (pp, acc, v1, v3)
                # eta is searched jointly with p for maximum on-time
                # accuracy; the upward scan stops after two consecutive
                # feasible values that do not improve on this p's best.
                if best_p is None or acc > best_p + 1e-12:
                    best_p, stale = acc, 0
                else:
                    stale += 1
                    if stale >= 2:
                        break
    if best is None:
        res = {"params": fallback[0], "feasible": False,
               "val_worst_viol": fallback[1], "val_acc": fallback[2]}
    else:
        res = {"params": best[0], "feasible": True, "val_acc": best[1],
               "val_viol_s1": best[2], "val_viol_s3": best[3]}
    res["n_configs"] = len(log)
    return job, res


def stage_tune(only=None, methods=None):
    methods = methods or [m for m in ALL_METHODS
                          if param_grid(m, "cifar10") is not None]
    jobs = []
    for arch, ds, plats in CONFIGS:
        if only and (arch, ds) not in only:
            continue
        if not ready(arch, ds):
            print("skip (not ready)", arch, ds, flush=True)
            continue
        for plat in plats:
            for bs in BSEEDS:
                for m in methods:
                    jobs.append((arch, ds, bs, plat, m))
    # heavy jobs first
    jobs.sort(key=lambda j: -len(param_grid(j[4], j[1]) or [0]))
    path = os.path.join(OUT, "tuned_r1.json")
    tuned = json.load(open(path)) if os.path.exists(path) else {}
    t0 = time.time()
    with Pool(NPROC) as pool:
        for job, res in pool.imap_unordered(tune_job, jobs):
            arch, ds, bs, plat, m = job
            tuned.setdefault(f"{arch}_{ds}_s{bs}_{plat}", {})[m] = res
            print(f"[{time.time()-t0:6.0f}s] tuned {job} -> "
                  f"{json.dumps(res)}", flush=True)
            with open(path, "w") as f:
                json.dump(tuned, f, indent=1)


# ------------------------------------------------------------------ DQN

def dqn_job(job):
    arch, ds, bs, plat = job
    C = ctx_for(arch, ds, bs, plat)
    H = C["H"]
    t0 = time.time()
    q = train_dqn(C["dv"], H["lat_seq"], H["lat_pre"], H["deadline"],
                  seed=bs)
    with open(os.path.join(OUT, f"dqn_{arch}_{ds}_s{bs}_{plat}.pkl"),
              "wb") as f:
        pickle.dump(q.params(), f)
    return job, time.time() - t0


def stage_dqn(only=None):
    jobs = [(a, d, b, p) for a, d, plats in CONFIGS for p in plats
            for b in BSEEDS if not only or (a, d) in only]
    jobs = [j for j in jobs if ready(j[0], j[1])]
    with Pool(NPROC) as pool:
        for job, dt in pool.imap_unordered(dqn_job, jobs):
            print("dqn", job, f"{dt:.0f}s", flush=True)


# ----------------------------------------------------------------- eval

_TUNED = None


def tuned_params(arch, ds, bs, plat, name):
    global _TUNED
    if _TUNED is None:
        with open(os.path.join(OUT, "tuned_r1.json")) as f:
            _TUNED = json.load(f)
    e = _TUNED[f"{arch}_{ds}_s{bs}_{plat}"].get(name)
    return (e or {}).get("params", {}), (e or {}).get("feasible", True)


def eval_job(job):
    (arch, ds, bs, plat, scen, ts, methods, load_scale, dmult, n_eval,
     tag, overrides) = job
    C = ctx_for(arch, ds, bs, plat)
    H = dict(C["H"])
    H["deadline"] = dmult * H["lat_seq"][-1]
    arr, idx = make_trace(scen, n_eval, C["dt"].correct.shape[1],
                          H["lat_seq"][-1], ts, load_scale)
    rows = []
    for name in methods:
        p, feas = tuned_params(arch, ds, bs, plat, name)
        p = dict(p)
        kw = {}
        if overrides:
            p.update({k: v for k, v in overrides.items()
                      if k not in ("rate_win", "qnorm_div")})
            kw = {k: v for k, v in overrides.items()
                  if k in ("rate_win", "qnorm_div")}
        pol, guard, kind = make(name, p, C)
        data = C["dtu"] if kind == "uncal" else C["dt"]
        r = run(pol, data, (arr, idx), H, guard, ts + 7, **kw)
        r.pop("trace", None)
        rows.append({"arch": arch, "dataset": ds, "bseed": bs,
                     "platform": plat, "scenario": scen, "tseed": ts,
                     "method": name, "load_scale": load_scale,
                     "deadline_mult": dmult, "tag": tag,
                     "val_feasible": feas,
                     "params": {k: (float(v) if not isinstance(v, str)
                                    else v) for k, v in p.items()},
                     **r})
    return rows


def run_eval(jobs, out_name):
    t0 = time.time()
    path = os.path.join(OUT, out_name)
    n = 0
    with open(path, "w", encoding="utf-8") as f, Pool(NPROC) as pool:
        for rows in pool.imap_unordered(eval_job, jobs, chunksize=1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            n += len(rows)
    print(f"{n} rows -> {out_name} in {time.time()-t0:.0f}s", flush=True)


def stage_eval(only=None, out_name="results_main.jsonl"):
    jobs = []
    for arch, ds, plats in CONFIGS:
        if not ready(arch, ds):
            continue
        if only and (arch, ds) not in only:
            continue
        for plat in plats:
            full = (arch == "mbv2ee" and plat == "gpu")
            methods = ALL_METHODS if full else CAUSAL + REFS + \
                ["AGER-noAnticip", "AGER-fixedPrice"]
            for bs in BSEEDS:
                for scen in SCENARIOS:
                    for ts in TRACE_SEEDS:
                        jobs.append((arch, ds, bs, plat, scen, ts, methods,
                                     1.0, DEADLINE_MULT, N_EVAL, "main",
                                     None))
    run_eval(jobs, out_name)


SWEEP_METHODS = ["AGER", "BranchyNet+G", "SDN+G", "SDN-Q+G", "SPINN+G",
                 "Edgent+G", "DQN+G", "Static-Full", "Oracle"]


def stage_extra():
    jobs = []
    for ds in ("cifar10", "cifar100"):
        for bs in BSEEDS:
            for ls in [0.6, 0.8, 1.0, 1.2, 1.4]:
                for ts in TRACE_SEEDS:
                    jobs.append(("mbv2ee", ds, bs, "gpu", "S3", ts,
                                 SWEEP_METHODS, ls, DEADLINE_MULT, 10000,
                                 "load", None))
    run_eval(jobs, "results_load.jsonl")
    jobs = []
    for ds in ("cifar10", "cifar100"):
        for bs in BSEEDS:
            for dm in [2.0, 3.0, 4.0, 6.0, 8.0]:
                for ts in TRACE_SEEDS:
                    jobs.append(("mbv2ee", ds, bs, "gpu", "S3", ts,
                                 SWEEP_METHODS, 1.0, dm, 10000, "deadline",
                                 None))
    run_eval(jobs, "results_deadline.jsonl")


SENS = {
    "eta": [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5],
    "kappa": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
    "g1": [0.0, 1.0, 2.0, 4.0, 8.0, 16.0],
    "g2": [0.0, 0.5, 1.0, 2.0, 4.0],
    "g3": [0.0, 0.5, 1.0, 2.0, 4.0],
    "rho0": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2],
    "rate_win": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
    "qnorm_div": [5.0, 10.0, 20.0, 40.0, 80.0],
}


def stage_sens():
    """One-at-a-time sensitivity of AGER on CIFAR-100 (GPU), S3 and S4,
    same protocol as the main benchmark (3 backbones x 10 traces x 20k
    requests); every other parameter, including the tuned eta, is held at
    its tuned value."""
    jobs = []
    for scen in ("S3", "S4"):
        for param, vals in SENS.items():
            for v in vals:
                for bs in BSEEDS:
                    for ts in TRACE_SEEDS:
                        jobs.append(("mbv2ee", "cifar100", bs, "gpu", scen,
                                     ts, ["AGER"], 1.0, DEADLINE_MULT,
                                     N_EVAL, f"sens:{param}={v}",
                                     {param: v}))
    run_eval(jobs, "results_sens.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["dqn", "tune", "eval", "extra", "sens"])
    ap.add_argument("--only", default=None,
                    help="comma list arch:dataset to restrict tune/dqn")
    ap.add_argument("--methods", default=None)
    a = ap.parse_args()
    only = None
    if a.only:
        only = [tuple(x.split(":")) for x in a.only.split(",")]
    if a.stage == "dqn":
        stage_dqn(only)
    elif a.stage == "tune":
        stage_tune(only, a.methods.split(",") if a.methods else None)
    elif a.stage == "eval":
        if only:
            stage_eval(only, "results_main_" + "_".join(
                d for _, d in only) + ".jsonl")
        else:
            stage_eval()
    elif a.stage == "extra":
        stage_extra()
    elif a.stage == "sens":
        stage_sens()
