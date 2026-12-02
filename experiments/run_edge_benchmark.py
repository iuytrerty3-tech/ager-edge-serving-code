"""Edge serving benchmark: tune thresholds on validation traces, train the
DQN baseline, then evaluate every method on every scenario with 10 trace
seeds x 3 backbone seeds.

All service latencies/energies are the measured medians from
real_runs/edge/profile/*.json (this machine, batch=1).

Stages (run in order; each is idempotent and appends to its own output):
  python experiments/run_edge_benchmark.py --stage tune
  python experiments/run_edge_benchmark.py --stage dqn
  python experiments/run_edge_benchmark.py --stage eval
  python experiments/run_edge_benchmark.py --stage extra   (sweeps, cpu, res18)
"""

import argparse, json, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from policies import (AGER, ConfThreshold, DQNPolicy, EntropyThreshold,
                      ExitData, Oracle, RandomExit, StaticExit,
                      build_gain_table, fit_temperature)
from serve_sim import make_trace, simulate, train_dqn

BENCH = os.path.join(ROOT, "real_runs", "edge", "bench")
os.makedirs(BENCH, exist_ok=True)

DATASETS = ["cifar10", "cifar100"]
BSEEDS = [0, 1, 2]
SCENARIOS = ["S1", "S2", "S3", "S4"]
TRACE_SEEDS = list(range(10))
N_EVAL = 20000
N_TUNE = 8000
TUNE_SEEDS = [1000, 1001, 1002]
DEADLINE_MULT = 4.0
VIOL_BUDGET = 0.01
KAPPA_GRID = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4,
              0.5, 0.7, 1.0, 1.5, 2.0]
# Backlog-aware guard reserve. Tuned as the smallest value that meets the
# violation budget on validation bursty (S3) traces, seeds disjoint from
# the test set.
ETA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]


def _eta(pol, eta):
    """Attach the shared backlog-aware guard reserve to a policy."""
    pol.guard_eta = eta
    return pol


def load_profile(arch):
    with open(os.path.join(ROOT, "real_runs", "edge", "profile",
                           f"{arch}_profile.json")) as f:
        p = json.load(f)
    return p


def hw_vectors(arch, platform="gpu"):
    p = load_profile(arch)
    lat = p[f"{platform}_latency"]
    lat_seq = np.array([e["median_ms"] for e in lat["seq"]]) / 1e3
    lat_prefix = np.array([e["median_ms"] for e in lat["prefix"]]) / 1e3
    jitter = np.array([e["std_ms"] for e in lat["seq"]]) / 1e3
    # enforce monotone latencies for the guard's searchsorted
    lat_seq = np.maximum.accumulate(lat_seq)
    lat_prefix = np.maximum.accumulate(lat_prefix)
    if platform == "gpu":
        power = np.array([e["loop_power_w"] for e in p["gpu_energy"]])
        en_seq = power * lat_seq
        en_prefix = power * lat_prefix
    else:  # no CPU power instrumentation on this laptop; energy not reported
        en_seq = np.zeros(4)
        en_prefix = np.zeros(4)
    return lat_seq, lat_prefix, jitter, en_seq, en_prefix


def backbone_dir(arch, dataset, seed):
    return os.path.join(ROOT, "real_runs", "edge", "backbones",
                        f"{arch}_{dataset}_s{seed}")


def load_exit_data(arch, dataset, seed, calibrated=True):
    d = backbone_dir(arch, dataset, seed)
    val = np.load(os.path.join(d, "logits_val.npz"))
    test = np.load(os.path.join(d, "logits_test.npz"))
    if calibrated:
        temps = [fit_temperature(val[f"exit{k}"], val["labels"])
                 for k in range(4)]
    else:
        temps = [1.0] * 4
    dv = ExitData(val, temps)
    dt = ExitData(test, temps)
    gain = build_gain_table(dv.conf, dv.correct)
    return dv, dt, gain, temps


def mean_metric(policy, data, traces, hw, deadline, guard, rng_seed=0,
                rate_win=0.25):
    lat_seq, lat_prefix, jitter, en_s, en_p = hw
    accs, viols = [], []
    for arrivals, idx in traces:
        r = simulate(policy, data, arrivals, idx, lat_seq, lat_prefix,
                     en_s, en_p, deadline, guard=guard,
                     jitter_std=jitter, rng=np.random.RandomState(rng_seed),
                     rate_win=rate_win)
        accs.append(r["acc"]); viols.append(r["viol"])
    return float(np.mean(accs)), float(np.mean(viols))


def tune_threshold(make_policy, grid, data_val, traces, hw, deadline, guard):
    """Max accuracy subject to mean violation <= budget; else min violation."""
    best, best_acc, best_viol = None, -1.0, None
    fallback, fb_viol = None, np.inf
    for g in grid:
        acc, viol = mean_metric(make_policy(g), data_val, traces, hw,
                                deadline, guard)
        if viol <= VIOL_BUDGET and acc > best_acc:
            best, best_acc, best_viol = g, acc, viol
        if viol < fb_viol:
            fallback, fb_viol = g, viol
    if best is None:
        return fallback, {"note": "no grid point met budget",
                          "viol": fb_viol}
    return best, {"acc": best_acc, "viol": best_viol}


def stage_tune(arch="mbv2ee"):
    hw = hw_vectors(arch)
    lat_seq = hw[0]
    deadline = DEADLINE_MULT * lat_seq[-1]
    ent_grid_c10 = np.linspace(0.02, 1.2, 20)
    ent_grid_c100 = np.linspace(0.05, 2.5, 20)
    conf_grid = np.linspace(0.5, 0.995, 20)
    out = {}
    for ds in DATASETS:
        for bs in BSEEDS:
            dv, _, gain, temps = load_exit_data(arch, ds, bs)
            dv_unc = load_exit_data(arch, ds, bs, calibrated=False)
            n_pool = dv.correct.shape[1]
            traces = [make_trace("S1", N_TUNE, n_pool, lat_seq[-1], s)
                      for s in TUNE_SEEDS]
            key = f"{arch}_{ds}_s{bs}"
            ent_grid = ent_grid_c10 if ds == "cifar10" else ent_grid_c100
            res = {"temps": temps}

            tau, info = tune_threshold(
                lambda t: EntropyThreshold([t] * 3), ent_grid, dv, traces,
                hw, deadline, guard=False)
            res["branchynet"] = {"tau": float(tau), **info}
            tau, info = tune_threshold(
                lambda t: EntropyThreshold([t] * 3), ent_grid, dv, traces,
                hw, deadline, guard=True)
            res["branchynet_g"] = {"tau": float(tau), **info}
            th, info = tune_threshold(
                lambda t: ConfThreshold(t), conf_grid, dv, traces,
                hw, deadline, guard=False)
            res["sdn"] = {"theta": float(th), **info}
            th, info = tune_threshold(
                lambda t: ConfThreshold(t), conf_grid, dv, traces,
                hw, deadline, guard=True)
            res["sdn_g"] = {"theta": float(th), **info}
            kap, info = tune_threshold(
                lambda k: AGER(gain, lat_seq, kappa=k), KAPPA_GRID, dv,
                traces, hw, deadline, guard=True)
            res["ager"] = {"kappa": float(kap), **info}
            kap, info = tune_threshold(
                lambda k: AGER(gain, lat_seq, kappa=k, g1=0, g2=0, g3=0),
                KAPPA_GRID, dv, traces, hw, deadline, guard=True)
            res["ager_fixed"] = {"kappa": float(kap), **info}
            gain_u = build_gain_table(dv_unc[0].conf, dv_unc[0].correct)
            kap, info = tune_threshold(
                lambda k: AGER(gain_u, lat_seq, kappa=k), KAPPA_GRID,
                dv_unc[0], traces, hw, deadline, guard=True)
            res["ager_nocal"] = {"kappa": float(kap), **info}

            # Backlog-aware guard reserve eta: a single reserve shared by
            # every guarded method, tuned to the smallest value that brings
            # ALL of them within the budget on validation S3 (bursty)
            # traces (seeds disjoint from the test set). Tuning against the
            # whole guarded set, not just AGER, keeps the comparison fair:
            # every method is budget-compliant, so accuracy is compared
            # like for like.
            s3_traces = [make_trace("S3", N_TUNE, n_pool, lat_seq[-1],
                                    s + 500) for s in TUNE_SEEDS]

            def guarded_set(eta):
                return [
                    AGER(gain, lat_seq, kappa=res["ager"]["kappa"],
                         guard_eta=eta),
                    _eta(EntropyThreshold([res["branchynet_g"]["tau"]] * 3),
                         eta),
                    _eta(ConfThreshold(res["sdn_g"]["theta"]), eta),
                ]
            eta_sel, eta_viol = ETA_GRID[-1], 1.0
            for eta in ETA_GRID:
                worst = max(mean_metric(p, dv, s3_traces, hw, deadline,
                                        guard=True)[1]
                            for p in guarded_set(eta))
                eta_sel, eta_viol = eta, worst
                if worst <= VIOL_BUDGET:
                    break
            res["eta"] = {"eta": float(eta_sel),
                          "val_s3_worst_viol": float(eta_viol)}
            out[key] = res
            print("tuned", key, json.dumps(res), flush=True)
    with open(os.path.join(BENCH, f"tuned_{arch}.json"), "w") as f:
        json.dump(out, f, indent=2)


def stage_dqn(arch="mbv2ee"):
    hw = hw_vectors(arch)
    lat_seq, lat_prefix = hw[0], hw[1]
    deadline = DEADLINE_MULT * lat_seq[-1]
    for ds in DATASETS:
        for bs in BSEEDS:
            dv, _, _, _ = load_exit_data(arch, ds, bs)
            t0 = time.time()
            q = train_dqn(dv, lat_seq, lat_prefix, deadline, seed=bs)
            path = os.path.join(BENCH, f"dqn_{arch}_{ds}_s{bs}.pkl")
            with open(path, "wb") as f:
                pickle.dump(q.params(), f)
            print(f"dqn {ds} s{bs} trained in {time.time()-t0:.0f}s",
                  flush=True)


def _eta_of(t):
    return t.get("eta", {}).get("eta", 0.0)


def build_methods(arch, ds, bs, tuned, gain, gain_u, lat_seq, dv_unc):
    from policies import TinyQNet, build_gain_table_2d
    t = tuned[f"{arch}_{ds}_s{bs}"]
    eta = _eta_of(t)
    q = TinyQNet(9)
    with open(os.path.join(BENCH, f"dqn_{arch}_{ds}_s{bs}.pkl"), "rb") as f:
        q.load(pickle.load(f))

    def hg(pol):
        # equip a guarded policy with the shared backlog-aware guard
        pol.guard_eta = eta
        return pol

    ager = AGER(gain, lat_seq, kappa=t["ager"]["kappa"], guard_eta=eta)
    dqn = DQNPolicy(q); dqn.guard_eta = eta
    bn_g = EntropyThreshold([t["branchynet_g"]["tau"]] * 3)
    bn_g.guard_eta = eta
    sdn_g = ConfThreshold(t["sdn_g"]["theta"]); sdn_g.guard_eta = eta

    # value model with margin (2D gain table); reported as a null-result
    # ablation, not part of the shipped method
    dv = _DATA_CACHE[(arch, ds, bs, "cal")][0]
    gain2d = build_gain_table_2d(dv.conf, dv.margin, dv.correct)

    methods = [
        # --- canonical comparison line-up (all guarded = horizon guard) ---
        ("AGER", ager, True, None),
        ("BranchyNet+G", bn_g, True, None),
        ("SDN+G", sdn_g, True, None),
        ("DQN+G", dqn, True, None),
        ("Static-Full", StaticExit(3, "Static-Full"), False, None),
        ("Oracle", Oracle(), True, None),
        # --- completeness baselines (appendix) ---
        ("Static-First", StaticExit(0, "Static-First"), False, None),
        ("Random", RandomExit(), False, None),
        ("BranchyNet", EntropyThreshold([t["branchynet"]["tau"]] * 3),
         False, None),
        ("SDN", ConfThreshold(t["sdn"]["theta"]), False, None),
        ("BranchyNet+Gpr", EntropyThreshold([t["branchynet_g"]["tau"]] * 3),
         True, None),   # per-request guard only (eta=0)
        ("SDN+Gpr", ConfThreshold(t["sdn_g"]["theta"]), True, None),
        # --- ablations of AGER's own components ---
        ("AGER-noGuard", AGER(gain, lat_seq, kappa=t["ager"]["kappa"],
                              name="AGER-noGuard"), False, None),
        ("AGER-noHorizon", AGER(gain, lat_seq, kappa=t["ager"]["kappa"],
                                name="AGER-noHorizon"), True, None),
        ("AGER-noAnticip", hg(AGER(gain, lat_seq, kappa=t["ager"]["kappa"],
                                   g1=0, name="AGER-noAnticip")), True, None),
        ("AGER-fixedPrice", hg(AGER(gain, lat_seq,
                                    kappa=t["ager_fixed"]["kappa"],
                                    g1=0, g2=0, g3=0,
                                    name="AGER-fixedPrice")), True, None),
        ("AGER-noCalib", hg(AGER(gain_u, lat_seq,
                                 kappa=t["ager_nocal"]["kappa"],
                                 name="AGER-noCalib")), True, "uncal"),
        ("AGER-margin", hg(AGER(gain, lat_seq, kappa=t["ager"]["kappa"],
                                gain2d=gain2d, name="AGER-margin")),
         True, None),
    ]
    return methods


def eval_one(job):
    (arch, ds, bs, scen, tseed, name, policy, guard, data_kind,
     platform, deadline_mult, load_scale, n_eval) = job
    hw = hw_vectors(arch, platform)
    lat_seq, lat_prefix, jitter, en_s, en_p = hw
    deadline = deadline_mult * lat_seq[-1]
    dv, dt, gain, _ = _DATA_CACHE[(arch, ds, bs, "cal")]
    data = dt if data_kind != "uncal" else _DATA_CACHE[(arch, ds, bs,
                                                        "uncal")][1]
    arrivals, idx = make_trace(scen, n_eval, data.correct.shape[1],
                               lat_seq[-1], tseed, load_scale)
    r = simulate(policy, data, arrivals, idx, lat_seq, lat_prefix, en_s,
                 en_p, deadline, guard=guard, jitter_std=jitter,
                 rng=np.random.RandomState(tseed + 7),
                 )
    row = {"arch": arch, "dataset": ds, "bseed": bs, "scenario": scen,
           "tseed": tseed, "method": name, "platform": platform,
           "deadline_mult": deadline_mult, "load_scale": load_scale,
           **{k: v for k, v in r.items() if k != "trace"}}
    return row


_DATA_CACHE = {}


def prime_cache(arch, datasets, bseeds):
    for ds in datasets:
        for bs in bseeds:
            _DATA_CACHE[(arch, ds, bs, "cal")] = load_exit_data(arch, ds, bs)
            _DATA_CACHE[(arch, ds, bs, "uncal")] = \
                load_exit_data(arch, ds, bs, calibrated=False)


def run_jobs(jobs, out_name):
    t0 = time.time()
    rows = [eval_one(j) for j in jobs]
    path = os.path.join(BENCH, out_name)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} runs -> {out_name} in {time.time()-t0:.0f}s",
          flush=True)


def stage_eval(arch="mbv2ee"):
    with open(os.path.join(BENCH, f"tuned_{arch}.json")) as f:
        tuned = json.load(f)
    prime_cache(arch, DATASETS, BSEEDS)
    lat_seq = hw_vectors(arch)[0]
    jobs = []
    for ds in DATASETS:
        for bs in BSEEDS:
            dv, dt, gain, _ = _DATA_CACHE[(arch, ds, bs, "cal")]
            du = _DATA_CACHE[(arch, ds, bs, "uncal")][0]
            gain_u = build_gain_table(du.conf, du.correct)
            methods = build_methods(arch, ds, bs, tuned, gain, gain_u,
                                    lat_seq, None)
            for scen in SCENARIOS:
                for ts in TRACE_SEEDS:
                    for name, pol, guard, kind in methods:
                        jobs.append((arch, ds, bs, scen, ts, name, pol,
                                     guard, kind, "gpu", DEADLINE_MULT,
                                     1.0, N_EVAL))
    run_jobs(jobs, "results_main.jsonl")


def stage_extra(arch="mbv2ee"):
    with open(os.path.join(BENCH, f"tuned_{arch}.json")) as f:
        tuned = json.load(f)
    prime_cache(arch, DATASETS, BSEEDS)
    lat_seq = hw_vectors(arch)[0]
    core = ["AGER", "BranchyNet+G", "SDN+G", "DQN+G", "Static-Full",
            "Oracle"]

    def methods_for(ds, bs):
        dv, dt, gain, _ = _DATA_CACHE[(arch, ds, bs, "cal")]
        du = _DATA_CACHE[(arch, ds, bs, "uncal")][0]
        gain_u = build_gain_table(du.conf, du.correct)
        ms = build_methods(arch, ds, bs, tuned, gain, gain_u, lat_seq, None)
        return [m for m in ms if m[0] in core]

    jobs = []
    # load sweep on S3, cifar10+cifar100, 10 tseeds, n=10000
    for ds in DATASETS:
        for bs in BSEEDS:
            for name, pol, guard, kind in methods_for(ds, bs):
                for ls in [0.6, 0.8, 1.0, 1.2, 1.4]:
                    for ts in TRACE_SEEDS:
                        jobs.append((arch, ds, bs, "S3", ts, name, pol,
                                     guard, kind, "gpu", DEADLINE_MULT,
                                     ls, 10000))
    run_jobs(jobs, "results_load.jsonl")

    jobs = []
    # deadline sweep on S3 (tuned params fixed, no retuning)
    for ds in DATASETS:
        for bs in BSEEDS:
            for name, pol, guard, kind in methods_for(ds, bs):
                for dm in [2.0, 3.0, 4.0, 6.0, 8.0]:
                    for ts in TRACE_SEEDS:
                        jobs.append((arch, ds, bs, "S3", ts, name, pol,
                                     guard, kind, "gpu", dm, 1.0, 10000))
    run_jobs(jobs, "results_deadline.jsonl")

    jobs = []
    # CPU platform, S1+S3, cifar10
    for bs in BSEEDS:
        for name, pol, guard, kind in methods_for("cifar10", bs):
            for scen in ["S1", "S3"]:
                for ts in TRACE_SEEDS:
                    jobs.append((arch, "cifar10", bs, scen, ts, name, pol,
                                 guard, kind, "cpu", DEADLINE_MULT, 1.0,
                                 10000))
    run_jobs(jobs, "results_cpu.jsonl")


def stage_sens(arch="mbv2ee"):
    """kappa / g1 / rate-window sensitivity on cifar100 S3."""
    with open(os.path.join(BENCH, f"tuned_{arch}.json")) as f:
        tuned = json.load(f)
    prime_cache(arch, ["cifar100"], BSEEDS)
    hw = hw_vectors(arch)
    lat_seq = hw[0]
    deadline = DEADLINE_MULT * lat_seq[-1]
    rows = []
    for bs in BSEEDS:
        dv, dt, gain, _ = _DATA_CACHE[(arch, "cifar100", bs, "cal")]
        kap0 = tuned[f"{arch}_cifar100_s{bs}"]["ager"]["kappa"]
        eta0 = _eta_of(tuned[f"{arch}_cifar100_s{bs}"])
        for ts in TRACE_SEEDS[:5]:
            arrivals, idx = make_trace("S3", 10000, dt.correct.shape[1],
                                       lat_seq[-1], ts)
            # horizon-reserve eta (the safety knob), guard on
            for eta in [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
                r = simulate(AGER(gain, lat_seq, kappa=kap0, guard_eta=eta),
                             dt, arrivals, idx, *hw[0:2], *hw[3:5], deadline,
                             guard=True, jitter_std=hw[2],
                             rng=np.random.RandomState(ts + 7))
                rows.append({"param": "eta", "value": eta, "bseed": bs,
                             "tseed": ts, **{k: v for k, v in r.items()
                                             if k != "exit_frac"}})
            # base price kappa with the per-request guard (eta=0) to expose
            # the accuracy--violation frontier kappa alone provides
            for kap in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
                r = simulate(AGER(gain, lat_seq, kappa=kap), dt, arrivals,
                             idx, *hw[0:2], *hw[3:5], deadline, guard=True,
                             jitter_std=hw[2],
                             rng=np.random.RandomState(ts + 7))
                rows.append({"param": "kappa", "value": kap, "bseed": bs,
                             "tseed": ts, **{k: v for k, v in r.items()
                                             if k != "exit_frac"}})
            # anticipation gain g1 with per-request guard, to see its effect
            for g1 in [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]:
                r = simulate(AGER(gain, lat_seq, kappa=kap0, g1=g1), dt,
                             arrivals, idx, *hw[0:2], *hw[3:5], deadline,
                             guard=True, jitter_std=hw[2],
                             rng=np.random.RandomState(ts + 7))
                rows.append({"param": "g1", "value": g1, "bseed": bs,
                             "tseed": ts, **{k: v for k, v in r.items()
                                             if k != "exit_frac"}})
    with open(os.path.join(BENCH, "results_sens.jsonl"), "a",
              encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} sensitivity rows written", flush=True)


def stage_res18():
    """Backbone generalisation: res18ee on cifar100, main scenarios."""
    arch = "res18ee"
    global DATASETS
    stage_tune(arch)
    with open(os.path.join(BENCH, f"tuned_{arch}.json")) as f:
        tuned = json.load(f)
    # train dqn for res18 cifar100
    hw = hw_vectors(arch)
    lat_seq, lat_prefix = hw[0], hw[1]
    deadline = DEADLINE_MULT * lat_seq[-1]
    for bs in BSEEDS:
        dv, _, _, _ = load_exit_data(arch, "cifar100", bs)
        q = train_dqn(dv, lat_seq, lat_prefix, deadline, seed=bs)
        with open(os.path.join(BENCH, f"dqn_{arch}_cifar100_s{bs}.pkl"),
                  "wb") as f:
            pickle.dump(q.params(), f)
    prime_cache(arch, ["cifar100"], BSEEDS)
    jobs = []
    for bs in BSEEDS:
        dv, dt, gain, _ = _DATA_CACHE[(arch, "cifar100", bs, "cal")]
        du = _DATA_CACHE[(arch, "cifar100", bs, "uncal")][0]
        gain_u = build_gain_table(du.conf, du.correct)
        methods = build_methods(arch, "cifar100", bs, tuned, gain, gain_u,
                                lat_seq, None)
        keep = ["AGER", "Oracle", "Static-Full", "BranchyNet+G", "SDN+G",
                "DQN+G"]
        for scen in ["S1", "S3"]:
            for ts in TRACE_SEEDS:
                for name, pol, guard, kind in methods:
                    if name in keep:
                        jobs.append((arch, "cifar100", bs, scen, ts, name,
                                     pol, guard, kind, "gpu",
                                     DEADLINE_MULT, 1.0, N_EVAL))
    run_jobs(jobs, "results_res18.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["tune", "dqn", "eval", "extra", "sens",
                             "res18"])
    args = ap.parse_args()
    if args.stage == "tune":
        stage_tune()
    elif args.stage == "dqn":
        stage_dqn()
    elif args.stage == "eval":
        stage_eval()
    elif args.stage == "extra":
        stage_extra()
    elif args.stage == "sens":
        stage_sens()
    elif args.stage == "res18":
        # res18 only trains/evals cifar100
        DATASETS = ["cifar100"]
        stage_res18()
