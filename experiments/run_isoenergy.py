"""Accuracy--energy frontiers on the evaluation traces (exploratory).

Each threshold-type method keeps its tuned guard reserve (and, for
SDN-Q+G, its tuned backlog slope) and sweeps its main knob over the
tuning grid on the same 30 evaluation runs per scenario as the main
benchmark; AGER sweeps kappa the same way. The baselines' operating points
are therefore chosen with knowledge of the test traces, which favours
them over AGER's validation-tuned point."""
import json, os, sys, time
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
NPROC = 5

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_r1 as R

KNOB = {"AGER": ("kappa", R.KAPPA_GRID),
        "SDN-Q+G": ("theta0", R.CONF_GRID),
        "SDN+G": ("theta", R.CONF_GRID),
        "SPINN+G": ("u", R.U_GRID)}
CONFS = [("mbv2ee", "cifar10"), ("mbv2ee", "cifar100"),
         ("mbv2ee64", "tinyimagenet"), ("res18ee", "cifar100")]


def job(j):
    arch, ds, bs, scen, ts = j
    C = R.ctx_for(arch, ds, bs, "gpu")
    H = C["H"]
    arr, idx = R.make_trace(scen, R.N_EVAL, C["dt"].correct.shape[1],
                            H["lat_seq"][-1], ts, 1.0)
    rows = []
    methods = dict(KNOB)
    methods["BranchyNet+G"] = ("tau", R.ent_grid(ds))
    for name, (knob, grid) in methods.items():
        base, _ = R.tuned_params(arch, ds, bs, "gpu", name)
        for v in grid:
            p = dict(base, **{knob: float(v)})
            pol, guard, kind = R.make(name, p, C)
            r = R.run(pol, C["dt"], (arr, idx), H, guard, ts + 7)
            rows.append({"arch": arch, "dataset": ds, "bseed": bs,
                         "scenario": scen, "tseed": ts, "method": name,
                         "knob": knob, "value": float(v),
                         "tuned": abs(float(v) - float(base[knob])) < 1e-9,
                         "acc": r["acc"], "viol": r["viol"],
                         "e_act": r["e_active_mj"], "e_wall": r["e_wall_mj"]})
    return rows


if __name__ == "__main__":
    jobs = [(a, d, b, s, t) for a, d in CONFS for b in R.BSEEDS
            for s in R.SCENARIOS for t in R.TRACE_SEEDS]
    out = os.path.join(R.OUT, "results_isoenergy.jsonl")
    t0 = time.time()
    with open(out, "w", encoding="utf-8") as f, Pool(NPROC) as pool:
        for k, rows in enumerate(pool.imap_unordered(job, jobs, chunksize=8), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            if k % 40 == 0:
                print(f"{k}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    print("done", out, f"{time.time()-t0:.0f}s")
