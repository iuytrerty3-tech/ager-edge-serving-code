"""Live end-to-end serving on the device (revision experiment).

A single-worker FIFO inference server runs the multi-exit MobileNetV2 on
the GPU with the exit controller in the loop:
  * requests follow the open-loop arrival schedule of a benchmark trace
    (same generator and seeds as the simulator); the server busy-waits
    for the next scheduled arrival when idle and serves the queue in
    arrival order without preemption;
  * at service start the request's image (pre-normalised, pinned host
    memory) is copied to the GPU, the controller computes its context
    (sliding-window arrival rate, backlog, debt, slack) and the guard;
  * adaptive policies execute the network segment by segment; at every
    gate whose confidence they read, the calibrated confidence, entropy
    and margin are copied back to the host (one device-host
    synchronisation per gate) and the stopping rule runs in Python;
  * the request finishes when its predicted class is on the host; the
    sojourn time is measured with perf_counter from its scheduled
    arrival.
GPU board power, temperature and SM clock are streamed by one
`nvidia-smi -lms 100` process for the whole run, so idle and queueing
periods are inside the energy figure (energy per arriving request = mean
board power x wall-clock duration / N).

Stages:
  python experiments/live_serve.py --stage profile   # live-mode latency
  python experiments/live_serve.py --stage run       # live runs + sims
"""

import argparse, json, os, subprocess, sys, threading, time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from models import build_model
from serve_sim import (EPS_TARGET, QNORM, RATE_WIN, Z_STEP, make_trace,
                       simulate)
import run_r1 as R

OUT = os.path.join(ROOT, "real_runs", "edge", "live")
os.makedirs(OUT, exist_ok=True)
ARCH, DS, BSEED = "mbv2ee", "cifar100", 0
MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)


# ------------------------------------------------------------ model glue

class StepRunner:
    """Segment-by-segment execution of the multi-exit MobileNetV2."""

    def __init__(self, model):
        self.m = model
        ea = list(model.exit_after)
        self.bounds = [(0, ea[0]), (ea[0], ea[1]), (ea[1], ea[2]),
                       (ea[2], len(model.blocks))]

    def seg(self, x, j):
        m = self.m
        if j == 0:
            x = m.stem(x)
        a, b = self.bounds[j]
        for blk in m.blocks[a:b]:
            x = blk(x)
        if j < 3:
            return x, m.exits[j](x)
        h = m.head_conv(x)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return x, m.classifier(h)


class _Lazy:
    def __init__(self, req, field):
        self.req, self.field = req, field

    def __getitem__(self, key):
        k = key[0] if isinstance(key, tuple) else key
        return self.req.stat(k)[self.field]


class LiveRequest:
    """Stands in for ExitData inside policy.choose(): reading conf[k, i]
    runs the network up to gate k on the GPU and synchronises."""
    n_exits = 4

    def __init__(self, runner, x, temps):
        self.r, self.x, self.temps = runner, x, temps
        self.done = -1
        self.logits = {}
        self.stats = {}
        self.n_sync = 0
        self.conf = _Lazy(self, 0)
        self.ent = _Lazy(self, 1)
        self.margin = _Lazy(self, 2)

    def advance(self, k):
        while self.done < k:
            j = self.done + 1
            self.x, lg = self.r.seg(self.x, j)
            self.logits[j] = lg
            self.done = j

    def stat(self, k):
        if k not in self.stats:
            self.advance(k)
            p = torch.softmax(self.logits[k].float() / self.temps[k], 1)[0]
            top2 = torch.topk(p, 2).values
            ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
            v = torch.stack([top2[0], ent, top2[0] - top2[1]]).cpu()
            self.n_sync += 1
            self.stats[k] = v.tolist()
        return self.stats[k]

    def predict(self, k):
        self.advance(k)
        self.n_sync += 1
        return int(self.logits[k].argmax(1).item())


def load_model_and_images():
    path = os.path.join(ROOT, "real_runs", "edge", "backbones",
                        f"{ARCH}_{DS}_s{BSEED}", "ckpt.pt")
    model = build_model(ARCH, 100)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model = model.cuda().eval()
    import torchvision
    te = torchvision.datasets.CIFAR100(os.path.join(ROOT, "data"),
                                       train=False, download=False)
    x = torch.from_numpy(te.data).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    x = ((x - mean) / std).contiguous().pin_memory()
    y = np.array(te.targets)
    return model, x, y


# --------------------------------------------------------------- power

class PowerStream:
    def __init__(self):
        self.samples = []
        self.p = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,"
             "clocks.sm", "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, text=True, bufsize=1)
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()

    def _read(self):
        for line in self.p.stdout:
            try:
                pw, tc, clk = [float(v) for v in line.strip().split(",")]
            except ValueError:
                continue
            self.samples.append((time.perf_counter(), pw, tc, clk))

    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return None
        a = np.array(s)
        return {"mean_power_w": float(a[:, 1].mean()),
                "max_temp_c": float(a[:, 2].max()),
                "mean_temp_c": float(a[:, 2].mean()),
                "min_sm_clock_mhz": float(a[:, 3].min()),
                "mean_sm_clock_mhz": float(a[:, 3].mean()),
                "n_samples": len(s)}

    def close(self):
        self.p.terminate()


# ------------------------------------------------------------- profile

@torch.no_grad()
def stage_profile(n_warm=200, n_iter=500):
    """Live-mode service-time samples per exit (incl. H2D copy, per-gate
    confidence read-back for gates below the stopping exit, and the final
    argmax read-back), direct-mode samples, idle and per-exit loop power."""
    model, x, y = load_model_and_images()
    C = R.ctx_for(ARCH, DS, BSEED, "gpu")
    temps = C["temps"]
    runner = StepRunner(model)
    rng = np.random.RandomState(0)

    def serve_seq(i, k):
        req = LiveRequest(runner, x[i:i + 1].cuda(), temps)
        for j in range(min(k + 1, 3)):
            req.stat(j)          # adaptive policy reads gates 0..k
        return req.predict(k)

    def serve_dir(i, k):
        out = model.forward_prefix(x[i:i + 1].cuda(), k)
        return int(out.argmax(1).item())

    prof = {"seq_samples_ms": [], "prefix_samples_ms": []}
    for fn, key in [(serve_seq, "seq_samples_ms"),
                    (serve_dir, "prefix_samples_ms")]:
        for k in range(4):
            for _ in range(n_warm):
                fn(int(rng.randint(10000)), k)
            ts = []
            for _ in range(n_iter):
                i = int(rng.randint(10000))
                t0 = time.perf_counter()
                fn(i, k)
                ts.append((time.perf_counter() - t0) * 1e3)
            prof[key].append(ts)
    ps = PowerStream()
    time.sleep(1.0)
    t0 = time.perf_counter(); time.sleep(8.0); t1 = time.perf_counter()
    prof["idle_power_w"] = ps.window(t0, t1)["mean_power_w"]
    loop_power = []
    for k in range(4):
        stop = [False]

        def loop():
            while not stop[0]:
                serve_seq(int(rng.randint(10000)), k)
        th = threading.Thread(target=loop, daemon=True)
        th.start(); time.sleep(1.0)
        t0 = time.perf_counter(); time.sleep(6.0); t1 = time.perf_counter()
        stop[0] = True; th.join(); time.sleep(1.0)
        loop_power.append(ps.window(t0, t1)["mean_power_w"])
    ps.close()
    prof["loop_power_w"] = loop_power
    for key in ("seq", "prefix"):
        a = prof[f"{key}_samples_ms"]
        prof[f"{key}_median_ms"] = [float(np.median(v)) for v in a]
        prof[f"{key}_std_ms"] = [float(np.std(v)) for v in a]
        prof[f"{key}_p99_ms"] = [float(np.percentile(v, 99)) for v in a]
    with open(os.path.join(OUT, "live_profile.json"), "w") as f:
        json.dump(prof, f)
    print(json.dumps({k: v for k, v in prof.items()
                      if not k.endswith("samples_ms")}, indent=1))


def live_hw(prof):
    lat_seq = np.maximum.accumulate(np.array(prof["seq_median_ms"]) / 1e3)
    lat_pre = np.maximum.accumulate(np.array(prof["prefix_median_ms"])
                                    / 1e3)
    pw = np.array(prof["loop_power_w"])
    return lat_seq, lat_pre, pw


# ----------------------------------------------------------------- run

LIVE_METHODS = ["AGER", "BranchyNet+G", "SDN+G", "SDN-Q+G", "SPINN+G",
                "Edgent+G", "DQN+G", "Static-Full"]


@torch.no_grad()
def live_run(model, x, y, runner, temps, pol, guard, arrivals, idx,
             lat_seq, lat_pre, deadline, rate_win=RATE_WIN):
    n = len(arrivals)
    lat = lat_seq if pol.sequential else lat_pre
    lat_full = lat_seq[-1]
    pol.reset()
    z = 0.0
    exits = np.zeros(n, np.int8)
    finish = np.zeros(n); starts = np.zeros(n); correct = np.zeros(n, bool)
    ctrl_us = np.zeros(n); nsync = np.zeros(n, np.int16)
    ptr = 0
    base = time.perf_counter() + 0.5
    arr_abs = arrivals + base
    for i in range(n):
        while time.perf_counter() < arr_abs[i]:
            pass
        s_abs = time.perf_counter()
        s = s_abs - base
        tc0 = time.perf_counter()
        while ptr < n and arrivals[ptr] <= s:
            ptr += 1
        backlog = ptr - i - 1
        lo = np.searchsorted(arrivals, s - rate_win, side="left")
        lam_hat = (ptr - lo) / rate_win
        slack = arrivals[i] + deadline - s
        ctx = {"rho_hat": lam_hat * lat_full, "qnorm": backlog / QNORM,
               "backlog": backlog, "z": z, "slack": slack,
               "slack_norm": slack / deadline}
        if guard:
            eta = getattr(pol, "guard_eta", 0.0)
            eff = slack - eta * backlog * lat[0] if eta > 0 else slack
            kmax = max(int(np.searchsorted(lat, eff, side="right")) - 1, 0)
        else:
            kmax = 3
        ctrl_us[i] = (time.perf_counter() - tc0) * 1e6
        xi = x[idx[i]:idx[i] + 1].cuda()
        if pol.sequential:
            req = LiveRequest(runner, xi, temps)
            k = int(pol.choose(0, req, ctx, kmax))
            k = min(max(k, 0), 3)
            pred = req.predict(k)
            nsync[i] = req.n_sync
        else:
            k = int(pol.choose(0, None, ctx, kmax))
            pred = int(model.forward_prefix(xi, k).argmax(1).item())
            nsync[i] = 1
        f_abs = time.perf_counter()
        f = f_abs - base
        v = f > arrivals[i] + deadline
        z = max(z + Z_STEP * (float(v) - EPS_TARGET), 0.0)
        exits[i], finish[i], starts[i] = k, f, s
        correct[i] = pred == y[idx[i]]
    viol = finish > arrivals + deadline
    soj = finish - arrivals
    return {"acc": float((correct & ~viol).mean()),
            "acc_cond": float(correct[~viol].mean()),
            "acc_served": float(correct.mean()),
            "viol": float(viol.mean()),
            "mean_lat_ms": float(soj.mean() * 1e3),
            "p95_lat_ms": float(np.percentile(soj, 95) * 1e3),
            "p99_lat_ms": float(np.percentile(soj, 99) * 1e3),
            "mean_exit": float(exits.mean() + 1),
            "mean_service_ms": float(np.mean(
                np.diff(np.c_[starts, finish], axis=1)) * 1e3),
            "ctrl_us_mean": float(ctrl_us.mean()),
            "ctrl_us_p99": float(np.percentile(ctrl_us, 99)),
            "sync_per_req": float(nsync.mean()),
            "z_final": float(z),
            "duration_s": float(finish[-1]),
            "t_window": (base, base + float(finish[-1]))}


@torch.no_grad()
def stage_run(scenarios=("S3", "S4"), tseeds=(0, 1), methods=None,
              n_req=20000, scaled=False, table_q=None, suffix=""):
    """scaled=False keeps the paper's arrival traces and deadline (built
    on the offline profile) although the live server is slower; with
    scaled=True traces and deadline are rescaled to the live full-network
    service time, so every scenario has the same normalised load and
    deadline as in the paper (and the matched sim_paper_profile run uses
    the paper-time version of the same trace)."""
    methods = methods or LIVE_METHODS
    with open(os.path.join(OUT, "live_profile.json")) as f:
        prof = json.load(f)
    lat_seq, lat_pre, pw = live_hw(prof)
    seq_s = [np.array(v) / 1e3 for v in prof["seq_samples_ms"]]
    pre_s = [np.array(v) / 1e3 for v in prof["prefix_samples_ms"]]
    C = R.ctx_for(ARCH, DS, BSEED, "gpu")
    H0 = C["H"]
    deadline = H0["deadline"]          # paper deadline: 4 x 4.77 ms
    tscale = lat_seq[-1] / H0["lat_seq"][-1] if scaled else 1.0
    deadline_live = deadline * tscale
    tag = "_scaled" if scaled else ""
    if table_q is not None:
        # controller (guard, pricing, utilisation estimate) uses the
        # q-th percentile of the live service-time samples instead of the
        # median; the time scale stays tied to the median full latency.
        lat_seq = np.maximum.accumulate(
            np.array([np.percentile(v, table_q) for v in seq_s]))
        lat_pre = np.maximum.accumulate(
            np.array([np.percentile(v, table_q) for v in pre_s]))
        tag += f"_q{int(table_q)}"
    tag += suffix
    model, x, y = load_model_and_images()
    runner = StepRunner(model)
    temps = C["temps"]
    # warm-up
    for i in range(300):
        LiveRequest(runner, x[i:i + 1].cuda(), temps).predict(3)
    ps = PowerStream()
    time.sleep(2.0)
    t0 = time.perf_counter(); time.sleep(8.0); t1 = time.perf_counter()
    idle_now = ps.window(t0, t1)["mean_power_w"]
    out_path = os.path.join(OUT, f"live_results{tag}.jsonl")
    fout = open(out_path, "a", encoding="utf-8")
    for scen in scenarios:
        for ts in tseeds:
            arr_paper, idx = make_trace(scen, n_req, 10000,
                                        H0["lat_seq"][-1], ts)
            arrivals = arr_paper * tscale
            for name in methods:
                p, feas = R.tuned_params(ARCH, DS, BSEED, "gpu", name)
                pol, guard, kind = R.make(name, dict(p), C)
                # controller uses the live-mode profile for pricing
                if hasattr(pol, "l"):
                    pol.l = np.asarray(lat_seq, float)
                    pol.dl = np.diff(pol.l) / pol.l[-1]
                r = live_run(model, x, y, runner, temps, pol, guard,
                             arrivals, idx, lat_seq, lat_pre, deadline_live,
                             rate_win=RATE_WIN * tscale)
                w = ps.window(*r.pop("t_window"))
                row = {"mode": "live", "scenario": scen, "tseed": ts,
                       "method": name, "params": p, **r, **(w or {})}
                if w:
                    row["e_wall_mj"] = (w["mean_power_w"] * r["duration_s"]
                                        / n_req * 1e3)
                fout.write(json.dumps(row) + "\n"); fout.flush()
                print(scen, ts, name, {k: row[k] for k in
                                       ("acc", "viol", "mean_exit",
                                        "sync_per_req")}, flush=True)
                time.sleep(2.0)
                # matched simulations on the same trace
                pol2, guard2, _ = R.make(name, dict(p), C)
                if hasattr(pol2, "l"):
                    pol2.l = np.asarray(lat_seq, float)
                    pol2.dl = np.diff(pol2.l) / pol2.l[-1]
                for mode, kw in [
                    ("sim_live_profile",
                     dict(arr=arrivals, dl=deadline_live, rw=RATE_WIN * tscale,
                          lat_seq=lat_seq, lat_pre=lat_pre,
                          en_s=pw * lat_seq, en_p=pw * lat_pre,
                          service_samples=(seq_s, pre_s), p_idle=idle_now)),
                    ("sim_paper_profile",
                     dict(arr=arr_paper, dl=deadline, rw=RATE_WIN,
                          lat_seq=H0["lat_seq"], lat_pre=H0["lat_pre"],
                          en_s=H0["en_s"], en_p=H0["en_p"],
                          jitter_std=H0["jit"], p_idle=H0["p_idle"]))]:
                    pol3, guard3, _ = R.make(name, dict(p), C)
                    if mode == "sim_live_profile" and hasattr(pol3, "l"):
                        pol3.l = np.asarray(lat_seq, float)
                        pol3.dl = np.diff(pol3.l) / pol3.l[-1]
                    rs = simulate(pol3, C["dt"], kw["arr"], idx,
                                  kw["lat_seq"], kw["lat_pre"], kw["en_s"],
                                  kw["en_p"], kw["dl"], guard=guard3,
                                  jitter_std=kw.get("jitter_std"),
                                  service_samples=kw.get("service_samples"),
                                  rng=np.random.RandomState(ts + 7),
                                  p_idle=kw["p_idle"], rate_win=kw["rw"])
                    rs.pop("trace", None); rs.pop("exit_frac", None)
                    fout.write(json.dumps({"mode": mode, "scenario": scen,
                                           "tseed": ts, "method": name,
                                           **rs}) + "\n")
                fout.flush()
    fout.close()
    ps.close()
    with open(os.path.join(OUT, f"live_session{tag}.json"), "w") as f:
        json.dump({"idle_power_w_session": idle_now,
                   "deadline_s": deadline_live, "time_scale": tscale}, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["profile", "run"])
    ap.add_argument("--scenarios", default="S3,S4")
    ap.add_argument("--tseeds", default="0,1")
    ap.add_argument("--methods", default=None)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--scaled", action="store_true")
    ap.add_argument("--table-q", type=float, default=None)
    ap.add_argument("--suffix", default="",
                    help="appended to the output file names (repeat runs)")
    a = ap.parse_args()
    if a.stage == "profile":
        stage_profile()
    else:
        stage_run(a.scenarios.split(","),
                  [int(t) for t in a.tseeds.split(",")],
                  a.methods.split(",") if a.methods else None, a.n,
                  a.scaled, a.table_q, a.suffix)
