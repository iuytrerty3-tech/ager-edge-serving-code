"""Measure per-exit batch-1 latency and per-exit energy on this machine.

Latency: forward_prefix (direct-to-exit) and forward_seq (sequential
early-exit with all gate heads), 100 warmup + 500 timed iterations,
median and std reported.  GPU timing uses torch.cuda.synchronize; CPU
timing uses perf_counter with torch threads fixed.

Energy (GPU only): sustained forward_seq(k) loop for ~8 s while sampling
nvidia-smi power.draw at ~10 Hz; energy per request = mean loop power x
median sequential latency.  Idle power is sampled first and reported.

Output: real_runs/edge/profile/<arch>_profile.json
"""

import argparse, json, os, subprocess, threading, time

import numpy as np
import torch

from models import INPUT_RES, build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def time_fn(fn, x, warmup, iters, sync):
    for _ in range(warmup):
        fn(x)
    if sync:
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(x)
        if sync:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return float(np.median(ts)), float(ts.std()), float(ts.mean())


class PowerSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.stop_flag = [], False

    def run(self):
        while not self.stop_flag:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True)
            try:
                self.samples.append(float(out.stdout.strip()))
            except ValueError:
                pass
            time.sleep(0.08)


def sample_power(seconds):
    s = PowerSampler()
    s.start()
    time.sleep(seconds)
    s.stop_flag = True
    s.join()
    return s.samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["mbv2ee", "res18ee", "mbv2ee64"])
    ap.add_argument("--cpu-threads", type=int, default=4)
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "real_runs", "edge", "profile")
    os.makedirs(out_dir, exist_ok=True)
    res = {"arch": args.arch, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0),
           "cpu_threads": args.cpu_threads}

    ncls = 200 if args.arch == "mbv2ee64" else 10
    res_px = INPUT_RES[args.arch]
    model = build_model(args.arch, ncls).eval()
    x_cpu = torch.randn(1, 3, res_px, res_px)
    res["input_res"] = res_px
    res["num_classes"] = ncls

    # ---------------- GPU latency
    m = model.cuda()
    xg = x_cpu.cuda()
    gpu = {"prefix": [], "seq": []}
    with torch.no_grad():
        for k in range(4):
            med, std, mean = time_fn(lambda t: m.forward_prefix(t, k), xg,
                                     100, 500, sync=True)
            gpu["prefix"].append({"median_ms": med * 1e3, "std_ms": std * 1e3,
                                  "mean_ms": mean * 1e3})
            med, std, mean = time_fn(lambda t: m.forward_seq(t, k), xg,
                                     100, 500, sync=True)
            gpu["seq"].append({"median_ms": med * 1e3, "std_ms": std * 1e3,
                               "mean_ms": mean * 1e3})
    res["gpu_latency"] = gpu

    # ---------------- GPU energy
    idle = sample_power(4.0)
    res["gpu_idle_power_w"] = float(np.mean(idle))
    energy = []
    with torch.no_grad():
        for k in range(4):
            stopf = [False]

            def loop():
                while not stopf[0]:
                    m.forward_seq(xg, k)
                    torch.cuda.synchronize()

            th = threading.Thread(target=loop, daemon=True)
            th.start()
            time.sleep(1.0)  # let the loop settle
            samples = sample_power(8.0)
            stopf[0] = True
            th.join()
            time.sleep(1.0)
            p_mean = float(np.mean(samples))
            lat_s = gpu["seq"][k]["median_ms"] / 1e3
            energy.append({
                "loop_power_w": p_mean,
                "energy_total_mj": p_mean * lat_s * 1e3,
                "energy_dyn_mj": (p_mean - res["gpu_idle_power_w"])
                                 * lat_s * 1e3,
            })
    res["gpu_energy"] = energy

    # ---------------- CPU latency
    del m, xg
    torch.cuda.empty_cache()
    torch.set_num_threads(args.cpu_threads)
    mc = model.cpu()
    cpu = {"prefix": [], "seq": []}
    with torch.no_grad():
        for k in range(4):
            med, std, mean = time_fn(lambda t: mc.forward_prefix(t, k),
                                     x_cpu, 30, 200, sync=False)
            cpu["prefix"].append({"median_ms": med * 1e3, "std_ms": std * 1e3,
                                  "mean_ms": mean * 1e3})
            med, std, mean = time_fn(lambda t: mc.forward_seq(t, k),
                                     x_cpu, 30, 200, sync=False)
            cpu["seq"].append({"median_ms": med * 1e3, "std_ms": std * 1e3,
                               "mean_ms": mean * 1e3})
    res["cpu_latency"] = cpu

    path = os.path.join(out_dir, f"{args.arch}_profile.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
