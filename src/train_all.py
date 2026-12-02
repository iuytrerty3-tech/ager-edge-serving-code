"""Sequential driver: train all backbone runs needed for the paper.
mbv2ee on cifar10/cifar100 x seeds 0-2 (primary), mbv2ee64 on Tiny
ImageNet x seeds 0-2, res18ee on cifar100 x seeds 0-2 (backbone
generalisation)."""

import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = ([("mbv2ee", ds, s) for ds in ("cifar10", "cifar100")
         for s in (0, 1, 2)]
        + [("mbv2ee64", "tinyimagenet", s) for s in (0, 1, 2)]
        + [("res18ee", "cifar100", s) for s in (0, 1, 2)])

for arch, ds, seed in RUNS:
    out = os.path.join(os.path.dirname(HERE), "real_runs", "edge",
                       "backbones", f"{arch}_{ds}_s{seed}", "metrics.json")
    if os.path.exists(out):
        print("skip (done)", arch, ds, seed, flush=True)
        continue
    t0 = time.time()
    print("=== training", arch, ds, "seed", seed, flush=True)
    r = subprocess.run([sys.executable,
                        os.path.join(HERE, "train_backbone.py"),
                        "--arch", arch, "--dataset", ds,
                        "--seed", str(seed)])
    if r.returncode != 0:
        print("FAILED", arch, ds, seed, flush=True)
        sys.exit(1)
    print(f"=== done in {(time.time()-t0)/60:.1f} min", flush=True)
print("ALL TRAINING DONE", flush=True)
