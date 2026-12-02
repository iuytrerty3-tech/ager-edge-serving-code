"""Train a multi-exit backbone and cache per-exit logits for the serving
benchmark.  GPU-resident data pipeline (no DataLoader): the whole dataset
lives on the GPU as uint8; per-sample random crop and flip are vectorised
on the GPU, which removes the Windows dataloader bottleneck.

Outputs under real_runs/edge/backbones/<arch>_<dataset>_s<seed>/:
  ckpt.pt          model weights
  logits_val.npz   per-exit logits + labels on the 5k held-out val split
  logits_test.npz  per-exit logits + labels on the 10k test set
  metrics.json     per-exit accuracy, params, MACs, config, env versions

Usage:
  python src/train_backbone.py --arch mbv2ee --dataset cifar10 --seed 0
"""

import argparse, json, os, platform, random, time

import numpy as np
import torch
import torch.nn as nn
import torchvision

from models import INPUT_RES, build_model, count_exit_flops, count_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

MEAN = {"cifar10": (0.4914, 0.4822, 0.4465), "cifar100": (0.5071, 0.4865, 0.4409),
        "tinyimagenet": (0.4802, 0.4481, 0.3975)}
STD = {"cifar10": (0.2470, 0.2435, 0.2616), "cifar100": (0.2673, 0.2564, 0.2762),
       "tinyimagenet": (0.2770, 0.2691, 0.2821)}
TIN_VAL_PER_CLASS = 50  # held out from the 500 training images per class
EXIT_LOSS_W = [0.5, 0.5, 0.75, 1.0]
VAL_SIZE = 5000
SPLIT_SEED = 1234  # fixed train/val split shared by every run


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_tinyimagenet_arrays():
    """Tiny ImageNet (200 classes, 64x64). The official validation split
    (10k labelled images) serves as the test set; a fixed 50-per-class
    split of the training images serves as validation. Arrays are cached
    as uint8 .npz after the first decode."""
    cache = os.path.join(DATA, "tinyimagenet_u8.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["xtr"], z["ytr"], z["xte"], z["yte"]
    from PIL import Image
    base = os.path.join(DATA, "tiny-imagenet-200")
    wnids = sorted(l.strip() for l in open(os.path.join(base, "wnids.txt")))
    cid = {w: i for i, w in enumerate(wnids)}
    xtr, ytr = [], []
    for w in wnids:
        d = os.path.join(base, "train", w, "images")
        for fn in sorted(os.listdir(d)):
            xtr.append(np.asarray(Image.open(os.path.join(d, fn))
                                  .convert("RGB")))
            ytr.append(cid[w])
    xte, yte = [], []
    for line in open(os.path.join(base, "val", "val_annotations.txt")):
        fn, w = line.split("\t")[:2]
        xte.append(np.asarray(Image.open(os.path.join(base, "val", "images",
                                                      fn)).convert("RGB")))
        yte.append(cid[w])
    xtr, ytr = np.stack(xtr), np.array(ytr, np.int64)
    xte, yte = np.stack(xte), np.array(yte, np.int64)
    np.savez(cache, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte


def load_gpu_data(dataset, device):
    if dataset == "tinyimagenet":
        xtr, ytr, xte, yte = load_tinyimagenet_arrays()
        rng = np.random.RandomState(SPLIT_SEED)
        val_idx = np.concatenate([
            rng.permutation(np.where(ytr == c)[0])[:TIN_VAL_PER_CLASS]
            for c in range(200)])
        mask = np.ones(len(ytr), bool); mask[val_idx] = False
        tr_idx = np.where(mask)[0]
        x_all = torch.from_numpy(xtr).permute(0, 3, 1, 2).contiguous()
        y_all = torch.from_numpy(ytr)
        mean = torch.tensor(MEAN[dataset], device=device).view(1, 3, 1, 1) * 255
        std = torch.tensor(STD[dataset], device=device).view(1, 3, 1, 1) * 255
        return (x_all[tr_idx].to(device), y_all[tr_idx].to(device),
                x_all[val_idx].to(device), y_all[val_idx].to(device),
                torch.from_numpy(xte).permute(0, 3, 1, 2).contiguous()
                .to(device), torch.from_numpy(yte).to(device), mean, std,
                200)
    ncls = 10 if dataset == "cifar10" else 100
    cls = (torchvision.datasets.CIFAR10 if ncls == 10
           else torchvision.datasets.CIFAR100)
    tr = cls(DATA, train=True, download=True)
    te = cls(DATA, train=False, download=True)
    x_all = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    y_all = torch.tensor(tr.targets)
    x_te = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
    y_te = torch.tensor(te.targets)

    rng = np.random.RandomState(SPLIT_SEED)
    perm = rng.permutation(len(x_all))
    val_idx = torch.from_numpy(perm[:VAL_SIZE].copy())
    tr_idx = torch.from_numpy(perm[VAL_SIZE:].copy())

    mean = torch.tensor(MEAN[dataset], device=device).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD[dataset], device=device).view(1, 3, 1, 1) * 255
    return (x_all[tr_idx].to(device), y_all[tr_idx].to(device),
            x_all[val_idx].to(device), y_all[val_idx].to(device),
            x_te.to(device), y_te.to(device), mean, std, ncls)


def augment(x_u8, mean, std, gen):
    """Per-sample random crop (pad = size/8) + horizontal flip, on GPU."""
    b, size = x_u8.shape[0], x_u8.shape[-1]
    pad = size // 8
    x = x_u8.float()
    x = torch.nn.functional.pad(x, (pad,) * 4, mode="constant", value=0)
    dy = torch.randint(0, 2 * pad + 1, (b,), device=x.device, generator=gen)
    dx = torch.randint(0, 2 * pad + 1, (b,), device=x.device, generator=gen)
    xu = x.unfold(2, size, 1).unfold(3, size, 1)  # [B,3,P,P,size,size]
    x = xu[torch.arange(b, device=x.device), :, dy, dx]
    flip = torch.rand(b, device=x.device, generator=gen) < 0.5
    x[flip] = x[flip].flip(-1)
    return (x - mean) / std


def normalize(x_u8, mean, std):
    return (x_u8.float() - mean) / std


@torch.no_grad()
def evaluate(model, x_u8, y, mean, std, n_exits, batch=1000):
    model.eval()
    correct = np.zeros(n_exits)
    for i in range(0, len(y), batch):
        xb = normalize(x_u8[i:i + batch], mean, std)
        with torch.autocast("cuda", torch.float16):
            outs = model(xb)
        for k, o in enumerate(outs):
            correct[k] += (o.argmax(1) == y[i:i + batch]).sum().item()
    return (correct / len(y)).tolist()


@torch.no_grad()
def dump_logits(model, x_u8, y, mean, std, n_exits, path, batch=1000):
    model.eval()
    logits = [[] for _ in range(n_exits)]
    for i in range(0, len(y), batch):
        xb = normalize(x_u8[i:i + batch], mean, std)
        with torch.autocast("cuda", torch.float16):
            outs = model(xb)
        for k, o in enumerate(outs):
            logits[k].append(o.float().cpu().numpy())
    arrs = {f"exit{k}": np.concatenate(l).astype(np.float16)
            for k, l in enumerate(logits)}
    arrs["labels"] = y.cpu().numpy().astype(np.int64)
    np.savez_compressed(path, **arrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["mbv2ee", "res18ee", "mbv2ee64"])
    ap.add_argument("--dataset", required=True,
                    choices=["cifar10", "cifar100", "tinyimagenet"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    args = ap.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    out_dir = os.path.join(ROOT, "real_runs", "edge", "backbones",
                           f"{args.arch}_{args.dataset}_s{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    (x_tr, y_tr, x_va, y_va, x_te, y_te, mean, std,
     ncls) = load_gpu_data(args.dataset, device)
    model = build_model(args.arch, ncls).to(device)
    res = INPUT_RES[args.arch]
    macs = count_exit_flops(build_model(args.arch, ncls), (1, 3, res, res))

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=args.wd, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.amp.GradScaler()
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed * 7919 + 13)

    n = len(y_tr)
    steps = n // args.batch
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device, generator=gen)
        for s in range(steps):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            xb = augment(x_tr[idx], mean, std, gen)
            yb = y_tr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.float16):
                outs = model(xb)
                loss = sum(w * crit(o, yb)
                           for w, o in zip(EXIT_LOSS_W, outs))
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        sched.step()
        if (ep + 1) % 10 == 0 or ep == args.epochs - 1:
            acc = evaluate(model, x_va, y_va, mean, std, model.num_exits)
            print(f"ep{ep+1} val acc " + " ".join(f"{a:.4f}" for a in acc),
                  flush=True)

    train_time = time.time() - t0
    val_acc = evaluate(model, x_va, y_va, mean, std, model.num_exits)
    test_acc = evaluate(model, x_te, y_te, mean, std, model.num_exits)
    torch.save(model.state_dict(), os.path.join(out_dir, "ckpt.pt"))
    dump_logits(model, x_va, y_va, mean, std, model.num_exits,
                os.path.join(out_dir, "logits_val.npz"))
    dump_logits(model, x_te, y_te, mean, std, model.num_exits,
                os.path.join(out_dir, "logits_test.npz"))

    metrics = {
        "arch": args.arch, "dataset": args.dataset, "seed": args.seed,
        "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
        "wd": args.wd, "exit_loss_w": EXIT_LOSS_W, "split_seed": SPLIT_SEED,
        "val_acc": val_acc, "test_acc": test_acc,
        "params": count_params(model), "macs_per_exit": macs,
        "train_time_s": train_time,
        "env": {"python": platform.python_version(),
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "gpu": torch.cuda.get_device_name(0)},
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("DONE", out_dir, "test_acc", test_acc, flush=True)


if __name__ == "__main__":
    main()
