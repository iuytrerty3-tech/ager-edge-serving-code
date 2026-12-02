"""Multi-exit lightweight backbones for edge inference experiments.

Two CIFAR-adapted backbones, each with four exits:
  - MultiExitMobileNetV2 (primary, ~2.4M params)
  - MultiExitResNet18   (generalisation study)

Each exit head is deliberately light: 1x1 conv -> BN -> ReLU -> GAP -> linear.
forward() returns the list of all exit logits (training); forward_prefix(k)
runs only the layers needed for exit k (deployment-faithful early exit).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExitHead(nn.Module):
    def __init__(self, in_ch, num_classes, mid_ch=128):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, mid_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(mid_ch)
        self.fc = nn.Linear(mid_ch, num_classes)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


# ---------------------------------------------------------------- MobileNetV2

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden = int(round(inp * expand_ratio))
        self.use_res = stride == 1 and inp == oup
        layers = []
        if expand_ratio != 1:
            layers += [nn.Conv2d(inp, hidden, 1, bias=False),
                       nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True)]
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, oup, 1, bias=False), nn.BatchNorm2d(oup),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        return x + out if self.use_res else out


class MultiExitMobileNetV2(nn.Module):
    """CIFAR-adapted MobileNetV2 (stride-1 stem) with exits after
    blocks 6, 10, 13 and the final head."""

    # t, c, n, s  (s adjusted for 32x32 input)
    cfg = [(1, 16, 1, 1), (6, 24, 2, 1), (6, 32, 3, 2), (6, 64, 4, 2),
           (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]
    exit_after = [6, 10, 13]  # 1-based cumulative block indices for exits 1-3

    def __init__(self, num_classes=10, stage2_stride=1):
        super().__init__()
        # stage2_stride=2 adapts the network to 64x64 inputs (Tiny
        # ImageNet): the extra downsampling restores the CIFAR feature-map
        # sizes from stage 3 onwards.
        self.cfg = [tuple(c) for c in self.cfg]
        if stage2_stride != 1:
            t, c, n, _ = self.cfg[1]
            self.cfg[1] = (t, c, n, stage2_stride)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU6(inplace=True))
        blocks, in_ch = [], 32
        for t, c, n, s in self.cfg:
            for i in range(n):
                blocks.append(InvertedResidual(in_ch, c, s if i == 0 else 1, t))
                in_ch = c
        self.blocks = nn.ModuleList(blocks)
        self.head_conv = nn.Sequential(
            nn.Conv2d(in_ch, 1280, 1, bias=False),
            nn.BatchNorm2d(1280), nn.ReLU6(inplace=True))
        self.classifier = nn.Linear(1280, num_classes)
        exit_chs = [self.cfg_channel(i) for i in self.exit_after]
        self.exits = nn.ModuleList(
            [ExitHead(ch, num_classes) for ch in exit_chs])
        self.num_exits = 4

    def cfg_channel(self, block_idx):
        cum = 0
        for t, c, n, s in self.cfg:
            cum += n
            if block_idx <= cum:
                return c
        return self.cfg[-1][1]

    def forward(self, x):
        x = self.stem(x)
        outs = []
        for i, blk in enumerate(self.blocks, 1):
            x = blk(x)
            if i in self.exit_after:
                outs.append(self.exits[self.exit_after.index(i)](x))
        x = self.head_conv(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        outs.append(self.classifier(x))
        return outs

    def forward_prefix(self, x, k):
        """Run only what exit k (0-based) needs. Deployment-faithful."""
        x = self.stem(x)
        if k < 3:
            stop = self.exit_after[k]
            for i, blk in enumerate(self.blocks, 1):
                x = blk(x)
                if i == stop:
                    return self.exits[k](x)
        for blk in self.blocks:
            x = blk(x)
        x = self.head_conv(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.classifier(x)

    def forward_seq(self, x, k):
        """Sequential early-exit mode: compute every gate head up to and
        including exit k (what an adaptive policy pays at deployment)."""
        x = self.stem(x)
        out = None
        for i, blk in enumerate(self.blocks, 1):
            x = blk(x)
            if i in self.exit_after:
                j = self.exit_after.index(i)
                if j <= k:
                    out = self.exits[j](x)
                if j == k:
                    return out
        x = self.head_conv(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.classifier(x)


# ------------------------------------------------------------------- ResNet18

class BasicBlock(nn.Module):
    def __init__(self, inp, oup, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, oup, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(oup)
        self.conv2 = nn.Conv2d(oup, oup, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(oup)
        self.short = nn.Sequential()
        if stride != 1 or inp != oup:
            self.short = nn.Sequential(
                nn.Conv2d(inp, oup, 1, stride, bias=False),
                nn.BatchNorm2d(oup))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.short(x), inplace=True)


class MultiExitResNet18(nn.Module):
    """CIFAR ResNet-18 with exits after layer1, layer2, layer3, and final."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.layer1 = self._make(64, 64, 2, 1)
        self.layer2 = self._make(64, 128, 2, 2)
        self.layer3 = self._make(128, 256, 2, 2)
        self.layer4 = self._make(256, 512, 2, 2)
        self.fc = nn.Linear(512, num_classes)
        self.exits = nn.ModuleList([ExitHead(c, num_classes)
                                    for c in (64, 128, 256)])
        self.num_exits = 4

    @staticmethod
    def _make(inp, oup, n, stride):
        layers = [BasicBlock(inp, oup, stride)]
        layers += [BasicBlock(oup, oup) for _ in range(n - 1)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); o1 = self.exits[0](x)
        x = self.layer2(x); o2 = self.exits[1](x)
        x = self.layer3(x); o3 = self.exits[2](x)
        x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return [o1, o2, o3, self.fc(x)]

    def forward_prefix(self, x, k):
        x = self.stem(x)
        x = self.layer1(x)
        if k == 0:
            return self.exits[0](x)
        x = self.layer2(x)
        if k == 1:
            return self.exits[1](x)
        x = self.layer3(x)
        if k == 2:
            return self.exits[2](x)
        x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)

    def forward_seq(self, x, k):
        x = self.stem(x)
        x = self.layer1(x)
        o = self.exits[0](x)
        if k == 0:
            return o
        x = self.layer2(x)
        o = self.exits[1](x)
        if k == 1:
            return o
        x = self.layer3(x)
        o = self.exits[2](x)
        if k == 2:
            return o
        x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


INPUT_RES = {"mbv2ee": 32, "res18ee": 32, "mbv2ee64": 64}


def build_model(arch, num_classes):
    if arch == "mbv2ee":
        return MultiExitMobileNetV2(num_classes)
    if arch == "mbv2ee64":
        return MultiExitMobileNetV2(num_classes, stage2_stride=2)
    if arch == "res18ee":
        return MultiExitResNet18(num_classes)
    raise ValueError(arch)


# --------------------------------------------------------------- FLOPs counts

def count_exit_flops(model, input_size=(1, 3, 32, 32)):
    """MACs (multiply-accumulates) needed to reach each exit, via hooks on
    forward_prefix. Returns list of per-exit MAC counts."""
    counts = []
    total = [0]

    def conv_hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            oc = out.shape[1] * out.shape[2] * out.shape[3]
            kk = mod.kernel_size[0] * mod.kernel_size[1]
            total[0] += oc * kk * (mod.in_channels // mod.groups)
        elif isinstance(mod, nn.Linear):
            total[0] += mod.in_features * mod.out_features

    handles = [m.register_forward_hook(conv_hook)
               for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        for k in range(model.num_exits):
            total[0] = 0
            model.forward_prefix(torch.zeros(input_size), k)
            counts.append(int(total[0]))
    for h in handles:
        h.remove()
    return counts


def count_params(model):
    return sum(p.numel() for p in model.parameters())
