# AGER: guarded gain-table exit regulation for deadline-aware edge serving

Code and artifacts for the paper "Guarded gain-table exit regulation of
lightweight multi-exit neural networks for deadline-aware edge inference"
(Discover Artificial Intelligence, revised submission). Every table, figure
and number in the paper is regenerated from the files in this repository by
the scripts below; no number is entered by hand.

## Layout

- `src/models.py`: multi-exit MobileNetV2 (CIFAR and 64x64 Tiny ImageNet
  variants) and ResNet-18-EE.
- `src/train_backbone.py`: joint training of the backbone and exit heads;
  dumps cached per-exit logits for the validation and test splits.
  `src/train_all.py` trains every backbone used in the paper.
- `src/profile_latency.py`: per-exit latency, jitter and power profiling on
  the local GPU and CPU.
- `src/policies.py`: AGER and every baseline (BranchyNet, SDN, SDN-Q,
  SPINN-style scheduler, Edgent-style deadline exit, DQN, Oracle).
- `src/serve_sim.py`: batch-size-one FIFO serving simulator (arrival traces,
  backlog-aware guard, jitter, energy accounting including idle power, DQN
  training).
- `experiments/run_r1.py`: the evaluation protocol of the paper: DQN
  training, joint tuning of each method's parameters and its own guard
  reserve on validation traces, main evaluation, load and deadline sweeps,
  and the one-at-a-time sensitivity study. It reuses data loaders from
  `experiments/run_edge_benchmark.py` (the first-submission driver, kept for
  reference).
- `experiments/eval_r1.py`: aggregation: paired differences, per-backbone
  means, hierarchical bootstrap intervals, Wilcoxon tests with Holm
  adjustment.
- `experiments/live_serve.py`: the live end-to-end GPU server (real
  device-host synchronisation at every gate read, controller in the loop,
  board power streamed from nvidia-smi).
- `experiments/run_isoenergy.py`, `experiments/analyze_isoenergy.py`,
  `experiments/gen_isoenergy.py`: the matched-energy comparison
  (accuracy--energy sweeps of AGER and the threshold policies on the
  evaluation traces; Fig. 6 and Supplementary Table S6 of the paper).
- `experiments/gen_report_r1.py`: rebuilds every figure and table of the
  paper; `experiments/fill_values.py` computes the numbers quoted in the
  text. Both write to the folder given by the environment variable
  `AGER_PAPER_DIR` (default `./paper`).
- `real_runs/edge/`: our results. `profile/` measured latency and power
  profiles; `bench_r1/` tuned parameters, raw result rows and the aggregated
  `numbers_r1.json`; `live/` live-server results (see below);
  `backbones/*/` training metadata.

The trained checkpoints and cached logits (about 370 MB) are attached
to release v1.0 of this repository as `ager-backbones-logits.zip`.
Unzip the archive in the repository root; it fills
`real_runs/edge/backbones/`.

## Reproduce

Python 3.10 or newer.

```bash
pip install -r requirements.txt
# 1. train backbones (3 seeds per configuration) and cache logits
#    (or unzip the release archive and skip this step)
python src/train_all.py
# 2. measure the hardware profile on your machine
python src/profile_latency.py --arch mbv2ee
python src/profile_latency.py --arch mbv2ee64
python src/profile_latency.py --arch res18ee
# 3. serving benchmark
python experiments/run_r1.py --stage dqn
python experiments/run_r1.py --stage tune
python experiments/run_r1.py --stage eval
python experiments/run_r1.py --stage extra
python experiments/run_r1.py --stage sens
python experiments/eval_r1.py
# 4. figures, tables and quoted numbers
python experiments/gen_report_r1.py --timeline
python experiments/fill_values.py
# 5. matched-energy comparison (Fig. 6, Supplementary Table S6)
python experiments/run_isoenergy.py
python experiments/analyze_isoenergy.py
python experiments/gen_isoenergy.py
```

### Live server (optional; NVIDIA GPU with nvidia-smi)

```bash
python experiments/live_serve.py --stage profile
python experiments/live_serve.py --stage run --scaled
```

`--scaled` multiplies arrival times, rate window and deadline by the ratio
of the live to the offline full-network median latency, so that the
normalised load equals that of the benchmark (the setting reported in the
paper). Without it the paper's traces are replayed unchanged.

Runs disturbed by other processes on the host were identified with a
policy-independent rule (99th percentile of host-side controller time above
1.1 times the median over all runs) and repeated once, e.g.

```bash
python experiments/live_serve.py --stage run --scaled --scenarios S3 --tseeds 0 --methods AGER --suffix _rerun
```

`real_runs/edge/live/` contains all of them: `live_results_scaled.jsonl`
(first session, every run), `live_results_scaled_rerun.jsonl` (the
repeats; `gen_report_r1.py` uses a repeat in place of its first-session
row), `live_results.jsonl` (an earlier session on the unscaled traces) and
the live profiles.

The shipped results come from an RTX 3070 Laptop GPU with an i7-11800H
CPU; steps 1 and 2 regenerate them on other hardware. CIFAR-10/100
download automatically; Tiny ImageNet must be downloaded once from
https://cs231n.stanford.edu/tiny-imagenet-200.zip and unzipped into `data/`.

## Licence

Code: MIT (see `LICENSE`).
