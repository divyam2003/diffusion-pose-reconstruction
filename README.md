# Diffusion + Graph Networks for 3D Human Pose from 2D Keypoints

Reconstructing 3D human pose from 2D keypoints with a denoising diffusion probabilistic model (DDPM), using graph convolutional networks (GCN) and graph isomorphism network (GIN) layers so the denoiser treats the skeleton as a graph instead of 17 independent points.

Started as my B.Tech thesis in avionics at IIST; rebuilt here as a small, runnable reference implementation.

## Why this is non-trivial

- **2D→3D lifting is ill-posed.** Many 3D poses project to the same 2D keypoints. A point-estimate regressor picks one of them, confidently, and is wrong. A diffusion model represents the conditional distribution instead, so uncertainty is expressed by sampling rather than hidden in a single output.
- **Skeletons are graphs, not vectors.** A wrist is only meaningful relative to an elbow. Flattening keypoints into an MLP throws that structure away; message passing along the bone tree keeps it.
- **The metric is easy to get wrong.** MPJPE without Procrustes alignment is a different number from p-MPJPE with it. Both are reported, and the protocol is stated.

## Method

| Stage | Implementation |
|---|---|
| Input | 2D keypoints, root-relative, normalised by torso length |
| Encoder | GCN layer + 3 GIN layers over the 17-joint H36M tree (`models/gcn.py`) |
| Denoiser | MLP over `[x_t, 2D keypoints, graph-encoded 2D features]`, time conditioning by FiLM, graph layers between (`models/denoiser.py`) |
| Diffusion | Linear-beta DDPM, 100 steps, noise-prediction MSE, ancestral sampling (`models/diffusion.py`) |
| Metrics | MPJPE, p-MPJPE (per-sample Procrustes, rotation + scale), PCK@150 mm (`metrics.py`) |

Depth is genuinely ambiguous here: poses are generated, then randomly rotated about the vertical axis, so near-identical 2D inputs correspond to different 3D targets. That is what a one-shot regressor cannot handle and what sampling can.

## Results

**Measured on synthetic data**, 250 held-out samples, torso length assumed 400 mm. These numbers are not comparable to published Human3.6M results and are not intended to be — the dataset here is generated, so what the table shows is the relative effect of adding graph structure and then diffusion, not a benchmark record.

| Model | MPJPE (mm) ↓ | p-MPJPE (mm) ↓ | PCK@150 mm ↑ |
|---|---|---|---|
| Baseline MLP lift | 171.7 | 136.5 | 59.5% |
| + GCN encoder | 171.1 | 135.9 | 59.0% |
| Full: GCN + DDPM, single sample (DDIM, 100 steps) | 200.1 | 160.1 | 59.8% |
| Full: GCN + DDPM, mean of 8 samples (DDIM, 50 steps) | 184.4 | 146.2 | 58.5% |

**Read that table honestly: the diffusion model does not beat the regressors here.** That is not a bug, and it is the most interesting thing in this repository.

MPJPE is minimised by the conditional mean of the pose distribution. A deterministic regressor estimates that mean directly. A diffusion model instead *samples* from the distribution, so a single draw carries sampling variance that lands straight in the error. Averaging 8 samples removes most of it (200 → 184 mm) and gets close to the regressors, which is exactly what the theory predicts.

What the diffusion model buys you is the distribution itself, not a lower mean error:

- **Sample spread as an uncertainty signal.** Per-input spread averaged 38.7 mm. Rank correlation between spread and actual error was **+0.22** at k = 4 samples — positive but weak, and k = 4 gives a noisy std estimate; run the script below with k = 16 before trusting the number.
- **Plausible variety.** Sampling repeatedly yields distinct poses consistent with the same 2D input, which is what you want if the downstream task is tracking, not single-frame regression.
- **Where regression is genuinely better:** if your only deliverable is one pose per frame and mean error is the metric, use the regressor. It is 4× cheaper at inference and slightly more accurate.

The graph encoder was also near-neutral on this data (171.7 → 171.1 mm). With 8,000 synthetic samples and a task this ambiguous, both deterministic models appear to saturate, so that comparison is not evidence that graph structure does not help — it is evidence this sample size cannot resolve the difference.

```bash
python uncertainty.py --ckpt runs/ddpm.pt --n 100 --k 16
```

The demo sample's worst joints were the right wrist (648 mm) and right elbow (509 mm). Error accumulates along the kinematic chain: the further a joint is from the root, the more upstream mistakes compound, and the wrists are the most likely to be occluded in the input.

## Quickstart

```bash
git clone https://github.com/divyam2003/diffusion-pose-reconstruction
cd diffusion-pose-reconstruction
pip install -r requirements.txt

# train the three variants (CPU is fine)
python train.py --model mlp  --steps 1500
python train.py --model gcn  --steps 1500
python train.py --model ddpm --steps 3000

# compare
python evaluate.py --ckpt runs/mlp.pt --ckpt runs/gcn.pt --ckpt runs/ddpm.pt --ddim-steps 100
python evaluate.py --ckpt runs/ddpm.pt --ddim-steps 50 --samples 8   # sample mean

# single sample, writes demo_pose.png
python demo.py --ckpt runs/ddpm.pt --sample 3
```

Optional: write a dataset to disk instead of generating it in memory.

```bash
python data/synthetic.py --n 9000 --out data/sample.npz
python train.py --model ddpm --data data/sample.npz
```

## Layout

```
configs/default.json   experiment settings (JSON, no extra dependency)
data/synthetic.py      skeleton definition + synthetic pose generator
data/dataset.py        loading and train/val split
models/gcn.py          GCN / GIN layers, adjacency construction
models/lifter.py       MLP baseline and GCN regression baseline
models/diffusion.py    noise schedule, loss, ancestral + DDIM samplers
models/denoiser.py     conditioned graph denoiser + model factory
metrics.py             MPJPE, p-MPJPE, PCK
train.py               training loop
evaluate.py            metric table over checkpoints
demo.py                one sample, side-by-side figure
uncertainty.py         does sample spread track actual error?
tests/test_metrics.py  Procrustes sanity checks
```

## Two implementation details worth knowing

1. **The noise schedule must destroy the signal.** The first version used 100 diffusion steps with `beta_end=0.02`, which leaves 37% of the original signal in `x_T`, so sampling starts from a distribution the model never saw. It has to reach near-zero (this repo uses 1000 steps, `abar_T ≈ 4.5e-5`).
2. **Sample the mean when the metric is a mean.** Ancestral DDPM sampling injected enough variance to roughly double MPJPE. Deterministic DDIM sampling (`eta=0`) is what `evaluate.py` uses by default.

## Using it on a real dataset

The synthetic generator exists so the repo runs with one command and no downloads. To train on Human3.6M or MPI-INF-3DHP, replace `data/dataset.py` with a loader that yields the same three tensors:

- `k2d` — `(N, 17, 2)`, root-relative 2D keypoints in units of torso length
- `k3d` — `(N, 17, 3)`, root-relative 3D joints in the same units
- `vis` — `(N, 17)`, 0/1 visibility

Nothing else in the pipeline assumes where the data came from.

## What I would do next

- Temporal model over a window of frames instead of per-frame lifting.
- Condition on 2D heatmaps rather than detected keypoints, so detector confidence is usable.
- Report uncertainty calibration by sampling k poses and comparing the spread against actual error.
- DDIM sampling to cut the 100 reverse steps down to ~20.

## Notes

Sample data is synthetic. Nothing in this repository is derived from an employer project, mission data, or any non-public source.
