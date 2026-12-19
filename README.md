# EVIE-M: Covariance-Aware, Objective-Progress-Preserving Optimization

EVIE-M adjusts Adam's parameter update for multi-objective learning. It uses gradient sampling covariance to choose a bounded coordinate gate while preserving the current sampled first-order progress of every objective relative to the Adam update.

This repository contains the optimizer package and the experiment code for multi-objective physics-informed neural networks (PINNs). EVIE-M uses the **projected Adam output variant**, applying its covariance gate to the Adam anchor direction.

**Package:** [evie-m-optim 0.1.0](https://pypi.org/project/evie-m-optim/0.1.0/) · **Author:** Anonymous

## Overview

A PINN shares its parameters across several physical objectives, such as the PDE residual, boundary conditions, and initial conditions. When the parameter dimension is much larger than the number of objectives, many update directions have the same first-order effect on those objectives.

EVIE-M uses this freedom to modify an Adam update. Two independently sampled gradient replicas provide both a preference-weighted gradient and a diagonal estimate of its sampling covariance. A projection selects a coordinate adjustment using the lagged covariance estimate, subject to preserving each objective's sampled first-order progress. The projection and distortion penalty use Adam's preconditioned geometry.

## Key Features

- Standard Adam moment updates from preference-weighted objective gradients.
- Two independent gradient replicas evaluated at the same model parameters.
- A lagged diagonal covariance estimate from the replica difference.
- An equality-constrained quadratic projection that preserves sampled objective progress.
- A bounded coordinate gate, warmup, and numerical fallback to the Adam anchor.
- Checkpoint continuation with model, optimizer, sampling state, and work counters.
- Scoped PDE experiment manifests with fixed scientific configurations and pinned public inputs.

## Method

Let `A` and `B` be independent objective-gradient matrices with shape `(K, d)`. Each row is the **unweighted gradient of one objective**. EVIE-M normalizes a positive preference vector `pi` and computes

```text
G = (A + B) / 2
weighted_gradient = pi @ G
anchor = bias_corrected_adam_momentum / (sqrt(bias_corrected_second_moment) + eps)
```

The Adam moments are updated from `weighted_gradient`. The covariance state tracks an exponential moving average of

```text
(pi @ (A - B))² / 4
```

The gate uses the covariance state from preceding iterations, with bias correction. In Adam's preconditioned coordinates, it minimizes a normalized diagonal covariance score plus a distortion penalty and a small ridge term, subject to linear objective-progress constraints. An SVD projection computes the equality-constrained adjustment. Uniform shrinkage bounds the gate without changing feasibility.

For gate `x` and direction `direction = x * anchor`, the defining constraint is

```text
G @ direction = G @ anchor
```

The parameters are updated by `theta -= lr * direction`. With the defaults, the first eight updates use the identity gate and subsequent gate coefficients lie in `[0.75, 1.25]`. Failed numerical checks also use the identity gate.

The preservation property concerns **sampled first-order inner products**, within numerical precision. It does not imply that every loss decreases or that the update achieves population descent or Pareto optimality. The covariance score is a surrogate used to select the gate; its reduction alone does not establish reduced stochastic update noise.

## Repository Structure

```text
evie-m-optim/
├── README.md
├── pyproject.toml                   # Installable package, version 0.1.0
├── src/evie_m_optim/                # Published optimizer and gate source
├── tests/                          # Optimizer correctness and resume checks
├── evie_m.py                       # Experiment import adapter
├── revision/current_projected/     # Experiment optimizer implementation
├── pde_campaign/
│   ├── benchmarks/                 # PDE adapters and engineering checks
│   ├── optimizers/                 # Comparison methods and vendor notices
│   ├── execution/                  # Training, checkpoints, audits, workers
│   └── analysis/                   # Analysis and reporting code
├── manifests/                      # Selected configurations and execution shards
├── notebooks/run_one_shard.ipynb    # Notebook entry point
├── tools/                          # Input fetching and integrity checks
├── run.py
├── requirements.txt
├── data-lock.json                  # Public input versions and checksums
├── SCOPE.json                      # Experiment scope
├── PROVENANCE.json                 # Scientific source hashes
├── THIRD_PARTY_NOTICES.md
└── LICENSES/
```

The package and experiment entry points implement the same projected Adam algorithm.

## Installation

Install the published optimizer:

```bash
python -m pip install evie-m-optim==0.1.0
```

Or install this source checkout:

```bash
python -m pip install -e .
```

The optimizer package requires Python 3.9+ and PyTorch 1.13+. For the experiment harness, use Python 3.10+ and install the additional dependencies:

```bash
python -m pip install -r requirements.txt
```

## Quick Start

```python
import torch
from evie_m_optim import EvieM

model = torch.nn.Linear(2, 1).double()
params = list(model.parameters())
optimizer = EvieM(params, preference=[0.5, 0.5], lr=0.003)


def gradient_replica():
    inputs = torch.randn(32, 2, dtype=torch.float64)
    prediction = model(inputs)
    rows = []
    for target in (inputs[:, :1], inputs[:, 1:2]):
        loss = (prediction - target).square().mean()
        gradients = torch.autograd.grad(loss, params, retain_graph=True)
        rows.append(torch.cat([g.reshape(-1) for g in gradients]))
    return torch.stack(rows)


for step in range(20):
    A = gradient_replica()
    B = gradient_replica()
    diagnostics = optimizer.step(A, B)
```

Replace the synthetic objectives with the objectives of your model. Both replicas must use independent sampling at the same parameters. The matrices and parameters must share a device and floating-point dtype. Preference weights are applied inside EVIE-M.

The API consumes explicit gradient matrices. It does not read `.grad` buffers or subclass `torch.optim.Optimizer`.

## Configuration

```python
EvieM(
    params,
    preference=[0.5, 0.5],
    lr=0.003,
    beta1=0.9,
    beta2=0.999,
    cov_beta=0.9,
    eps=1e-8,
    lam=0.2,
    cap=0.25,
    warmup=8,
)
```

`lam` controls the distortion penalty, `cap` bounds the deviation of the gate from one, and `cov_beta` controls covariance averaging. `step(A, B, enabled=False)` applies the Adam anchor while continuing to maintain the covariance estimate.

Use `state_dict()` and `load_state_dict()` for optimizer state; save the model state separately. The experiment harness also preserves the random sampling streams and configuration checks needed for continuation.

## Experimental Setup

The experiment scope covers preference-based PINN optimization with two and three physical objectives. The included PDE adapters cover Burgers, Poisson, heat, wave, Gray–Scott, Kuramoto–Sivashinsky, and Navier–Stokes back-step problems.

The selected configurations include EVIE-M, Adam, and EPO comparisons, along with specialist comparisons using CAGrad, ReLoBRaLo, MultiAdam, SOAP, and a PDE-aware method. The evaluation code covers preference trade-offs and investigations of gate parameters, task scaling, collocation sampling, batch protocols, and precision protocols. Exact settings are defined by the manifests.

`manifests/selected-science.jsonl` defines the experimental configurations and development trials. The protocol separates development selection, screening, and independent evaluation. Per-experiment objectives, preferences, seeds, model settings, and optimizer settings are specified in these configuration files.

### Run a Shard

```bash
python tools/verify.py
python tools/fetch_inputs.py --manifest manifests/shard-001.jsonl
python run.py --shard shard-001 --device cuda --seconds 37800
```

Choose a shard from `manifests/shards.json`; use `--device cpu` for a CPU execution. The input-fetching tool retrieves the pinned public PINNacle source and the reference files required by that shard, verifying their checksums. Downloaded dependencies and generated artifacts are ignored by Git.

### Resume a Shard

```bash
python run.py --shard shard-001 --device cuda --seconds 37800 \
  --resume artifacts/shard-001-results.zip
```

Use an archive produced by the same shard with its checksum sidecar. Restoration validates the manifest, checkpoint hashes, and configuration. Resume on the same CPU/CUDA device type.

## Validation

```bash
python -m pip install pytest
python -m pytest -q
python tools/verify.py
```

These engineering checks cover agreement with ungated Adam, sampled first-order progress preservation, optimizer state replay, manifest integrity, and checkpoint continuation on a small manufactured problem. They do not measure benchmark performance.

## License and Attribution

The optimizer package is MIT licensed, with author and copyright holder **Anonymous**. See `LICENSE`. The experimental code retains its existing licensing scope as described in `THIRD_PARTY_NOTICES.md`; third-party licenses and upstream attribution are preserved in `LICENSES/` and the comparator vendor directory.
