"""Independent held-state next-update covariance and common-reference progress."""
import numpy as np
import torch

from evie_m import EvieM
from pde_campaign.execution.io import append, atomic


def covariance_audit(run, draws):
    if draws < 128:
        raise ValueError("Scientific covariance audits require at least 128 pairs per split")
    optimizer = run.method.optimizer
    if not isinstance(optimizer, EvieM) or run.job["method"] != "Evie-M":
        return
    path = run.root / f"audit-{run.step}.npz"
    if path.exists():
        return
    job = run.job
    state = optimizer.state_dict()
    base_seed = job["seed"] * 702139 + run.step * 5
    rngs = [torch.Generator(device="cpu").manual_seed(base_seed + i) for i in range(4)]
    reference = []
    gradients = []
    directions = []
    scores = []
    theta = torch.cat([parameter.detach().flatten() for parameter in run.params])
    trial = torch.nn.Parameter(theta.clone())
    shadow = EvieM([trial], job["preference"], **optimizer.cfg)
    calls = examples = coordinate_calls = 0
    for split in (0, 1):
        for _ in range(draws):
            a, _, _, n_a, _, c_a = run.gradient(run.batch(rngs[2 * split]))
            b, _, _, n_b, _, c_b = run.gradient(run.batch(rngs[2 * split + 1]))
            calls += len(a) + len(b)
            coordinate_calls += c_a + c_b
            examples += n_a + n_b
            if split == 0:
                reference.append(torch.stack([a, b]).cpu().numpy())
                continue
            both = []
            for active in (False, True):
                shadow.load_state_dict(state)
                with torch.no_grad():
                    trial.copy_(theta)
                info = shadow.step(a, b, enabled=active)
                both.append((trial.detach() - theta).cpu().numpy())
            directions.append(both)
            gradients.append(torch.stack([a, b]).cpu().numpy())
            scores.append([info["ratio"], info["sample_progress_error"]])

    raw = np.asarray(directions)
    ref = np.mean(reference, axis=(0, 1), dtype=np.float64)
    # Canonical update is -lr*d. Reverse sign for progress conventions.
    progress = -np.einsum("nmd,kd->nmk", raw, ref)
    p = progress.mean(0)
    var = raw.var(axis=0, ddof=1, dtype=np.float64)
    trace = var.sum(1)
    noise = float(trace[1] / trace[0]) if trace[0] > 0 else None
    centered = raw.astype(np.float64) - raw.mean(axis=0, dtype=np.float64)
    # O(n*d) covariance representation, Cov = centered.T @ centered/(n-1).
    # Paired bootstrap of trace ratio by Gram matrix, without storing a dense d-by-d covariance.
    vectors = centered.transpose(1, 0, 2)
    gram = vectors @ vectors.transpose(0, 2, 1)
    indices = np.random.default_rng(base_seed).multinomial(draws, [1/draws] * draws, size=300)
    boot = (indices @ np.diagonal(gram, axis1=1, axis2=2).T -
            np.einsum("bn,mnl,bl->bm", indices, gram, indices) / draws)
    good = boot[:, 0] > 0
    progress_delta = progress[:, 1] - progress[:, 0]
    progress_mcse = progress_delta.std(axis=0, ddof=1) / np.sqrt(draws)
    interval = np.quantile(boot[good, 1] / boot[good, 0], [.025, .975]).tolist() if good.any() else None

    def write(temp):
        with temp.open("wb") as out:
            np.savez_compressed(out, reference_pairs=reference, evaluation_pairs=gradients,
                                actual_updates=raw, diagonal_covariances=var,
                                estimated_scores=scores, reference_progress=progress)
    atomic(path, write)
    append(run.root / "audit.jsonl", dict(
        step=run.step, artifact=path.name, reference_draws=draws, evaluation_draws=draws,
        gradient_calls=calls, examples=examples, coordinate_derivative_calls=coordinate_calls, actual_covariance_trace=trace.tolist(),
        actual_noise_ratio=noise, ratio_ci_95=interval,
        progress_anchor=p[0].tolist(), progress_gated=p[1].tolist(),
        paired_progress_delta=(p[1] - p[0]).tolist(), progress_mcse_conditional_reference=progress_mcse.tolist(),
        nonpositive_progress=[bool(a <= 0 or b <= 0) for a, b in zip(*p)],
        progress_normalized_noise=[noise * (a/b)**2 if noise is not None and a > 0 and b > 0 else None
                                   for a, b in zip(*p)],
        max_empirical_progress_error=float(np.max(np.asarray(scores)[:, 1]))))
