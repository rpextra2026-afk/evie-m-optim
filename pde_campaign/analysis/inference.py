"""Descriptive paired seed statistics, attainment and comparisons at common budgets."""
from collections import defaultdict

import numpy as np

from pde_campaign.analysis.pareto import nondominated


def spread(front):
    points = np.asarray(front)
    if len(points) < 2:
        return None, None
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min(1).std(ddof=1)), float(np.linalg.norm(np.ptp(points, axis=0)))


def attainment(fronts):
    groups = defaultdict(list)
    for row in fronts:
        if row["k"] == 2 and row["complete"]:
            key = (row["case"], row["tier"], row["step"], row["method"])
            groups[key].append(np.asarray(row["normalized_front"]))
    output = []
    for (case, tier, step, method), seeds in groups.items():
        for x in np.linspace(0, 2, 201):
            y = [float(p[p[:, 0] <= x, 1].min()) if (p[:, 0] <= x).any() else np.inf for p in seeds]
            for fraction in (.25, .5, .75):
                order = np.sort(y)
                boundary = order[max(0, int(np.ceil(len(order)*fraction)) - 1)]
                output.append(dict(case=case, tier=tier, method=method, step=step, seed_count=len(seeds),
                                   attainment=fraction, x=float(x), y=float(boundary) if np.isfinite(boundary) else None))
    return output


def paired_outcomes(fronts):
    groups = defaultdict(dict)
    for row in fronts:
        if row["complete"]:
            key = (row["case"], row["tier"], row["step"], row["method"])
            groups[key][row["seed"]] = row["hv_deficit"]
    rows = []
    for (case, tier, step, method), treatment in groups.items():
        if method != "Evie-M":
            continue
        for comparator in ("Adam", "EPO"):
            control = groups.get((case, tier, step, comparator), {})
            common = sorted(treatment.keys() & control.keys())
            effects = np.array([control[seed] - treatment[seed] for seed in common])
            if not len(effects):
                continue
            samples = np.random.default_rng(17529).choice(effects, size=(2000, len(effects)), replace=True)
            interval = np.quantile(samples.mean(1), [.025, .975]).tolist() if len(effects) >= 3 else None
            relative = [float((control[s] - treatment[s])/control[s]) if control[s] > 0 else None for s in common]
            rows.append(dict(case=case, tier=tier, step=step, method=method, comparator=comparator,
                             seeds=common, paired_absolute_deficit_reduction=effects.tolist(),
                             paired_relative_deficit_reduction=relative, wins=int((effects > 0).sum()),
                             mean=float(effects.mean()), median=float(np.median(effects)), descriptive_ci_95=interval,
                             standardized_paired_effect=float(effects.mean()/effects.std(ddof=1))
                             if len(effects) > 1 and effects.std(ddof=1) > 0 else None))
    return rows


def evaluation_fronts(raw):
    groups = defaultdict(list)
    for row in raw:
        if row["stage"] != "tune" and row["relative_l2"] is not None:
            groups[row["case"], row["tier"], row["method"], row["seed"], row["step"]].append(row)
    result = []
    for (case, tier, method, seed, step), points in groups.items():
        keys = {name for row in points for name in row["raw_losses"]}
        for key in sorted(keys):
            coordinates = [[row["raw_losses"][key], row["relative_l2"]] for row in points]
            front = nondominated(coordinates)
            result.append(dict(case=case, tier=tier, method=method, seed=seed, step=step,
                               physical_metric="relative_l2", constraint=key, front=front.tolist()))
    return result
