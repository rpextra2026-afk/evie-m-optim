"""Matched-resource fronts use complete preference sweeps available at each budget."""
from collections import Counter, defaultdict

from pde_campaign.analysis.pareto import normalized_hv


def matched_resource(raw, references, jobs):
    design = Counter((job["case"], job["tier"], len(job["preference"]), job["method"], job["seed"])
                     for job in jobs if job["stage"] != "tune" and not job.get("stop_reason"))
    groups = defaultdict(lambda: defaultdict(list))
    for row in raw:
        if row["stage"] == "tune" or row["method"] not in {"Evie-M", "Adam", "EPO"} or row["tier"] not in {
            "core-k2", "core-k3", "breadth", "manufactured"
        }:
            continue
        key = (row["case"], row["tier"], row["k"], row["method"], row["seed"])
        groups[key][row["run_id"]].append(row)
    plans = {
        "gradient_calls": (800, 2000, 4000, 10000, 40000, 80000),
        "examples": (409600, 1024000, 2048000, 4096000, 10240000, 40960000),
        "train_seconds": (10, 30, 60, 120, 300, 600, 1200),
        "residual_examples": (100000, 500000, 1000000, 2000000, 10000000),
    }
    records = []
    for group, runs in groups.items():
        case, tier, k, method, seed = group
        reference = references.get((case, k))
        if reference is None:
            continue
        for work, budgets in plans.items():
            for budget in budgets:
                if not all(max(r[work] for r in points) >= budget for points in runs.values()):
                    continue
                observations = [max((r for r in points if r[work] <= budget), key=lambda x: x[work], default=None)
                                for points in runs.values()]
                observations = [r for r in observations if r is not None]
                if not observations:
                    continue
                records.append(dict(case=case, tier=tier, method=method, seed=seed, resource=work,
                                    budget=budget, steps=[r["step"] for r in observations],
                                    hv=normalized_hv([r["objectives"] for r in observations], reference),
                                    observed=len(observations), expected=design[group],
                                    complete=len(observations) == design[group]))
    return records
