"""Idempotent raw-point export, development-locked Pareto tables, and figures."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from pde_campaign.analysis.inference import attainment, evaluation_fronts, paired_outcomes, spread
from pde_campaign.analysis.pareto import distances, nondominated, normalized_hv, self_test
from pde_campaign.analysis.resources import matched_resource
from pde_campaign.execution.io import encode, rows
from pde_campaign.execution.training import write_csv


def read_evaluation(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        result = []
        for row in csv.DictReader(stream):
            result.append({key: json.loads(value) if value else None for key, value in row.items()})
    return result


def report(manifest, roots, output, figures=False):
    self_test()
    output.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for job in rows(manifest):
        rid = job["run_id"]
        if rid in jobs and jobs[rid] != job:
            raise ValueError(f"Conflicting job specification {rid}")
        jobs[rid] = job
    points = {}
    status = defaultdict(list)
    audits = {}
    for root in roots:
        for event in rows(root / "status.jsonl"):
            if event.get("run_id") in jobs:
                status[event["run_id"]].append(event)
        for path in (root / "runs").glob("*/eval.csv"):
            rid = path.parent.name
            if rid not in jobs:
                continue
            for row in read_evaluation(path):
                key = (rid, row["step"])
                previous = points.get(key)
                if previous and any(previous.get(k) != row.get(k) for k in ("objectives", "relative_l2", "gradient_calls")):
                    raise ValueError(f"Conflicting scientific point {key}")
                if previous is None or row["train_seconds"] < previous["train_seconds"]:
                    points[key] = row
            for row in rows(path.parent / "audit.jsonl"):
                key = (rid, row["step"])
                if key in audits and audits[key] != row:
                    raise ValueError(f"Conflicting audit point {key}")
                audits[key] = row
    inventory = []
    for rid, job in jobs.items():
        events = status[rid]
        current = max(events, key=lambda row: (row["status"] == "completed", row["timestamp"]), default={})
        expected = set(step for step in job.get("milestones", []) if step <= job["steps"]) | {job["steps"]}
        observed = {step for run, step in points if run == rid}
        inventory.append(dict(run_id=rid, method=job["method"], case=job["case"], stage=job["stage"],
                              status=current.get("status", "blocked" if job.get("stop_reason") else "planned"),
                              reason=current.get("reason", job.get("stop_reason")),
                              missing_milestones=sorted(expected - observed)))
    write_csv(output / "completeness.csv", inventory)
    raw = []
    for (rid, step), metrics in sorted(points.items()):
        job = jobs[rid]
        item = dict(run_id=rid, method=job["method"], case=job["case"], tier=job["tier"], seed=job["seed"],
                    stage=job["stage"], k=len(job["preference"]), preference=job["preference"], **metrics)
        item.update({f"objective_{i+1}": v for i, v in enumerate(metrics["objectives"])})
        raw.append(item)
    write_csv(output / "all-points.csv", raw)
    write_csv(output / "all-audits.csv", [dict(run_id=rid, **row) for (rid, _), row in sorted(audits.items())])

    design = defaultdict(list)
    for item in raw:
        if item["stage"] == "tune" and item["method"] == "Adam" and item["tier"] in {
            "core-k2", "core-k3", "breadth", "manufactured", "operator", "measured"
        }:
            design[item["case"], item["k"]].append(item)
    references = {}
    tolerances = {}
    for key, records in design.items():
        initial = [r["objectives"] for r in records if r["step"] == 0]
        final = [r for r in records if r["step"] == 200]
        if initial and final:
            references[key] = np.maximum(np.median(initial, axis=0), np.finfo(float).eps)
            tolerances[key] = np.median([r["objectives"][1:] for r in final], axis=0)
    write_csv(output / "development-references.csv", [
        dict(case=case, objectives=k, reference=ref.tolist(), constraint_tolerances=tolerances[case, k].tolist())
        for (case, k), ref in references.items()
    ])

    families = defaultdict(lambda: defaultdict(list))
    for item in raw:
        if item["stage"] == "tune":
            continue
        if item["tier"] in {"core-k2", "core-k3", "breadth", "manufactured", "operator", "measured"}:
            families[item["case"], item["tier"], item["k"], item["step"], item["seed"]][item["method"]].append(item)
    fronts = []
    pairwise = []
    utility = []
    for (case, tier, k, step, seed), methods in sorted(families.items()):
        ref = references.get((case, k))
        capable = {method: items for method, items in methods.items() if method in {"Evie-M", "Adam", "EPO"}}
        for method, items in methods.items():
            tolerance = tolerances.get((case, k))
            feasible = [r["relative_l2"] for r in items if r["relative_l2"] is not None and tolerance is not None
                        and (np.asarray(r["objectives"][1:]) <= tolerance).all()]
            utility.append(dict(case=case, tier=tier, seed=seed, step=step, method=method,
                                feasible_count=len(feasible) if tolerance is not None else None,
                                best_feasible_relative_l2=min(feasible, default=None)))
        if ref is None or not capable:
            continue
        front = {method: nondominated([r["objectives"] for r in items]) / ref for method, items in capable.items()}
        pooled = nondominated(np.vstack(list(front.values())))
        for method, items in capable.items():
            p = front[method]
            hv = normalized_hv(p, [1.]*k)
            expected = [job for job in jobs.values() if job["stage"] != "tune" and job["case"] == case and
                        job["method"] == method and job["tier"] == tier and job["seed"] == seed
                        and len(job["preference"]) == k and step <= job["steps"]]
            spacing, extent = spread(p)
            fronts.append(dict(case=case, tier=tier, seed=seed, step=step, method=method, k=k,
                               observed=len(items), expected=len(expected), complete=len(items) == len(expected),
                               nondominated=len(p), hv=hv, hv_deficit=1-hv,
                               hv_half_reference=normalized_hv(p, [.5]*k), hv_double_reference=normalized_hv(p, [2.]*k),
                               out_of_reference=sum(any(np.asarray(r["objectives"]) >= ref) for r in items),
                               igd_plus=distances(p, pooled)["igd_plus"], spacing=spacing, spread=extent,
                               normalized_front=p.tolist()))
            for other, other_points in front.items():
                if method != other:
                    pairwise.append(dict(case=case, tier=tier, seed=seed, step=step,
                                         method=method, comparator=other, **distances(p, other_points)))
    write_csv(output / "seed-fronts.csv", fronts)
    write_csv(output / "pareto-pairwise.csv", pairwise)
    write_csv(output / "feasible-utility.csv", utility)
    write_csv(output / "paired-deficit.csv", paired_outcomes(fronts))
    write_csv(output / "attainment.csv", attainment(fronts))
    write_csv(output / "physical-evaluation-fronts.csv", evaluation_fronts(raw))
    matched = matched_resource(raw, references, jobs.values())
    write_csv(output / "matched-resource-fronts.csv", matched)

    table = {}
    for item in inventory:
        method = item["method"]
        entry = table.setdefault(method, dict(optimizer=method))
        column = f"{item['stage']}_{item['status']}"
        entry[column] = entry.get(column, 0) + 1
    by_cell = defaultdict(list)
    for row in raw:
        job = jobs[row["run_id"]]
        if row["stage"] != "tune" and row["step"] == job["steps"]:
            by_cell[row["case"], row["tier"], row["method"]].append(row)
    for (case, tier, method), records in sorted(by_cell.items()):
        for metric in ("relative_l2", "rmse", "mae", "linf", "gradient_calls", "examples", "train_seconds",
                       "objective_1", "objective_2", "objective_3"):
            values = [r[metric] for r in records if r.get(metric) is not None]
            if values:
                table[method][f"{case}/{tier}/{metric}_mean"] = float(np.mean(values))
        complete = [r["hv"] for r in fronts if r["method"] == method and r["case"] == case
                    and r["tier"] == tier and r["step"] == records[0]["step"] and r["complete"]]
        if complete:
            table[method][f"{case}/{tier}/seed_hv_mean"] = float(np.mean(complete))
    write_csv(output / "optimizer-comparison.csv", list(table.values()))
    if figures and raw:
        plot(output, raw, fronts, matched)
    return inventory


def plot(output, raw, fronts, matched):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    series = defaultdict(list)
    for row in matched:
        if row["complete"]:
            series[row["case"], row["tier"], row["resource"]].append(row)
    for (case, tier, resource), records in series.items():
        figure, axis = plt.subplots(figsize=(5.4, 3.5), layout="constrained")
        for method in sorted({r["method"] for r in records}):
            subset = [r for r in records if r["method"] == method]
            budgets = sorted({r["budget"] for r in subset})
            means = [np.mean([1-r["hv"] for r in subset if r["budget"] == budget]) for budget in budgets]
            axis.plot(budgets, means, marker="o", ms=3, label=method)
            axis.scatter([r["budget"] for r in subset], [1-r["hv"] for r in subset], s=7, alpha=.3)
        axis.set(xscale="log", xlabel=resource.replace("_", " "), ylabel="Hypervolume deficit", title=case)
        axis.legend(fontsize=7)
        name = f"{case.replace('/', '-')}-{tier}-{resource}"
        for suffix in ("pdf", "svg", "png"):
            figure.savefig(output / f"{name}.{suffix}", dpi=240)
        plt.close(figure)
    by_case = defaultdict(list)
    for row in raw:
        if row["stage"] != "tune" and row["tier"] in {"core-k2", "core-k3", "manufactured", "breadth"}:
            by_case[row["case"], row["tier"], row["k"]].append(row)
    for (case, tier, k), records in by_case.items():
        prefix = case.replace("/", "-") + "-" + tier
        step = max(r["step"] for r in records)
        figure = plt.figure(figsize=(5.4, 3.8), layout="constrained")
        axis = figure.add_subplot(projection="3d" if k == 3 else None)
        for method in sorted({r["method"] for r in records}):
            points = np.asarray([r["objectives"] for r in records if r["method"] == method and r["step"] == step])
            if len(points):
                axis.scatter(*points.T, label=method, s=14, alpha=.65)
        axis.set(xlabel="Objective 1", ylabel="Objective 2", title=f"{case} at update {step}")
        if k == 3:
            axis.set_zlabel("Objective 3")
        axis.legend(loc="best", fontsize=7)
        for suffix in ("pdf", "svg", "png"):
            figure.savefig(output / f"{prefix}-points.{suffix}", dpi=240)
        plt.close(figure)
        figure, axis = plt.subplots(figsize=(5.4, 3.5), layout="constrained")
        for method in sorted({r["method"] for r in records}):
            subset = [r for r in records if r["method"] == method and r["relative_l2"] is not None and r["step"] == step]
            if subset:
                axis.scatter([r["objectives"][0] for r in subset], [r["relative_l2"] for r in subset],
                             label=method, s=14, alpha=.65)
        axis.set(xlabel="Residual objective", ylabel="Relative physical L2 error", title=f"{case} at update {step}")
        if axis.has_data():
            axis.legend(fontsize=7)
        for suffix in ("pdf", "svg", "png"):
            figure.savefig(output / f"{prefix}-physical.{suffix}", dpi=240)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("workers", nargs="+", type=Path)
    args = parser.parse_args()
    report(args.manifest, args.workers, args.output, figures=True)


if __name__ == "__main__":
    main()
