"""CPU/CUDA engineering checks. The preflight outputs no scientific results."""
import argparse
from pathlib import Path
import tempfile
import time
import traceback

import torch

from evie_m import EvieM
from pde_campaign.benchmarks.manufactured import Manufactured
from pde_campaign.benchmarks.verify import check_core
from pde_campaign.execution.io import append, json_file, rows
from pde_campaign.execution.training import Run


def canonical(device, dtype, k):
    torch.manual_seed(71)
    p = torch.nn.Parameter(torch.randn(1024, dtype=dtype, device=device))
    q = torch.nn.Parameter(p.detach().clone())
    weights = [1/k] * k
    test = EvieM([p], weights)
    adam = torch.optim.Adam([q], lr=.003)
    a = torch.randn(13, k, len(p), dtype=dtype, device=device)
    b = torch.randn_like(a)
    for i in range(9):
        test.step(a[i], b[i], enabled=False)
        q.grad = test.pi @ ((a[i] + b[i]) / 2)
        adam.step()
    tol = 2e-6 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(p, q, atol=tol, rtol=tol)
    initial = test.state_dict()
    r = torch.nn.Parameter(p.detach().clone())
    replay = EvieM([r], weights)
    replay.load_state_dict(initial)
    for i in range(9, len(a)):
        info = test.step(a[i], b[i])
        replay.step(a[i], b[i])
        assert info["ratio"] <= 1.000001
        anchor = max(1., max(abs(v) for v in info["sample_progress_anchor"]))
        assert info["sample_progress_error"] <= anchor * tol * 5, info
    torch.testing.assert_close(p, r, atol=tol, rtol=tol)


def defaults(case, method="Evie-M", k=2, dtype="float32"):
    return dict(case=case, method=method, dtype=dtype, lr=.003, preference=[1/k] * k, width=100, depth=5,
                batch=2048, seed=1201, stage="tune", evaluation_batch=256)


def run(device, pinnacle_root, output, case_specs, iterations):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA worker has no CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(device=device, torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0) if device == "cuda" else None, canonical=[], checks=[])
    for dtype in (torch.float32, torch.float64):
        for k in (2, 3):
            canonical(device, dtype, k)
            result["canonical"].append([str(dtype), k])
    for name in ("manufactured_poisson/3", "forced_burgers/0.001", "forced_burgers/0.01", "forced_burgers/0.1"):
        problem = Manufactured(name)
        rng = torch.Generator(device="cpu").manual_seed(43)
        points = problem.sample(24, rng, torch.zeros((), dtype=torch.float64, device=device))
        assert all(float(v.detach().abs().max()) < 1e-9 for v in problem.residuals(problem.exact, points)), name
    for case, k, method, dtype in case_specs:
        check = dict(case=case, objectives=k, method=method, dtype=dtype)
        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                job = defaults(case, method, k, dtype)
                continuous = Run(job, root / "continuous", device, pinnacle_root)
                partial = Run(job, root / "resumed", device, pinnacle_root)
                if hasattr(continuous.problem, "case"):
                    check_core(continuous.problem)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                for _ in range(9):
                    continuous.update()
                    partial.update()
                partial.checkpoint()
                resumed = Run(job, root / "resumed", device, pinnacle_root)
                assert resumed.restore()
                for _ in range(iterations):
                    continuous.update()
                    resumed.update()
                tol = 0 if device == "cpu" else 2e-6
                for left, right in zip(continuous.params, resumed.params):
                    torch.testing.assert_close(left, right, atol=tol, rtol=tol)
                expected_calls = 2*k*(9 + iterations)
                assert continuous.calls == resumed.calls == expected_calls
                first = rows(root / "continuous" / "steps.jsonl")
                replay = rows(root / "resumed" / "steps.jsonl")
                assert [a["examples"] for a in first] == [a["examples"] for a in replay]
                assert torch.allclose(torch.tensor([a["losses"] for a in first]),
                                      torch.tensor([a["losses"] for a in replay]), atol=tol, rtol=tol)
                evaluation = continuous.evaluate(scientific=False)
                last = first[8:]
                check.update(status="passed", step_seconds=(last[-1]["train_seconds"] - first[7]["train_seconds"])/len(last),
                             optimizer_seconds=sum(r["optimizer_seconds"] for r in last)/len(last),
                             evaluation_seconds=evaluation["evaluation_seconds"], examples_per_update=first[0]["examples"],
                             max_memory=torch.cuda.max_memory_allocated() if device == "cuda" else None)
        except Exception as exc:
            check.update(status="failed", reason=str(exc), traceback=traceback.format_exc())
        append(output / "checks.jsonl", check)
        result["checks"].append(check)
        print(check["case"], check["objectives"], check["method"], check["status"], check.get("step_seconds", check.get("reason")), flush=True)
    json_file(output / "preflight.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--pinnacle", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--suite", choices=("core", "manufactured"), default="core")
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    from pde_campaign.benchmarks.pinnacle import CORE
    if args.suite == "core":
        pairs = [(case, 2, "Evie-M", "float32") for case in CORE]
        pairs += [(case, 3, "Evie-M", "float32") for case in ("Heat2D_Multiscale", "Burgers1D")]
        pairs += [("Poisson2D_Classic", 2, method, "float32") for method in ("Adam", "EPO", "ConFIG", "SOAP", "MultiAdam", "ReLoBRaLo", "CAGrad")]
    else:
        pairs = [("forced_burgers/0.01", k, "Evie-M", dt) for k in (2, 3) for dt in ("float32", "float64")]
    if args.case:
        pairs = [pair for pair in pairs if pair[0] in args.case]
    results = run(args.device, args.pinnacle, args.output, pairs, args.iterations)
    if any(row["status"] != "passed" for row in results["checks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
