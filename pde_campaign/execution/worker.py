"""Independent PDE worker with tune/evaluate/checkpoint recovery."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import torch

from pde_campaign.analysis.report import read_evaluation, report
from pde_campaign.execution.audit import covariance_audit
from pde_campaign.benchmarks.verify import check_core
from pde_campaign.execution.io import append, atomic, digest, identity, json_file, restore_zip, rows, zip_directory
from pde_campaign.execution.package import source_hash
from pde_campaign.execution.preflight import canonical
from pde_campaign.execution.training import Run


class Deferred(Exception):
    pass


def signed_manifest(path):
    if digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Manifest checksum mismatch")
    jobs = rows(path)
    for job in jobs:
        payload = dict(job)
        run_id = payload.pop("run_id")
        if identity(payload)[:24] != run_id:
            raise ValueError(f"Run ID checksum mismatch: {run_id}")
    actual_code = source_hash()
    if any(job["code_sha256"] != actual_code for job in jobs):
        raise ValueError("Manifest source hash does not match the worker source")
    return jobs


def verify_data(lock_path, pinnacle, jobs):
    lock = json.loads(lock_path.read_text())
    if identity(lock["sources"]) != next(iter(lock["cases"].values()))["source_sha256"]:
        raise ValueError("Corrupt PINNacle source inventory")
    for relative, expected in lock["sources"].items():
        if digest(pinnacle / relative) != expected:
            raise ValueError(f"PINNacle source hash mismatch: {relative}")
    unavailable = {}
    for job in jobs:
        case = job["case"]
        if case not in lock["cases"] or case in unavailable:
            continue
        record = dict(lock["cases"][case])
        sha = record.pop("sha256")
        if identity(record) != sha or sha != job["data_sha256"]:
            raise ValueError(f"Benchmark data lock mismatch: {case}")
        for relative, expected in record["reference_files"].items():
            path = pinnacle / relative
            if not path.is_file() or digest(path) != expected:
                unavailable[case] = f"Missing or invalid frozen reference: {relative}"
                break
    return unavailable


class Worker:
    def __init__(self, args):
        self.args = args
        self.start = time.monotonic()
        self.stop_at = self.start + min(args.seconds, int(10.5*3600))
        self.stop = False
        self.attempt = uuid.uuid4().hex[:12]
        self.output = args.output
        self.ledger = self.output / "status.jsonl"
        self.export_at = self.start + args.export_period
        self.jobs = signed_manifest(args.manifest)
        self.manifest_sha = digest(args.manifest)
        if args.resume:
            restore_zip(args.resume, self.output)
        self.output.mkdir(parents=True, exist_ok=True)
        inventory = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False)
        atomic(self.output / f"environment-{self.attempt}.txt", lambda p: p.write_text(inventory.stdout))
        previous = self.output / "manifest.sha256"
        if previous.exists() and previous.read_text().strip() != self.manifest_sha:
            raise ValueError("Resume bundle belongs to a different worker manifest")
        atomic(previous, lambda p: p.write_text(self.manifest_sha + "\n"))
        atomic(self.output / "manifest.jsonl", lambda p: p.write_bytes(args.manifest.read_bytes()))
        self.status = {r["run_id"]: r["status"] for r in rows(self.ledger) if r.get("run_id")}
        self.tune = defaultdict(list)
        for job in self.jobs:
            if job["stage"] == "tune":
                self.tune[job["tune_key"]].append(job)
            if job["run_id"] not in self.status:
                self.event(job, "planned")
        self.unavailable = verify_data(args.data_lock, args.pinnacle, self.jobs)
        self.verified = {}
        self.performance = {}
        self.selections = {}
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)
        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("highest")
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Accelerator selected but CUDA is unavailable")
            torch.backends.cuda.matmul.allow_tf32 = False

    def request_stop(self, *unused):
        self.stop = True

    def time_left(self):
        return self.stop_at - time.monotonic()

    def event(self, job, status, reason=None, step=None):
        rid = job["run_id"]
        self.status[rid] = status
        row = dict(run_id=rid, status=status, reason=reason, last_checkpoint=step, attempt=self.attempt,
                   timestamp=time.time(), worker_elapsed=time.monotonic() - self.start)
        append(self.ledger, row)
        if status not in {"planned", "deferred"}:
            print(f"{status:10} {job['case']} {job['method']} {rid} {step if step is not None else ''} {reason or ''}", flush=True)

    def preflight(self, job):
        # Include cost-sensitive settings in the cache key.
        signature = tuple(repr(job.get(key)) for key in
                          ("case", "method", "dtype", "batch", "width", "depth", "fourier",
                           "gate_sensitivity", "task_scale", "fixed_collocation")) + (str(len(job["preference"])),)
        if signature in self.verified:
            return self.verified[signature], self.performance.get(signature)
        probe_job = dict(job, seed=1201, stage="tune", lr=.001)
        reason = self.unavailable.get(job["case"])
        if reason:
            self.verified[signature] = reason
            return reason, None
        try:
            key = identity(signature)[:16]
            directory = self.output / "engineering" / self.attempt / key
            first = Run(probe_job, directory / "original", self.args.device, self.args.pinnacle)
            if hasattr(first.problem, "case"):
                check_core(first.problem)
            first.evaluate(scientific=False)
            for _ in range(9):
                first.update()
            first.checkpoint()
            second = Run(probe_job, directory / "original", self.args.device, self.args.pinnacle)
            second.restore()
            # Compare the next sample and gradient before updating either state.
            states = [rng.get_state() for rng in first.streams]
            first_probe = first.gradient(first.batch(first.streams[0]))[0]
            second_probe = second.gradient(second.batch(second.streams[0]))[0]
            tol = 0 if self.args.device == "cpu" else 2e-6
            torch.testing.assert_close(first_probe, second_probe, atol=tol, rtol=tol)
            for run in (first, second):
                for stream, state in zip(run.streams, states):
                    stream.set_state(state)
            # Avoid double-writing to the replay ledger.
            second.root = directory / "replay"
            second.root.mkdir()
            before = first.elapsed
            for _ in range(3):
                first.update()
                second.update()
            for p, q in zip(first.params, second.params):
                torch.testing.assert_close(p, q, atol=tol, rtol=tol)
            self.performance[signature] = (first.elapsed - before) / 3
        except Exception as failure:
            reason = f"Engineering preflight failed: {failure}"
            append(self.output / "engineering-errors.jsonl", {"signature": signature, "traceback": traceback.format_exc()})
        self.verified[signature] = reason
        append(self.output / "engineering.jsonl", dict(signature=signature, reason=reason,
                                                      seconds_per_update=self.performance.get(signature)))
        return reason, self.performance.get(signature)

    def run_job(self, job, lr, target=None):
        rid = job["run_id"]
        if self.status.get(rid) in {"completed", "failed", "blocked"}:
            return
        if job["stop_reason"]:
            self.event(job, "blocked", job["stop_reason"])
            return
        if self.stop or self.time_left() < 330:
            self.event(job, "deferred", "Worker export reserve reached")
            raise Deferred
        error, estimate = self.preflight(job)
        if error:
            self.event(job, "blocked", error)
            return
        target = job["steps"] if target is None else min(job["steps"], target)
        directory = self.output / "runs" / rid
        run = None
        try:
            if self.args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            run = Run(dict(job, lr=lr), directory, self.args.device, self.args.pinnacle)
            resumed = run.restore()
            # Retain enough time to make progress and export; continue partial long jobs
            # over later reattachments rather than silently reducing their horizons.
            if self.time_left() < max(330, estimate * min(job["steps"] - run.step, 50) + 300):
                self.event(job, "deferred", "Measured next-checkpoint cost exceeds worker budget", run.step)
                raise Deferred
            self.event(job, "running", step=run.step)
            milestones = sorted({i for i in job["milestones"] if i <= job["steps"]} | {job["steps"]})
            audit_steps = {0, min(200, job["steps"]), job["steps"] // 2, job["steps"]}
            audit_steps &= set(milestones)
            if not resumed:
                json_file(directory / "run.json", run.job)
                run.evaluate()
                run.checkpoint(milestone=True)
            for step in range(run.step, target + 1):
                if self.stop or self.time_left() < max(300, estimate * 2 + 300):
                    run.checkpoint()
                    self.event(job, "deferred", "Runtime budget reached or stop requested; attach output to resume", run.step)
                    raise Deferred
                if step != run.step:
                    run.update()
                if run.step in milestones and not any(row["step"] == run.step for row in run.evaluation):
                    run.evaluate()
                    run.checkpoint(milestone=True)
                    self._last_checkpoint = time.monotonic()
                elif run.step and (run.step % 50 == 0 or time.monotonic() - self.last_checkpoint > 240):
                    run.checkpoint()
                    self.event(job, "running", step=run.step)
                    self._last_checkpoint = time.monotonic()
                if run.step in audit_steps and job["audit_draws"] and not (directory / f"audit-{run.step}.npz").exists():
                    if self.time_left() < max(330, estimate * job["audit_draws"] * 8 + 300):
                        run.checkpoint()
                        self.event(job, "deferred", "Audit and export reserve reached", run.step)
                        raise Deferred
                    covariance_audit(run, job["audit_draws"])
                if time.monotonic() >= self.export_at and self.time_left() > 900:
                    run.checkpoint()
                    self.export(final=False)
                    self._last_checkpoint = time.monotonic()
            if run.step == job["steps"]:
                self.event(job, "completed", step=run.step)
            else:
                self.event(job, "deferred", "Resumable state at scheduled milestone", run.step)
        except Deferred:
            raise
        except Exception as exc:
            directory.mkdir(parents=True, exist_ok=True)
            atomic(directory / f"error-{self.attempt}.txt", lambda p: p.write_text(traceback.format_exc()))
            known = [] if run is None else [int(p.stem.rsplit("-", 1)[-1]) for p in directory.glob("*.pt")]
            self.event(job, "failed", str(exc), max(known, default=None))

    @property
    def last_checkpoint(self):
        return self._last_checkpoint

    def select(self, key):
        if key in self.selections:
            return self.selections[key]
        trials = self.tune[key]
        results = []
        for job in trials:
            self._last_checkpoint = time.monotonic()
            self.run_job(job, job["lr"])
            if self.status.get(job["run_id"]) == "completed":
                records = read_evaluation(self.output / "runs" / job["run_id"] / "eval.csv")
                results.append((job, records[0], records[-1]))
        grouped = defaultdict(list)
        initial = [first["objectives"] for _, first, _ in results]
        physical = [first["relative_l2"] for _, first, _ in results if first["relative_l2"] is not None]
        chosen = None
        candidates = {}
        if initial and physical:
            scale = np.maximum(np.median(initial, axis=0), np.finfo(float).eps)
            tolerance = float(np.median(physical))
            for job, _, final in results:
                weighted = float(np.asarray(job["preference"]) @ (np.asarray(final["objectives"]) / scale))
                if final["relative_l2"] is not None:
                    grouped[job["lr"]].append((weighted, final["relative_l2"]))
            candidates = {str(lr): dict(score=float(np.mean([j[0] for j in vals])), seeds=len(vals),
                                        physical_l2=float(np.mean([j[1] for j in vals])))
                          for lr, vals in grouped.items()}
            valid = [(data["physical_l2"] > tolerance, data["score"], float(lr)) for lr, data in candidates.items()
                     if data["seeds"] == 3]
            if valid:
                chosen = min(valid)[2]
        json_file(self.output / "tuning" / (key + ".json"),
                  dict(selected_lr=chosen, candidates=candidates, initial_relative_l2_tolerance=tolerance if initial and physical else None))
        self.selections[key] = chosen
        return chosen

    def export(self, final):
        started = time.monotonic()
        report(self.output / "manifest.jsonl", [self.output], self.output / "summary", figures=final)
        destination = self.output.parent / (self.output.name + ("-results.zip" if final else "-intermediate.zip"))
        zip_directory(self.output, destination)
        self.export_at = time.monotonic() + self.args.export_period
        print(f"Exported {destination.name} in {time.monotonic() - started:.1f}s", flush=True)

    def execute(self):
        try:
            for dtype in (torch.float32, torch.float64):
                for k in (2, 3):
                    canonical(self.args.device, dtype, k)
            for job in (j for j in self.jobs if j["stage"] != "tune"):
                if job["stop_reason"] and self.status.get(job["run_id"]) != "blocked":
                    self.event(job, "blocked", job["stop_reason"])
            queue = [job for job in self.jobs if job["stage"] != "tune"]
            # Finish matched intermediate horizons across the core before spending
            # the window on a few full-length runs. Every original horizon is retained.
            waves = [(1, 1000), (2, 1000), (1, 20000), (2, 20000),
                     (3, 1000), (3, 20000), (4, 1000), (4, 20000), (5, 1000), (5, 20000)]
            for priority, target in waves:
                for job in queue:
                    if job["priority"] != priority or self.status.get(job["run_id"]) in {"completed", "failed", "blocked"}:
                        continue
                    if self.stop or self.time_left() < 330:
                        raise Deferred
                    metrics = read_evaluation(self.output / "runs" / job["run_id"] / "eval.csv")
                    if metrics and max(row["step"] for row in metrics) >= target and target < job["steps"]:
                        continue
                    lr = self.select(job["tune_key"])
                    if lr is None:
                        self.event(job, "blocked", "No learning rate has all three completed development trials")
                        continue
                    self._last_checkpoint = time.monotonic()
                    self.run_job(job, lr, target)
        except Deferred:
            for job in self.jobs:
                if self.status.get(job["run_id"]) in {"planned", "running"}:
                    self.event(job, "deferred", "Unstarted or unfinished when worker stopped")
        finally:
            self.export(final=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-lock", type=Path, required=True)
    parser.add_argument("--pinnacle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seconds", type=int, default=int(os.environ.get("EVIE_RUNTIME_SECONDS", 37800)))
    parser.add_argument("--export-period", type=int, default=3600)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    Worker(args).execute()


if __name__ == "__main__":
    main()
