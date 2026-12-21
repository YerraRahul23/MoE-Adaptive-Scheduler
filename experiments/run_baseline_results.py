"""Extract preliminary Stage 2 baseline results from the existing simulator.

All values produced by this script are simulated measurements from the
discrete-event simulation environment. They are not measurements from real GPU
or MoE hardware.
"""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.config import ClusterConfig, Config, SimulationConfig, WorkloadConfig
from schedulers.heuristic import HeuristicScheduler
from schedulers.least_loaded import LeastLoadedScheduler
from schedulers.round_robin import RoundRobinScheduler
from simulation.environment import SimulationEnvironment
from simulation.request import InferenceRequest
from workload.generator import WorkloadGenerator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
JSON_PATH = RESULTS_DIR / "baseline_results.json"
CSV_PATH = RESULTS_DIR / "baseline_results.csv"
INDIVIDUAL_RESULTS_DIR = RESULTS_DIR / "individual"

RANDOM_SEED = 42
NUM_GPUS = 4

WORKLOAD_SETTINGS = {
    "light": {"num_requests": 100, "time_step": 0.01},
    "medium": {"num_requests": 500, "time_step": 0.05},
    "heavy": {"num_requests": 1000, "time_step": 0.05},
}

SCHEDULERS = (
    ("round_robin", RoundRobinScheduler),
    ("least_loaded", LeastLoadedScheduler),
    ("heuristic", HeuristicScheduler),
)

SCHEDULER_DISPLAY_NAMES = {
    "round_robin": "Round Robin",
    "least_loaded": "Least Loaded",
    "heuristic": "Heuristic",
}

CSV_COLUMNS = [
    "scheduler",
    "workload",
    "total_requests",
    "completed_requests",
    "incomplete_requests",
    "simulation_time",
    "simulation_steps",
    "average_ttft",
    "median_ttft",
    "average_e2e_latency",
    "median_e2e_latency",
    "requests_per_second",
    "output_tokens_per_second",
    "prompt_tokens_per_second",
    "average_gpu_utilization",
    "average_kv_cache_utilization",
    "average_queue_length",
    "average_queue_wait_time",
    "stop_reason",
]


def make_config(time_step: float) -> Config:
    """Build a fresh configuration with the experiment-wide settings."""
    return Config(
        cluster=ClusterConfig(num_gpus=NUM_GPUS),
        workload=WorkloadConfig(random_seed=RANDOM_SEED),
        simulation=SimulationConfig(
            time_step=time_step,
            results_dir=RESULTS_DIR,
            logs_dir=PROJECT_ROOT / "logs",
        ),
    )


def clone_requests(requests: List[InferenceRequest]) -> List[InferenceRequest]:
    """Create fresh request objects with identical core fields."""
    return [
        InferenceRequest(
            request_id=request.request_id,
            arrival_time=request.arrival_time,
            prompt_length=request.prompt_length,
            output_length=request.output_length,
            priority=request.priority,
        )
        for request in requests
    ]


def trace_fingerprint(requests: List[InferenceRequest]) -> str:
    """Return a stable SHA-256 fingerprint of the core request trace."""
    canonical = [
        [
            request.request_id,
            request.arrival_time,
            request.prompt_length,
            request.output_length,
            request.priority,
        ]
        for request in requests
    ]
    encoded = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def summarize(values: List[float]) -> Dict[str, Any]:
    """Summarize values without assuming that any samples exist."""
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def safe_rate(numerator: int, duration: float, has_samples: bool) -> Optional[float]:
    """Divide only when samples exist and the simulated interval is positive."""
    if not has_samples or duration <= 0.0:
        return None
    return numerator / duration


def run_experiment(
    scheduler_name: str,
    scheduler_cls: type,
    workload_name: str,
    canonical_trace: List[InferenceRequest],
    expected_fingerprint: str,
) -> Dict[str, Any]:
    """Run one fresh scheduler/environment experiment and collect its metrics."""
    settings = WORKLOAD_SETTINGS[workload_name]
    requests = clone_requests(canonical_trace)
    if trace_fingerprint(requests) != expected_fingerprint:
        raise RuntimeError(f"Trace mismatch before {scheduler_name}/{workload_name}")

    config = make_config(settings["time_step"])
    env = SimulationEnvironment(config=config, requests=requests)
    scheduler = scheduler_cls()
    stop_reason = env.run(scheduler=scheduler)
    summary = env.get_summary()

    total_requests = env.total_requests
    completed = list(env.completed_requests)
    completed_ids = [request.request_id for request in completed]

    if len(completed_ids) != len(set(completed_ids)):
        raise RuntimeError(
            f"Duplicate completed request detected in {scheduler_name}/{workload_name}"
        )

    expected_ids = {request.request_id for request in canonical_trace}
    completed_set = set(completed_ids)
    if not completed_set.issubset(expected_ids):
        raise RuntimeError(
            f"Unexpected completed request in {scheduler_name}/{workload_name}"
        )

    if summary["completed_count"] != len(completed):
        raise RuntimeError(
            f"Completed count mismatch in {scheduler_name}/{workload_name}"
        )
    if summary["total_requests"] != total_requests:
        raise RuntimeError(
            f"Total request count mismatch in {scheduler_name}/{workload_name}"
        )

    state_total = (
        len(completed)
        + summary["pending_count"]
        + summary["arrived_count"]
        + summary["queued_count"]
        + summary["active_count"]
    )
    if state_total != total_requests:
        raise RuntimeError(
            f"Request state reconciliation failed in "
            f"{scheduler_name}/{workload_name}: {state_total} != {total_requests}"
        )

    ttft_values: List[float] = []
    e2e_values: List[float] = []
    queue_wait_values: List[float] = []
    prefill_values: List[float] = []
    estimated_tpot_values: List[float] = []

    for request in completed:
        if (
            request.start_time is None
            or request.first_token_time is None
            or request.completion_time is None
        ):
            raise RuntimeError(
                f"Completed request {request.request_id} has missing timestamps "
                f"in {scheduler_name}/{workload_name}"
            )

        ttft = request.first_token_time - request.arrival_time
        e2e = request.completion_time - request.arrival_time
        queue_wait = request.queue_wait_time
        prefill = request.first_token_time - request.start_time
        estimated_tpot = (
            request.completion_time - request.first_token_time
        ) / request.output_length

        tolerance = 1e-12
        if min(ttft, e2e, queue_wait, prefill, estimated_tpot) < -tolerance:
            raise RuntimeError(
                f"Negative timing interval for request {request.request_id} "
                f"in {scheduler_name}/{workload_name}"
            )

        ttft_values.append(ttft)
        e2e_values.append(e2e)
        queue_wait_values.append(queue_wait)
        prefill_values.append(prefill)
        estimated_tpot_values.append(estimated_tpot)

    completed_count = len(completed)
    incomplete_count = total_requests - completed_count
    simulation_time = float(env.current_time)
    simulation_steps = env.step_count
    last_completion_time = (
        max(request.completion_time for request in completed)
        if completed
        else None
    )

    completed_prompt_tokens = sum(request.prompt_length for request in completed)
    completed_output_tokens = sum(request.output_length for request in completed)

    requests_per_second = safe_rate(
        completed_count, simulation_time, completed_count > 0
    )
    output_tokens_per_second = safe_rate(
        completed_output_tokens, simulation_time, completed_count > 0
    )
    prompt_tokens_per_second = safe_rate(
        completed_prompt_tokens, simulation_time, completed_count > 0
    )

    ttft_summary = summarize(ttft_values)
    e2e_summary = summarize(e2e_values)
    queue_wait_summary = summarize(queue_wait_values)
    prefill_summary = summarize(prefill_values)
    estimated_tpot_summary = summarize(estimated_tpot_values)

    final_gpus = [
        {"gpu_id": gpu_id, **gpu_snapshot}
        for gpu_id, gpu_snapshot in sorted(summary["gpus"].items())
    ]

    return {
        "scheduler": scheduler_name,
        "workload": workload_name,
        "total_requests": total_requests,
        "completed_requests": completed_count,
        "incomplete_requests": incomplete_count,
        "simulation_time": simulation_time,
        "simulation_steps": simulation_steps,
        "stop_reason": stop_reason,
        "last_completion_time": last_completion_time,
        "trace_fingerprint": trace_fingerprint(requests),
        "latency": {
            "ttft": ttft_summary,
            "e2e": e2e_summary,
            "queue_wait": queue_wait_summary,
            "prefill": prefill_summary,
            "estimated_decode_time_per_output_token": {
                **estimated_tpot_summary,
                "is_estimate": True,
                "formula": "(completion_time - first_token_time) / output_length",
                "note": (
                    "Simulator-implied decode-phase estimate only. The simulator "
                    "does not record individual token timestamps."
                ),
            },
        },
        "throughput": {
            "interval_start": 0.0,
            "interval_end": simulation_time,
            "interval_seconds": simulation_time,
            "completed_requests_per_second": requests_per_second,
            "output_tokens_per_second": output_tokens_per_second,
            "prompt_tokens_per_second": prompt_tokens_per_second,
            "completed_output_tokens": completed_output_tokens,
            "completed_prompt_tokens": completed_prompt_tokens,
            "note": (
                "Rates use completed requests only and simulated elapsed time "
                "[0.0, simulation_time]."
            ),
        },
        "average_gpu_utilization": None,
        "average_kv_cache_utilization": None,
        "average_queue_length": None,
        "final_snapshot": {
            "note": (
                "Instantaneous GPU state at simulation halt. This is not a "
                "time-weighted average and is normally idle/zero after all "
                "requests complete."
            ),
            "gpus": final_gpus,
            "pending_count": summary["pending_count"],
            "arrived_count": summary["arrived_count"],
            "queued_count": summary["queued_count"],
            "active_count": summary["active_count"],
            "is_finished": summary["is_finished"],
        },
    }


def build_metadata(
    workload_config: WorkloadConfig,
    trace_fingerprints: Dict[str, str],
    scheduler_names: List[str],
    workload_names: List[str],
) -> Dict[str, Any]:
    """Build JSON metadata describing the exact simulation setup."""
    config = make_config(0.05)
    profiles = {}
    for name in workload_names:
        settings = WORKLOAD_SETTINGS[name]
        profile = workload_config.get_profile(name)
        profiles[name] = {
            "num_requests": profile.num_requests,
            "time_step": settings["time_step"],
            "arrival_interval_range": list(profile.arrival_interval_range),
            "prompt_length_range": list(profile.prompt_length_range),
            "output_length_range": list(profile.output_length_range),
            "priority_weights": dict(profile.priority_weights),
        }

    return {
        "simulation_only": True,
        "description": (
            "Preliminary Stage 2 baseline scheduler results from the "
            "discrete-event simulator; not real GPU/MoE hardware measurements."
        ),
        "configuration": {
            "random_seed": RANDOM_SEED,
            "num_gpus": NUM_GPUS,
            "cluster": {
                "num_gpus": config.cluster.num_gpus,
                "num_experts": config.cluster.num_experts,
                "experts_per_token": config.cluster.experts_per_token,
                "queue_capacity": config.cluster.queue_capacity,
            },
            "environment": {
                "prompt_processing_rate": 1000.0,
                "token_generation_rate": 100.0,
                "max_active_per_gpu": 1,
                "max_kv_cache_tokens": 8192,
            },
            "workload_profiles": profiles,
            "schedulers": list(scheduler_names),
        },
        "trace_fingerprints": trace_fingerprints,
        "metric_definitions": {
            "ttft": "first_token_time - arrival_time (completed requests only)",
            "e2e_latency": "completion_time - arrival_time (completed requests only)",
            "queue_wait": "queue_wait_time (completed requests only)",
            "requests_per_second": (
                "completed_requests / simulation_time, where simulation_time is "
                "env.current_time over interval [0.0, env.current_time]"
            ),
            "output_tokens_per_second": (
                "sum(output_length of completed requests) / simulation_time"
            ),
            "prompt_tokens_per_second": (
                "sum(prompt_length of completed requests) / simulation_time"
            ),
        },
        "unavailable_metrics": {
            "average_gpu_utilization": (
                "The simulator exposes only instantaneous GPU fields and does not "
                "retain per-step history."
            ),
            "average_kv_cache_utilization": (
                "The simulator exposes only instantaneous GPU fields and does not "
                "retain per-step history."
            ),
            "average_queue_length": (
                "The simulator exposes only instantaneous queue lengths and does "
                "not retain per-step history."
            ),
            "historical_expert_workload": (
                "Only an instantaneous final GPU snapshot is available."
            ),
            "measured_tpot": (
                "Individual token timestamps are not recorded; TPOT is reported "
                "only as a labeled simulator-implied estimate in JSON."
            ),
        },
    }


def write_outputs(
    payload: Dict[str, Any],
    results: List[Dict[str, Any]],
    json_path: Path,
    csv_path: Path,
) -> None:
    """Write deterministic JSON and CSV result artifacts."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "scheduler": result["scheduler"],
                    "workload": result["workload"],
                    "total_requests": result["total_requests"],
                    "completed_requests": result["completed_requests"],
                    "incomplete_requests": result["incomplete_requests"],
                    "simulation_time": result["simulation_time"],
                    "simulation_steps": result["simulation_steps"],
                    "average_ttft": result["latency"]["ttft"]["mean"],
                    "median_ttft": result["latency"]["ttft"]["median"],
                    "average_e2e_latency": result["latency"]["e2e"]["mean"],
                    "median_e2e_latency": result["latency"]["e2e"]["median"],
                    "requests_per_second": result["throughput"][
                        "completed_requests_per_second"
                    ],
                    "output_tokens_per_second": result["throughput"][
                        "output_tokens_per_second"
                    ],
                    "prompt_tokens_per_second": result["throughput"][
                        "prompt_tokens_per_second"
                    ],
                    "average_gpu_utilization": None,
                    "average_kv_cache_utilization": None,
                    "average_queue_length": None,
                    "average_queue_wait_time": result["latency"]["queue_wait"][
                        "mean"
                    ],
                    "stop_reason": result["stop_reason"],
                }
            )


def print_comparison_table(
    results: List[Dict[str, Any]],
    scheduler_names: List[str],
    workload_names: List[str],
) -> None:
    """Print actual calculated TTFT and throughput values."""
    lookup = {
        (result["scheduler"], result["workload"]): result for result in results
    }

    def format_value(value: Optional[float], unit: str) -> str:
        if value is None:
            return "N/A"
        return f"{value:.4f} {unit}" if unit == "s" else f"{value:.3f} {unit}"

    rows = []
    for workload in workload_names:
        rows.append(
            (
                f"Avg TTFT – {workload.capitalize()}",
                [
                    format_value(
                        lookup[(name, workload)]["latency"]["ttft"]["mean"], "s"
                    )
                    for name in scheduler_names
                ],
            )
        )
    for workload in workload_names:
        rows.append(
            (
                f"Throughput – {workload.capitalize()}",
                [
                    format_value(
                        lookup[(name, workload)]["throughput"][
                            "completed_requests_per_second"
                        ],
                        "req/s",
                    )
                    for name in scheduler_names
                ],
            )
        )

    headers = [
        "Metric",
        *[SCHEDULER_DISPLAY_NAMES[name] for name in scheduler_names],
    ]
    table_rows = [headers]
    table_rows.extend([[label, *values] for label, values in rows])
    widths = [
        max(len(row[index]) for row in table_rows)
        for index in range(len(headers))
    ]

    print("\nPreliminary Stage 2 Simulation Comparison (simulated values only)")
    print(
        " | ".join(
            header.ljust(widths[index]) for index, header in enumerate(headers)
        )
    )
    print("-+-".join("-" * width for width in widths))
    for row in table_rows[1:]:
        print(
            " | ".join(
                value.ljust(widths[index]) for index, value in enumerate(row)
            )
        )
    print("\nThroughput shown as completed requests per simulated second.")


def verify_results(
    results: List[Dict[str, Any]],
    trace_fingerprints: Dict[str, str],
    expected_combinations: set,
) -> Dict[str, Any]:
    """Verify completeness, accounting, and trace identity for selected runs."""
    actual_combinations = {
        (result["scheduler"], result["workload"]) for result in results
    }

    verification = {
        "expected_experiment_count": len(expected_combinations),
        "all_selected_experiments_present": (
            len(results) == len(expected_combinations)
            and actual_combinations == expected_combinations
        ),
        "all_runs_completed": all(
            result["stop_reason"] == "completed"
            and result["incomplete_requests"] == 0
            for result in results
        ),
        "completed_counted_exactly_once": all(
            result["completed_requests"]
            + result["incomplete_requests"]
            == result["total_requests"]
            for result in results
        ),
        "identical_traces_per_profile": all(
            result["trace_fingerprint"]
            == trace_fingerprints[result["workload"]]
            for result in results
        ),
        "no_zero_division": all(
            result["throughput"]["completed_requests_per_second"] is not None
            for result in results
        ),
    }
    if not all(verification.values()):
        raise RuntimeError(f"Experiment verification failed: {verification}")
    return verification


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse optional scheduler and workload filters."""
    parser = argparse.ArgumentParser(
        description=(
            "Run preliminary Stage 2 baseline scheduler experiments, "
            "optionally filtered by scheduler and/or workload."
        )
    )
    parser.add_argument(
        "--scheduler",
        choices=[name for name, _ in SCHEDULERS],
        default=None,
        help="Execute only this scheduler.",
    )
    parser.add_argument(
        "--workload",
        choices=list(WORKLOAD_SETTINGS),
        default=None,
        help="Execute only this workload profile.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    selected_schedulers = tuple(
        (name, scheduler_cls)
        for name, scheduler_cls in SCHEDULERS
        if args.scheduler is None or name == args.scheduler
    )
    selected_workloads = tuple(
        name
        for name in WORKLOAD_SETTINGS
        if args.workload is None or name == args.workload
    )
    selected_scheduler_names = [name for name, _ in selected_schedulers]
    expected_combinations = {
        (scheduler_name, workload_name)
        for scheduler_name, _ in selected_schedulers
        for workload_name in selected_workloads
    }
    is_filtered = args.scheduler is not None or args.workload is not None

    workload_config = WorkloadConfig(random_seed=RANDOM_SEED)
    canonical_traces: Dict[str, List[InferenceRequest]] = {}
    trace_fingerprints: Dict[str, str] = {}

    for workload_name in selected_workloads:
        settings = WORKLOAD_SETTINGS[workload_name]
        profile = workload_config.get_profile(workload_name)
        if profile.num_requests != settings["num_requests"]:
            raise RuntimeError(
                f"Configured request count mismatch for {workload_name}"
            )
        trace = WorkloadGenerator(
            config=workload_config, profile_name=workload_name
        ).generate()
        if len(trace) != settings["num_requests"]:
            raise RuntimeError(
                f"Generated request count mismatch for {workload_name}"
            )
        canonical_traces[workload_name] = trace
        trace_fingerprints[workload_name] = trace_fingerprint(trace)

    results: List[Dict[str, Any]] = []
    for scheduler_name, scheduler_cls in selected_schedulers:
        for workload_name in selected_workloads:
            results.append(
                run_experiment(
                    scheduler_name=scheduler_name,
                    scheduler_cls=scheduler_cls,
                    workload_name=workload_name,
                    canonical_trace=canonical_traces[workload_name],
                    expected_fingerprint=trace_fingerprints[workload_name],
                )
            )

    verification = verify_results(
        results, trace_fingerprints, expected_combinations
    )

    if is_filtered:
        INDIVIDUAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        for result in results:
            result_scheduler = result["scheduler"]
            result_workload = result["workload"]
            individual_verification = verify_results(
                [result],
                trace_fingerprints,
                {(result_scheduler, result_workload)},
            )
            individual_payload = {
                "metadata": build_metadata(
                    workload_config,
                    {result_workload: trace_fingerprints[result_workload]},
                    [result_scheduler],
                    [result_workload],
                ),
                "verification": individual_verification,
                "experiments": [result],
            }
            stem = f"{result_scheduler}_{result_workload}"
            json_path = INDIVIDUAL_RESULTS_DIR / f"{stem}.json"
            csv_path = INDIVIDUAL_RESULTS_DIR / f"{stem}.csv"
            write_outputs(individual_payload, [result], json_path, csv_path)
            print(f"Saved individual results to {json_path} and {csv_path}")
    else:
        metadata = build_metadata(
            workload_config,
            trace_fingerprints,
            selected_scheduler_names,
            list(selected_workloads),
        )
        payload = {
            "metadata": metadata,
            "verification": verification,
            "experiments": results,
        }
        write_outputs(payload, results, JSON_PATH, CSV_PATH)
        print(f"Saved JSON results to {JSON_PATH}")
        print(f"Saved CSV results to {CSV_PATH}")

    print_comparison_table(
        results, selected_scheduler_names, list(selected_workloads)
    )
    experiment_label = "experiment" if len(results) == 1 else "experiments"
    print(
        f"Verified: {len(results)} {experiment_label}, all completed, "
        "unique completed requests, identical traces per profile."
    )


if __name__ == "__main__":
    main()
