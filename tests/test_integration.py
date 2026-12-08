"""Integration tests for schedulers against the simulation environment.

Exercises end-to-end runs across the light/medium/heavy workload profiles with
every baseline scheduler, plus edge cases (empty, single, multiple requests),
queue-capacity enforcement, determinism under a fixed seed, stall regression,
and dispatch of requests that arrive mid-simulation.

Note on time steps:
    Light workloads run at the default-resolution ``time_step=0.01``. Medium and
    heavy workloads use a coarser ``time_step=0.05`` so that the number of
    discrete steps stays tractable; at the default ``0.001`` a heavy run needs
    hundreds of thousands of steps. The coarse step affects only time
    *quantization* (completion is detected at the next step boundary); it does
    not change the prefill/decode duration formulas or completion timestamps,
    which are computed exactly from the configured token rates. Coarse-step runs
    are therefore not claimed to be equivalent to default-resolution runs.
"""

import unittest

from config.config import ClusterConfig, Config, SimulationConfig, WorkloadConfig
from schedulers.heuristic import HeuristicScheduler
from schedulers.least_loaded import LeastLoadedScheduler
from schedulers.round_robin import RoundRobinScheduler
from simulation.environment import SimulationEnvironment
from simulation.request import InferenceRequest
from workload.generator import WorkloadGenerator

SCHEDULER_CLASSES = (RoundRobinScheduler, LeastLoadedScheduler, HeuristicScheduler)

#: Discrete step per workload profile (see module docstring).
TIME_STEP_BY_PROFILE = {"light": 0.01, "medium": 0.05, "heavy": 0.05}

#: Expected request count per default profile.
REQUEST_COUNT_BY_PROFILE = {"light": 100, "medium": 500, "heavy": 1000}


def make_request(
    request_id: int,
    arrival_time: float = 0.0,
    prompt_length: int = 100,
    output_length: int = 50,
    priority: str = "normal",
) -> InferenceRequest:
    return InferenceRequest(
        request_id=request_id,
        arrival_time=arrival_time,
        prompt_length=prompt_length,
        output_length=output_length,
        priority=priority,
    )


def generate(profile: str, seed: int = 42):
    return WorkloadGenerator(
        config=WorkloadConfig(random_seed=seed), profile_name=profile
    ).generate()


def run_profile(profile: str, scheduler, seed: int = 42):
    time_step = TIME_STEP_BY_PROFILE[profile]
    config = Config(simulation=SimulationConfig(time_step=time_step))
    env = SimulationEnvironment(config=config, requests=generate(profile, seed))
    reason = env.run(scheduler=scheduler)
    return env, reason


class CompletionTests(unittest.TestCase):
    """Simulation termination and request completion."""

    def test_empty_workload_completes_immediately(self):
        env = SimulationEnvironment(config=Config())
        self.assertEqual(env.run(), "completed")
        self.assertEqual(env.step_count, 0)

    def test_single_request_completes_with_expected_timestamps(self):
        request = make_request(
            request_id=0, arrival_time=0.0, prompt_length=100, output_length=50
        )
        env = SimulationEnvironment(config=Config(), requests=[request])

        reason = env.run(scheduler=RoundRobinScheduler())

        self.assertEqual(reason, "completed")
        self.assertEqual(len(env.completed_requests), 1)
        self.assertEqual(request.assigned_gpu, 0)
        self.assertIsNotNone(request.start_time)
        self.assertAlmostEqual(request.start_time, 0.0)
        # prefill = 100 / 1000 = 0.1 s; decode = 50 / 100 = 0.5 s
        self.assertAlmostEqual(request.first_token_time - request.start_time, 0.1)
        self.assertAlmostEqual(request.completion_time - request.first_token_time, 0.5)
        self.assertAlmostEqual(request.queue_wait_time, 0.0)

    def test_multiple_requests_all_complete(self):
        requests = [make_request(i) for i in range(20)]
        env = SimulationEnvironment(config=Config(), requests=requests)

        reason = env.run(scheduler=LeastLoadedScheduler())

        self.assertEqual(reason, "completed")
        self.assertEqual(len(env.completed_requests), 20)
        summary = env.get_summary()
        self.assertEqual(summary["completed_count"], summary["total_requests"])
        self.assertTrue(all(r.assigned_gpu is not None for r in requests))

    def test_all_schedulers_on_all_workloads(self):
        """Nine scheduler/workload smoke combinations all reach completion."""
        for profile in ("light", "medium", "heavy"):
            for scheduler_cls in SCHEDULER_CLASSES:
                with self.subTest(profile=profile, scheduler=scheduler_cls.__name__):
                    env, reason = run_profile(profile, scheduler_cls())
                    expected = REQUEST_COUNT_BY_PROFILE[profile]
                    summary = env.get_summary()
                    self.assertEqual(reason, "completed")
                    self.assertEqual(summary["completed_count"], expected)
                    self.assertEqual(summary["total_requests"], expected)


class QueueCapacityTests(unittest.TestCase):
    """Queue capacity is respected by assignment and during full runs."""

    def test_assign_request_rejects_full_queue(self):
        env = SimulationEnvironment(
            config=Config(cluster=ClusterConfig(num_gpus=1, queue_capacity=1))
        )
        first = make_request(100)
        env.add_requests([first])
        env.assign_request(first, 0)  # queue now at capacity (1)

        second = make_request(0)
        env.add_requests([second])
        with self.assertRaises(ValueError):
            env.assign_request(second, 0)

    def test_queue_never_exceeds_capacity_during_run(self):
        capacity = 3
        config = Config(
            cluster=ClusterConfig(num_gpus=2, queue_capacity=capacity),
            simulation=SimulationConfig(time_step=0.05),
        )
        env = SimulationEnvironment(config=config, requests=generate("light"))
        scheduler = LeastLoadedScheduler()

        steps = 0
        while not env.is_finished() and steps < 200_000:
            env.step(scheduler=scheduler)
            steps += 1
            for gpu in env.get_gpus().values():
                self.assertLessEqual(gpu.queue_length(), capacity)

        self.assertTrue(env.is_finished())


class DeterminismTests(unittest.TestCase):
    """Fixed seeds and fresh schedulers yield identical runs."""

    def test_same_seed_same_result(self):
        def run_once(profile: str, scheduler_cls):
            env, reason = run_profile(profile, scheduler_cls())
            trace = [
                (r.request_id, r.assigned_gpu, r.first_token_time, r.completion_time)
                for r in sorted(env.completed_requests, key=lambda x: x.request_id)
            ]
            return reason, trace

        for scheduler_cls in SCHEDULER_CLASSES:
            with self.subTest(scheduler=scheduler_cls.__name__):
                self.assertEqual(run_once("light", scheduler_cls), run_once("light", scheduler_cls))

    def test_generator_reproducible(self):
        self.assertEqual(
            [(r.request_id, r.arrival_time, r.prompt_length, r.output_length, r.priority)
             for r in generate("light")],
            [(r.request_id, r.arrival_time, r.prompt_length, r.output_length, r.priority)
             for r in generate("light")],
        )


class ArrivalDynamicsTests(unittest.TestCase):
    """Requests arriving after the initial batch are dispatched later."""

    def test_later_arrivals_not_dispatched_early(self):
        config = Config(simulation=SimulationConfig(time_step=0.05))
        requests = [
            make_request(0, arrival_time=0.0),
            make_request(1, arrival_time=0.5),
            make_request(2, arrival_time=1.0),
        ]
        env = SimulationEnvironment(config=config, requests=requests)
        scheduler = RoundRobinScheduler()

        env.step(scheduler=scheduler)  # advances to t=0.05

        self.assertIsNotNone(requests[0].assigned_gpu)
        self.assertIsNone(requests[1].assigned_gpu)
        self.assertIsNone(requests[2].assigned_gpu)
        self.assertEqual(len(env.pending_requests), 2)

    def test_new_arrivals_dispatched_and_completed(self):
        config = Config(simulation=SimulationConfig(time_step=0.05))
        requests = [
            make_request(0, arrival_time=0.0),
            make_request(1, arrival_time=0.5),
            make_request(2, arrival_time=1.0),
        ]
        env = SimulationEnvironment(config=config, requests=requests)
        scheduler = RoundRobinScheduler()

        steps = 0
        while not env.is_finished() and steps < 10_000:
            env.step(scheduler=scheduler)
            steps += 1

        self.assertTrue(env.is_finished())
        for request in requests:
            self.assertIsNotNone(request.assigned_gpu)
            self.assertIsNotNone(request.completion_time)
        self.assertEqual(len(env.completed_requests), 3)


class DefaultSchedulerTests(unittest.TestCase):
    """Environment-level default scheduler handling."""

    def test_default_scheduler_runs_to_completion(self):
        env = SimulationEnvironment(
            config=Config(),
            requests=generate("light"),
            scheduler=RoundRobinScheduler(),
        )
        self.assertEqual(env.run(), "completed")
        self.assertEqual(env.get_summary()["completed_count"], 100)

    def test_no_scheduler_still_stalls(self):
        env = SimulationEnvironment(config=Config(), requests=generate("light"))
        self.assertEqual(env.run(), "stalled")

    def test_invalid_default_scheduler_rejected(self):
        with self.assertRaises(ValueError):
            SimulationEnvironment(config=Config(), scheduler=object())


if __name__ == "__main__":
    unittest.main()
