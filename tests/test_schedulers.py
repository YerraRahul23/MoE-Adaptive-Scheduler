"""Unit tests for the scheduler layer.

Covers the shared :class:`~schedulers.base_scheduler.BaseScheduler` contract and
the three baseline policies (Round Robin, Least Loaded, Heuristic) in isolation:
eligibility rules, GPU selection, tie-breaking, capacity handling, and
contract-violation detection.
"""

import unittest

from config.config import ClusterConfig, Config, SimulationConfig
from schedulers.base_scheduler import BaseScheduler
from schedulers.heuristic import HeuristicScheduler
from schedulers.least_loaded import LeastLoadedScheduler
from schedulers.round_robin import RoundRobinScheduler
from simulation.environment import SimulationEnvironment
from simulation.request import InferenceRequest


def make_request(
    request_id: int,
    arrival_time: float = 0.0,
    prompt_length: int = 64,
    output_length: int = 32,
    priority: str = "normal",
) -> InferenceRequest:
    """Build an inference request with sensible defaults for tests."""
    return InferenceRequest(
        request_id=request_id,
        arrival_time=arrival_time,
        prompt_length=prompt_length,
        output_length=output_length,
        priority=priority,
    )


def make_env(
    num_gpus: int = 4,
    queue_capacity: int = 8,
    requests=None,
    time_step: float = 0.01,
) -> SimulationEnvironment:
    """Build a simulation environment with a small configurable cluster."""
    config = Config(
        cluster=ClusterConfig(num_gpus=num_gpus, queue_capacity=queue_capacity),
        simulation=SimulationConfig(time_step=time_step),
    )
    return SimulationEnvironment(config=config, requests=requests)


class _BadScheduler(BaseScheduler):
    """Returns a GPU ID that is never eligible, to test contract enforcement."""

    def select_gpu(self, request, env, eligible_gpu_ids):
        return max(env.get_gpus().keys()) + 99


class BaseSchedulerTests(unittest.TestCase):
    """Tests for the abstract base interface and shared helpers."""

    def test_base_scheduler_is_abstract(self):
        with self.assertRaises(TypeError):
            BaseScheduler()  # type: ignore[abstract]

    def test_eligible_gpu_ids_respects_capacity(self):
        env = make_env(num_gpus=3, queue_capacity=2)
        env.gpus[1].add_request(make_request(100))
        env.gpus[1].add_request(make_request(101))

        scheduler = RoundRobinScheduler()
        self.assertEqual(scheduler.eligible_gpu_ids(env), [0, 2])

    def test_eligible_gpu_ids_unbounded_capacity(self):
        env = make_env(num_gpus=3, queue_capacity=None)
        for offset in range(20):
            env.gpus[0].add_request(make_request(100 + offset))

        scheduler = RoundRobinScheduler()
        self.assertEqual(scheduler.eligible_gpu_ids(env), [0, 1, 2])

    def test_schedule_requires_environment_api(self):
        with self.assertRaises(ValueError):
            LeastLoadedScheduler().schedule(object())

    def test_contract_violation_raises(self):
        env = make_env(num_gpus=2, queue_capacity=4)
        env.add_requests([make_request(0)])
        with self.assertRaises(ValueError):
            _BadScheduler().schedule(env)

    def test_no_eligible_gpu_leaves_requests_untouched(self):
        env = make_env(num_gpus=2, queue_capacity=1)
        env.gpus[0].add_request(make_request(100))
        env.gpus[1].add_request(make_request(101))
        env.add_requests([make_request(0)])

        LeastLoadedScheduler().schedule(env)

        self.assertEqual(len(env.get_arrived_requests()), 1)
        self.assertEqual(env.gpus[0].queue_length(), 1)
        self.assertEqual(env.gpus[1].queue_length(), 1)


class RoundRobinTests(unittest.TestCase):
    """Tests for the deterministic Round Robin policy."""

    def test_cycles_across_gpus_in_order(self):
        env = make_env(num_gpus=3, queue_capacity=8)
        env.add_requests([make_request(i) for i in range(6)])

        RoundRobinScheduler().schedule(env)

        self.assertEqual(env.get_arrived_requests(), [])
        self.assertEqual([env.gpus[g].queue_length() for g in range(3)], [2, 2, 2])
        self.assertEqual(env.gpus[0].queue[0].request_id, 0)
        self.assertEqual(env.gpus[1].queue[0].request_id, 1)
        self.assertEqual(env.gpus[2].queue[0].request_id, 2)
        self.assertEqual(env.gpus[0].queue[1].request_id, 3)

    def test_skips_full_gpus(self):
        env = make_env(num_gpus=3, queue_capacity=1)
        env.gpus[1].add_request(make_request(999))
        env.add_requests([make_request(0), make_request(1), make_request(2)])

        RoundRobinScheduler().schedule(env)

        self.assertEqual(env.gpus[0].queue[-1].request_id, 0)
        self.assertEqual(env.gpus[2].queue[-1].request_id, 1)
        # No room left anywhere for the third request.
        self.assertEqual([r.request_id for r in env.get_arrived_requests()], [2])

    def test_deterministic_across_fresh_instances(self):
        def run_once():
            env = make_env(num_gpus=4, queue_capacity=8)
            env.add_requests([make_request(i) for i in range(12)])
            RoundRobinScheduler().schedule(env)
            return [
                [r.request_id for r in env.gpus[g].queue] for g in range(4)
            ]

        self.assertEqual(run_once(), run_once())

    def test_reset_restores_cursor(self):
        scheduler = RoundRobinScheduler()
        env = make_env(num_gpus=3, queue_capacity=8)
        env.add_requests([make_request(0), make_request(1)])
        scheduler.schedule(env)
        scheduler.reset()
        self.assertEqual(scheduler._cursor, 0)


class LeastLoadedTests(unittest.TestCase):
    """Tests for the Least Loaded policy."""

    def test_picks_gpu_with_smallest_queue(self):
        env = make_env(num_gpus=3, queue_capacity=8)
        env.gpus[0].add_request(make_request(100))
        env.gpus[0].add_request(make_request(101))
        env.gpus[2].add_request(make_request(102))
        env.add_requests([make_request(0)])

        LeastLoadedScheduler().schedule(env)

        self.assertEqual(env.gpus[1].queue[-1].request_id, 0)
        self.assertEqual(env.gpus[0].queue_length(), 2)
        self.assertEqual(env.gpus[2].queue_length(), 1)

    def test_tie_breaks_to_lowest_gpu_id(self):
        env = make_env(num_gpus=3, queue_capacity=8)
        env.add_requests([make_request(0)])

        LeastLoadedScheduler().schedule(env)

        self.assertEqual(env.gpus[0].queue[-1].request_id, 0)

    def test_uses_queue_length_not_load_score(self):
        env = make_env(num_gpus=2, queue_capacity=8)
        # GPU 1 has high utilization but an empty queue; Least Loaded should
        # still consider the empty queue, unlike the load-score heuristic.
        env.gpus[1].utilization = 100.0
        env.gpus[1].kv_cache_usage = 100.0
        env.add_requests([make_request(0)])

        gpu_id = LeastLoadedScheduler().select_gpu(make_request(1), env, [0, 1])
        self.assertEqual(gpu_id, 0)


class HeuristicTests(unittest.TestCase):
    """Tests for the load-score Heuristic policy."""

    def test_picks_lowest_load_score(self):
        env = make_env(num_gpus=3, queue_capacity=8)
        env.gpus[2].utilization = 90.0
        env.gpus[2].expert_workload = 1.0

        request = make_request(0)
        gpu_id = HeuristicScheduler().select_gpu(request, env, [0, 1, 2])

        expected = min(
            (0, 1, 2), key=lambda g: (env.gpus[g].load_score(), g)
        )
        self.assertEqual(gpu_id, expected)
        self.assertEqual(gpu_id, 0)

    def test_tie_breaks_to_lowest_gpu_id(self):
        env = make_env(num_gpus=3, queue_capacity=8)
        # All GPUs idle => identical load scores => lowest ID wins.
        env.add_requests([make_request(0)])

        HeuristicScheduler().schedule(env)

        self.assertEqual(env.gpus[0].queue[-1].request_id, 0)

    def test_matches_load_score_ordering(self):
        env = make_env(num_gpus=4, queue_capacity=8)
        env.gpus[0].utilization = 10.0
        env.gpus[1].utilization = 80.0
        env.gpus[2].utilization = 40.0
        env.gpus[3].utilization = 20.0

        request = make_request(0)
        gpu_id = HeuristicScheduler().select_gpu(request, env, [0, 1, 2, 3])
        expected = min(
            (0, 1, 2, 3), key=lambda g: (env.gpus[g].load_score(), g)
        )
        self.assertEqual(gpu_id, expected)


if __name__ == "__main__":
    unittest.main()
