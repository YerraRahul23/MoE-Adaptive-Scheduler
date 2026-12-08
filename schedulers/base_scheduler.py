"""Base scheduler interface.

Defines :class:`BaseScheduler`, the common abstract interface implemented by
all scheduling algorithms. A scheduler inspects unscheduled (arrived) requests
and selects an eligible target GPU for each one based on the current simulated
cluster state.

Subclasses implement only :meth:`BaseScheduler.select_gpu`; the shared dispatch
loop, eligibility rules, and validation live here so that individual policies
remain small and free of duplicated bookkeeping.
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional


class BaseScheduler(ABC):
    """Common interface for all GPU scheduling policies.

    The single public entry point is :meth:`schedule`, which the simulation
    environment invokes once per discrete time step (before queued requests are
    activated into execution slots). Concrete schedulers supply the policy via
    :meth:`select_gpu`.

    Contract:
        * A scheduler never mutates the environment directly; it asks the
          environment to assign a request through ``env.assign_request``.
        * Requests that cannot be placed (no eligible GPU or a batch that would
          exceed queue capacity) are left in ``env.arrived_requests`` untouched
          so they are retried on a later step. This is not an error.
        * Selection must be deterministic for identical cluster state.
    """

    #: Human-readable policy name, used for logging and reporting.
    name: str = "base"

    def eligible_gpu_ids(self, env: Any) -> List[int]:
        """Return the sorted IDs of GPUs that can accept a queued request now.

        A GPU is eligible when its waiting queue has room for at least one more
        request. Requests already in active execution slots do not consume queue
        capacity, so a busy GPU with a non-full queue remains eligible.

        Args:
            env: The simulation environment. Must expose ``get_gpus()`` and
                ``config.cluster.queue_capacity``.

        Returns:
            A list of eligible GPU IDs in ascending order. Empty if every GPU
            queue is at capacity.
        """
        capacity = env.config.cluster.queue_capacity
        gpus = env.get_gpus()
        return [
            gpu_id
            for gpu_id, gpu in sorted(gpus.items())
            if capacity is None or gpu.queue_length() < capacity
        ]

    def schedule(self, env: Any) -> None:
        """Dispatch all currently arrived requests that can be placed.

        The environment calls this once per simulation step. Each unscheduled
        request is offered to :meth:`select_gpu` against the current set of
        eligible GPUs. Eligibility is recomputed after every assignment because
        placing a request changes queue lengths.

        Args:
            env: The simulation environment. Must expose
                ``get_arrived_requests()``, ``get_gpus()``, ``assign_request()``,
                and ``config``.

        Raises:
            ValueError: If ``env`` does not provide the required scheduler API,
                or if :meth:`select_gpu` returns an ID that is not currently
                eligible (a policy contract violation).
        """
        self._validate_environment(env)

        # Snapshot: assign_request() removes items from arrived_requests.
        for request in list(env.get_arrived_requests()):
            eligible = self.eligible_gpu_ids(env)
            if not eligible:
                # No queue room anywhere; leave the rest for a later step.
                break

            gpu_id = self.select_gpu(request, env, eligible)
            if gpu_id is None:
                # Policy declined to place this request; stop to avoid
                # needlessly spinning on the same head-of-line request.
                break

            if gpu_id not in eligible:
                raise ValueError(
                    f"{type(self).__name__}.select_gpu returned ineligible "
                    f"gpu_id {gpu_id}; eligible GPUs are {eligible}"
                )

            env.assign_request(request, gpu_id)

    @abstractmethod
    def select_gpu(
        self,
        request: Any,
        env: Any,
        eligible_gpu_ids: List[int],
    ) -> Optional[int]:
        """Choose a target GPU for a single request.

        Args:
            request: The arrived :class:`~simulation.request.InferenceRequest`
                to place. Policies may inspect priority, token lengths, etc.
            env: The simulation environment, for reading live GPU state.
            eligible_gpu_ids: Non-empty ascending list of GPU IDs that currently
                have queue capacity. Implementations must return one of these.

        Returns:
            The selected GPU ID, or ``None`` if the policy cannot place the
            request (the shared loop then stops dispatching this step).
        """
        raise NotImplementedError

    @staticmethod
    def _validate_environment(env: Any) -> None:
        """Verify that ``env`` exposes the scheduler-facing API.

        Args:
            env: The object passed to :meth:`schedule`.

        Raises:
            ValueError: If a required attribute or callable is missing.
        """
        for attr in ("get_arrived_requests", "get_gpus", "assign_request", "config"):
            if not hasattr(env, attr):
                raise ValueError(
                    f"Scheduler requires environment to expose '{attr}', "
                    f"but {type(env).__name__} does not"
                )
