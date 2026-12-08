"""Least Loaded baseline scheduler.

Assigns each arrived request to the eligible GPU with the smallest current
queue length. Ties are broken deterministically by the lowest GPU ID.

This policy intentionally uses queue length as its notion of "load" so that it
stays distinct from :class:`~schedulers.heuristic.HeuristicScheduler`, which
uses the richer :meth:`~simulation.gpu.GPU.load_score`.
"""

from typing import Any, List, Optional

from schedulers.base_scheduler import BaseScheduler


class LeastLoadedScheduler(BaseScheduler):
    """Select the GPU with the fewest waiting requests."""

    name = "least_loaded"

    def select_gpu(
        self,
        request: Any,
        env: Any,
        eligible_gpu_ids: List[int],
    ) -> Optional[int]:
        """Select the eligible GPU with the smallest queue length.

        Args:
            request: The request being placed (unused by this policy).
            env: The simulation environment, used to read per-GPU queues.
            eligible_gpu_ids: Ascending list of GPUs with queue capacity.

        Returns:
            The selected GPU ID, or ``None`` if no GPU is eligible.
        """
        if not eligible_gpu_ids:
            return None

        gpus = env.get_gpus()
        return min(
            eligible_gpu_ids,
            key=lambda gpu_id: (gpus[gpu_id].queue_length(), gpu_id),
        )
