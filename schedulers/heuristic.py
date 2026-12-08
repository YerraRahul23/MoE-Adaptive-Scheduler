"""Heuristic baseline scheduler.

Assigns each arrived request to the eligible GPU with the lowest
:meth:`~simulation.gpu.GPU.load_score`. Ties are broken deterministically by
the lowest GPU ID.

The score combines utilization, KV cache pressure, expert workload, and queue
pressure. It is reused verbatim from the GPU model rather than reimplemented
here, so the weighting stays defined in exactly one place.
"""

from typing import Any, List, Optional

from schedulers.base_scheduler import BaseScheduler


class HeuristicScheduler(BaseScheduler):
    """Select the GPU with the lowest ``GPU.load_score()``."""

    name = "heuristic"

    def select_gpu(
        self,
        request: Any,
        env: Any,
        eligible_gpu_ids: List[int],
    ) -> Optional[int]:
        """Select the eligible GPU with the smallest load score.

        Args:
            request: The request being placed (unused by this policy).
            env: The simulation environment, used to read GPU load scores.
            eligible_gpu_ids: Ascending list of GPUs with queue capacity.

        Returns:
            The selected GPU ID, or ``None`` if no GPU is eligible.
        """
        if not eligible_gpu_ids:
            return None

        gpus = env.get_gpus()
        return min(
            eligible_gpu_ids,
            key=lambda gpu_id: (gpus[gpu_id].load_score(), gpu_id),
        )
