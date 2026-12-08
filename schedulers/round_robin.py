"""Round Robin baseline scheduler.

Assigns arrived requests to GPUs in a fixed circular order. The scheduler keeps
a single cursor across the ordered GPU list and, for each new request, selects
the first GPU at or after the cursor that currently has queue capacity. The
cursor then advances past the selected GPU, so consecutive requests rotate over
the cluster in a deterministic sequence.
"""

from typing import Any, List, Optional

from schedulers.base_scheduler import BaseScheduler


class RoundRobinScheduler(BaseScheduler):
    """Deterministic Round Robin GPU selection.

    Attributes:
        _cursor: Index into the sorted GPU list of the next GPU to consider.
    """

    name = "round_robin"

    def __init__(self) -> None:
        """Initialize the cursor at the first GPU."""
        self._cursor: int = 0

    def reset(self) -> None:
        """Reset the rotation cursor to the first GPU."""
        self._cursor = 0

    def select_gpu(
        self,
        request: Any,
        env: Any,
        eligible_gpu_ids: List[int],
    ) -> Optional[int]:
        """Select the next eligible GPU in cyclic order.

        Starting at the internal cursor, the policy scans the sorted list of all
        cluster GPUs once (wrapping around) and returns the first GPU that is in
        ``eligible_gpu_ids``. The cursor is advanced past the chosen GPU so the
        following request starts from the next GPU. Full GPUs are skipped.

        Args:
            request: The request being placed (unused by this policy).
            env: The simulation environment, used to enumerate all GPUs.
            eligible_gpu_ids: Ascending list of GPUs with queue capacity.

        Returns:
            The selected GPU ID, or ``None`` if none of the GPUs are eligible.
        """
        gpu_ids = sorted(env.get_gpus().keys())
        if not gpu_ids:
            return None

        eligible = set(eligible_gpu_ids)
        count = len(gpu_ids)
        for offset in range(count):
            index = (self._cursor + offset) % count
            gpu_id = gpu_ids[index]
            if gpu_id in eligible:
                self._cursor = (index + 1) % count
                return gpu_id
        return None
