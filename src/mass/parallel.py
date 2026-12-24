"""Run independent work at the same time.

Episodes and judgments wait for Tinker most of the time. Threads let many of
them wait at the same time, and one sampling client serves all of them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

__all__ = ["parallel_map"]

T = TypeVar("T")
R = TypeVar("R")


def parallel_map(function: Callable[[T], R], items: Sequence[T], max_workers: int) -> list[R]:
    """Apply ``function`` to each item and return the results in the sequence of the items.

    If a call raises an error, the function cancels the calls that did not
    start, waits for the calls that are in progress, and raises the first
    error.

    Args:
        function: The function to apply.
        items: The items.
        max_workers: The largest number of calls at the same time. With 1, the
            calls run one after the other in this thread.
    """
    if max_workers <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        futures = [pool.submit(function, item) for item in items]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise
