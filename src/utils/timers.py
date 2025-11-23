from __future__ import annotations
import time
from typing import Callable, Tuple


def timeit(func: Callable, *args, **kwargs) -> Tuple[any, float]:
    t0 = time.perf_counter()
    res = func(*args, **kwargs)
    t1 = time.perf_counter()
    return res, t1 - t0