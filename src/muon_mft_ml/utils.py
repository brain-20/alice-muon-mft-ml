from __future__ import annotations

import time
from contextlib import contextmanager
from collections import defaultdict
from typing import Dict, Iterator


class TimerBook:
    """Small helper to time named pipeline steps."""

    def __init__(self) -> None:
        self.t: Dict[str, float] = defaultdict(float)

    @contextmanager
    def timeit(self, key: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[key] += (time.perf_counter() - t0)

    def summary(self) -> str:
        items = sorted(self.t.items(), key=lambda kv: kv[1], reverse=True)
        total = sum(v for _, v in items)
        w = max([len(k) for k, _ in items] + [10])
        lines = []
        lines.append("\n" + "=" * 90)
        lines.append("TIMING SUMMARY")
        lines.append("=" * 90)
        for k, v in items:
            lines.append(f"{k:<{w}} : {v:10.3f} s  ({v/60.0:7.2f} min)")
        lines.append("-" * 90)
        lines.append(f"{'TOTAL':<{w}} : {total:10.3f} s  ({total/60.0:7.2f} min)")
        lines.append("=" * 90 + "\n")
        return "\n".join(lines)
