"""Admission for one offline job. Only the dispatcher owns the controller."""

import json
import logging
import math
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


class LatencyGate:
    """Read a single atomically refreshed window of foreground measurements."""

    def __init__(self, path, target_ms, max_age=3.0):
        if not all(finite(v) and v > 0 for v in (target_ms, max_age)):
            raise ValueError("target latency and max age must be positive and finite")
        self.path = Path(path)
        self.target_ms = target_ms
        self.max_age = max_age
        self.last = None
        self.limit = 0
        self.good = 0
        self.reason = "starting"

    def stop(self, reason):
        self.limit = self.good = 0
        self.reason = reason
        return 0

    def capacity(self, ceiling, now=None):
        try:
            sample = json.loads(self.path.read_bytes())
            stamp, p99 = sample["timestamp"], sample["p99_ms"]
            count, errors = sample["requests"], sample["errors"]
            backlogged = sample.get("backlogged", False)
            if type(backlogged) is not bool:
                return self.stop("invalid")
            if not (
                finite(stamp)
                and finite(p99)
                and p99 >= 0
                and type(count) is int
                and count > 0
                and type(errors) is int
                and errors >= 0
            ):
                return self.stop("invalid")
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            RecursionError,
        ):
            return self.stop("invalid")
        age = (time.time() if now is None else now) - stamp
        if not 0 <= age <= self.max_age or (
            self.last is not None and stamp < self.last
        ):
            return self.stop("stale")
        if self.last is not None and stamp - self.last > self.max_age:
            self.stop("gap")
        fresh = stamp != self.last
        self.last = stamp
        if backlogged:
            return self.stop("backlog")
        if errors or p99 >= self.target_ms:
            return self.stop("errors" if errors else "overload")
        if not fresh:
            return self.limit
        if p99 >= 0.8 * self.target_ms:
            self.limit //= 2
            self.good = 0
            self.reason = "slow"
        else:
            self.good += 1
            if self.good >= 2:
                self.limit = min(ceiling, self.limit + 1)
                self.good = 0
            self.reason = "healthy"
        return self.limit


def dispatch(jobs, run, commit, stop, concurrency=1, gate=None, poll=0.05):
    """Admit only available slots. Drain on pause. Checkpoint on the caller thread."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    jobs = iter(jobs)
    active = {}
    end = object()
    job = next(jobs, end)
    paused = False
    previous = None
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while True:
            for future in list(active):
                if future.done():
                    finished = active.pop(future)
                    commit(finished, future.result())
            if job is not end and not paused:
                paused = stop()
                # Keep sampling even at capacity. A healthy window could
                # overwrite a backlog signal before the next slot opens.
                if not paused:
                    limit = concurrency if gate is None else gate.capacity(concurrency)
                    if gate is not None and (limit, gate.reason) != previous:
                        previous = (limit, gate.reason)
                        logging.getLogger(__name__).info(
                            "offline limit=%d reason=%s in_flight=%d",
                            limit,
                            gate.reason,
                            len(active),
                        )
                    if len(active) < limit:
                        active[pool.submit(run, job)] = job
                        job = next(jobs, end)
                        continue
            if active:
                wait(active, timeout=poll, return_when=FIRST_COMPLETED)
            elif job is end or paused:
                return
            else:
                time.sleep(poll)
