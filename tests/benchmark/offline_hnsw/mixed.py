"""Open-loop foreground and backlogged offline replay on one local Faiss graph."""

import argparse
import itertools
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np

from admission import LatencyGate, dispatch


def trial(index, online, offline, mode, args, directory):
    path = directory / "stats.json"
    gate = (
        LatencyGate(path, args.target_ms, args.window * 2)
        if mode in ("adaptive", "guarded")
        else None
    )
    done = threading.Event()
    completions = []
    windows = []
    requests = []
    pending = set()

    def publish(p99, n, backlogged):
        stat = {
            "timestamp": time.time(),
            "requests": n,
            "errors": 0,
            "p99_ms": float(p99),
            "backlogged": backlogged,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(stat))
        tmp.replace(path)

    def search(vectors):
        faiss.omp_set_num_threads(1)
        _, ids = index.search(vectors, args.k)
        if np.any(ids == -1):
            raise RuntimeError("incomplete top-k")
        return time.monotonic()

    def background(i):
        return search(offline[i % len(offline)])

    def record(_, finished):
        completions.append(finished)

    with (
        ThreadPoolExecutor(max_workers=args.workers) as clients,
        ThreadPoolExecutor(1) as driver,
    ):
        start = time.monotonic()
        task = None
        if mode != "online":
            task = driver.submit(
                dispatch,
                itertools.count(),
                background,
                record,
                done.is_set,
                args.cap,
                gate,
            )
        try:
            for w, rate in enumerate([args.low, args.high, args.low]):
                n = round(rate * args.window)
                for step in range(args.steps):
                    begin = start + (w * args.steps + step) * args.window
                    batch = []
                    warned = False
                    for j in range(n):
                        due = begin + j * args.window / n
                        delay = due - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                        row = len(requests) % len(online)
                        item = (due, clients.submit(search, online[row : row + 1]))
                        if mode == "guarded":
                            pending.add(item[1])
                            if len(pending) > args.workers:
                                pending = {f for f in pending if not f.done()}
                        # Signal pressure immediately. Keep the stop latched for
                        # this window even if the foreground backlog then drains.
                        if (
                            mode == "guarded"
                            and not warned
                            and len(pending) > args.workers
                        ):
                            warned = True
                            publish(0, j + 1, True)
                        requests.append(item)
                        batch.append(item)
                    boundary = begin + args.window
                    time.sleep(max(0, boundary - time.monotonic()))
                    # Outstanding requests contribute their age at the boundary.
                    # The final report uses the actual completion of every request.
                    observed = [
                        1000
                        * (
                            min(f.result(), boundary) - due
                            if f.done()
                            else boundary - due
                        )
                        for due, f in batch
                    ]
                    observed_p99 = float(np.percentile(observed, 99))
                    publish(observed_p99, n, warned)
                    windows.append((rate, begin, boundary, batch, observed_p99, warned))
                    if task and task.done():
                        task.result()
        finally:
            done.set()
        if task:
            task.result()
    latencies = [1000 * (f.result() - due) for due, f in requests]
    end = windows[-1][2]
    completed = sum(t <= end for t in completions)
    print(
        json.dumps(
            {
                "mode": mode,
                "requests": len(requests),
                "p99_ms": round(float(np.percentile(latencies, 99)), 3),
                "over_target": sum(t >= args.target_ms for t in latencies),
                "offline_vectors_s": round(args.batch * completed / (end - start), 2),
                "drained_batches": len(completions) - completed,
                "windows": [
                    {
                        "rate": rate,
                        "backlogged": warned,
                        "observed_ms": round(observed, 3),
                        "p99_ms": round(
                            float(
                                np.percentile(
                                    [1000 * (f.result() - due) for due, f in batch], 99
                                )
                            ),
                            3,
                        ),
                        "batches": sum(begin < t <= boundary for t in completions),
                    }
                    for rate, begin, boundary, batch, observed, warned in windows
                ],
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="graph.faiss")
    p.add_argument("--input", default="queries.npz")
    p.add_argument("--low", type=int, default=200)
    p.add_argument("--high", type=int, default=700)
    p.add_argument("--target-ms", type=float, default=12)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--cap", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--ef", type=int, default=256)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--window", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--rounds", type=int, default=1)
    args = p.parse_args()
    if (
        min(args.batch, args.k, args.workers, args.cap, args.rounds, args.steps) < 1
        or args.ef < args.k
        or not 0 < args.low <= args.high
        or not np.isfinite(args.window)
        or args.window <= 0
        or round(args.low * args.window) < 1
        or not 0 < args.target_ms < float("inf")
    ):
        p.error("use positive counts, nonempty windows, ef >= k and valid rates")
    index = faiss.read_index(args.index)
    index.hnsw.efSearch = args.ef
    with np.load(args.input) as z:
        q = z["q"]
    groups = len(q) // (2 * args.batch)
    if not groups:
        p.error("need at least two batches")
    online = q[: len(q) // 2]
    offline = q[-groups * args.batch :].reshape(groups, args.batch, -1)
    modes = ["online", "fixed", "adaptive", "guarded"]
    for _ in range(args.rounds):
        for mode in modes:
            with tempfile.TemporaryDirectory() as temp:
                faiss.omp_set_num_threads(1)
                index.search(online[:64], args.k)
                trial(index, online, offline, mode, args, Path(temp))
        modes = modes[1:] + modes[:1]


if __name__ == "__main__":
    main()
