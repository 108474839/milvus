"""Time only planning, searching and reassembly. No disk writes in timed region."""

import argparse
import csv
import hashlib
from time import perf_counter as now

import faiss
import numpy as np

from worker import digest, plan


def compare(index, data, count, rounds, ef, k, batch, threads, output):
    faiss.omp_set_num_threads(threads)
    graph = faiss.read_index(index)
    graph.hnsw.efSearch = ef
    with np.load(data) as z:
        q, truth, warm = z["q"][:count], z["truth"][:count, :k], z["warm"]
    assert len(q) == count and truth.shape == (count, k) and 0 < k <= ef
    cases = [("single", 1), ("fifo", batch), ("similar", batch)]
    i_hash = digest(index)
    graph.search(warm, k)
    reference = None
    with open(output, "x", newline="") as f:
        for trial in range(rounds):
            order = cases[trial % 3 :] + cases[: trial % 3]
            if trial // 3 % 2:
                order = order[::-1]
            for policy, size in order:
                graph.search(warm, k)
                faiss.cvar.hnsw_stats.reset()
                t = now()
                chunks = plan(q, "fifo" if size == 1 else policy, size, len(q))
                t1 = now()
                ids = np.empty((count, k), np.int64)
                scores = np.empty((count, k), np.float32)
                for ix in chunks:
                    scores[ix], ids[ix] = graph.search(q[ix], k)
                end = now()
                if reference is None:
                    reference = ids.copy(), scores.copy()
                recall = sum(np.intersect1d(a, b).size for a, b in zip(ids, truth)) / (
                    k * count
                )
                # Average of distinct pair cosines in the same batch, via the Gram sum.
                pairs = sum(len(ix) * (len(ix) - 1) for ix in chunks)
                affinity = (
                    (
                        sum(
                            np.square(q[ix].sum(0, dtype=np.float64)).sum() - len(ix)
                            for ix in chunks
                        )
                        / pairs
                    )
                    if pairs
                    else None
                )
                row = {
                    "trial": trial + 1,
                    "policy": policy,
                    "nq": size,
                    "count": count,
                    "threads": threads,
                    "k": k,
                    "ef": ef,
                    "calls": len(chunks),
                    "planning_ms": round((t1 - t) * 1000, 3),
                    "wall_s": round(end - t, 6),
                    "vectors_s": round(count / (end - t), 2),
                    "mean_cos": round(affinity, 5) if affinity is not None else "",
                    "recall": round(recall, 7),
                    "same_ids": np.array_equal(reference[0], ids),
                    "same_scores": np.array_equal(reference[1], scores),
                    "ndis": faiss.cvar.hnsw_stats.ndis,
                    "nhops": faiss.cvar.hnsw_stats.nhops,
                    "index_sha256": i_hash,
                    "result_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                }
                if not f.tell():
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(
                    trial + 1,
                    policy,
                    row["vectors_s"],
                    row["recall"],
                    row["same_ids"],
                    row["ndis"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--ef", type=int, default=256)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", default="trials.csv")
    compare("graph.faiss", "queries.npz", **vars(p.parse_args()))
