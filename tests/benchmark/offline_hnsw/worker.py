"""Single-host offline search. One immutable input and index per job."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from admission import LatencyGate, dispatch


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, **values):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **values)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def plan(q, policy, batch, window):
    """Balanced cosine bisection inside each window. Never changes q itself."""
    if policy not in ("fifo", "similar") or batch < 1 or window < batch:
        raise ValueError("invalid plan")
    out = []
    for offset in range(0, len(q), window):
        x = q[offset : offset + window]
        if policy == "similar":
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

            def split(ids, x=x):
                if len(ids) <= batch:
                    return ids
                v = x[ids]
                # Two distant pivots, then one balanced centroid refinement.
                a = v[np.argmin(v @ v[0])]
                b = v[np.argmin(v @ a)]
                mid = len(ids) // 2
                order = np.argsort(v @ (a - b), kind="stable")
                axis = v[order[mid:]].mean(0) - v[order[:mid]].mean(0)
                ranked = ids[np.argsort(v @ axis, kind="stable")]
                return np.concatenate((split(ranked[:mid]), split(ranked[mid:])))

            ids = split(np.arange(len(x)))
        else:
            ids = np.arange(len(x))
        out.extend(offset + ids[i : i + batch] for i in range(0, len(x), batch))
    return out


def read_input(path):
    with np.load(path, allow_pickle=False) as data:
        q = np.ascontiguousarray(data["q"], dtype=np.float32)
        keys = data["qid"] if "qid" in data else np.arange(len(q))
    if q.ndim != 2 or min(q.shape) < 1 or not np.isfinite(q).all():
        raise ValueError("expected finite nonempty query matrix")
    if (
        keys.shape != (len(q),)
        or keys.dtype.kind not in "iuUS"
        or len(np.unique(keys)) != len(q)
    ):
        raise ValueError("expected unique integer/string qid")
    return q, keys


def check(ids, scores, n, k):
    if ids.shape != (n, k) or scores.shape != ids.shape or ids.dtype.kind != "i":
        raise ValueError("bad response shape or primary key type")
    if (
        not np.isfinite(scores).all()
        or np.any(ids == -1)
        or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
    ):
        raise ValueError("missing, duplicate or invalid result")


def execute(
    q,
    keys,
    root,
    identity,
    search,
    policy,
    batch,
    window,
    k,
    budget=0,
    *,
    concurrency=1,
    gate=None,
):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = json.dumps(
            {
                "identity": identity,
                "policy": policy,
                "batch": batch,
                "window": window,
                "k": k,
                "n": len(q),
                "format": 1,
            },
            sort_keys=True,
        )
        manifest = root / "plan.npz"
        if manifest.exists():
            with np.load(manifest) as meta:
                if str(meta["config"]) != cfg:
                    raise ValueError(
                        "job fingerprint changed; use a new output directory"
                    )
                jobs = np.split(meta["order"], meta["cuts"])
        else:
            if list(root.glob("*.npz")):
                raise ValueError("orphaned output; use an empty directory")
            jobs = plan(q, policy, batch, window)
            atomic(
                manifest,
                config=cfg,
                order=np.concatenate(jobs),
                cuts=np.cumsum([len(ix) for ix in jobs])[:-1],
            )
        if not np.array_equal(np.sort(np.concatenate(jobs)), np.arange(len(q))):
            raise ValueError("invalid plan")
        ids = np.empty((len(q), k), np.int64)
        scores = np.empty((len(q), k), np.float32)
        pending = []
        for j, ix in enumerate(jobs):
            dest = root / f"batch-{j:06d}.npz"
            if not dest.exists():
                pending.append(j)
                continue
            with np.load(dest) as z:
                if not np.array_equal(z["ix"], ix):
                    raise ValueError("mismatched checkpoint")
                got, sim = z["ids"], z["scores"]
                check(got, sim, len(ix), k)
                ids[ix], scores[ix] = got, sim

        calls = 0

        def stop():
            return (root / "PAUSE").exists() or (
                budget > 0 and time.monotonic() - start >= budget
            )

        def run(j):
            return search(q[jobs[j]], k)

        def commit(j, result):
            nonlocal calls
            ix = jobs[j]
            got, sim = result
            check(got, sim, len(ix), k)
            atomic(root / f"batch-{j:06d}.npz", ix=ix, ids=got, scores=sim)
            ids[ix], scores[ix] = got, sim
            calls += 1

        if pending:
            dispatch(pending, run, commit, stop, concurrency, gate)
        if calls < len(pending):
            return {
                "state": "paused",
                "completed_batches": len(jobs) - len(pending) + calls,
                "new_calls": calls,
            }
        atomic(root / "results.npz", qid=keys, ids=ids, scores=scores)
        return {
            "state": "done",
            "queries": len(q),
            "batches": len(jobs),
            "new_calls": calls,
            "seconds": round(time.monotonic() - start, 4),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("out")
    p.add_argument("--policy", choices=["fifo", "similar"], default="fifo")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--window", type=int, default=4096)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--ef", type=int, default=256)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument(
        "--budget",
        type=float,
        default=0,
        help="soft seconds per invocation; zero disables",
    )
    p.add_argument(
        "--concurrency", type=int, default=1, help="maximum in-flight offline batches"
    )
    p.add_argument(
        "--online-stats", type=Path, help="foreground window JSON, refreshed atomically"
    )
    p.add_argument("--target-ms", type=float, help="foreground p99 stop threshold")
    p.add_argument(
        "--max-age", type=float, default=3.0, help="maximum window age in seconds"
    )
    backend = p.add_mutually_exclusive_group(required=True)
    backend.add_argument("--index")
    backend.add_argument("--collection")
    p.add_argument("--snapshot", help="immutable collection generation label")
    p.add_argument("--field", default="v")
    p.add_argument("--filter", default="")
    p.add_argument("--metric", choices=["IP", "COSINE", "L2"], default="IP")
    a = p.parse_args()
    if (
        min(a.k, a.threads, a.batch, a.concurrency) < 1
        or a.ef < a.k
        or a.window < a.batch
        or not np.isfinite(a.budget)
        or a.budget < 0
    ):
        p.error("require positive counts, ef >= k, window >= batch and budget >= 0")
    if (a.online_stats is None) != (a.target_ms is None):
        p.error("use --online-stats and --target-ms together")
    gate = (
        LatencyGate(a.online_stats, a.target_ms, a.max_age) if a.online_stats else None
    )
    if gate is not None:
        logging.basicConfig()
        logging.getLogger("admission").setLevel(logging.INFO)
    q, keys = read_input(a.input)
    identity = {"data": digest(a.input), "ef": a.ef}
    if a.index:
        if a.filter or a.metric != "IP":
            p.error("local backend supports unfiltered IP only")
        import faiss

        index = faiss.read_index(a.index)
        if index.d != q.shape[1] or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            p.error("incompatible IP index")
        index.hnsw.efSearch = a.ef
        identity.update(graph=digest(a.index), faiss=faiss.__version__)

        def search(v, k):
            faiss.omp_set_num_threads(a.threads)
            d, i = index.search(v, k)
            return i, d
    else:
        if not a.snapshot:
            p.error("supply --snapshot and use a frozen collection")
        from pymilvus import MilvusClient

        uri = os.environ["MILVUS_URI"]
        db = os.getenv("MILVUS_DB", "default")
        client = MilvusClient(
            uri=uri, token=os.getenv("MILVUS_TOKEN", ""), db_name=db, timeout=30
        )
        identity.update(
            endpoint=hashlib.sha256(uri.encode()).hexdigest(),
            db=db,
            collection=a.collection,
            snapshot=a.snapshot,
            field=a.field,
            predicate=a.filter,
            metric=a.metric,
        )

        def search(v, k):
            hits = client.search(
                collection_name=a.collection,
                data=v.tolist(),
                limit=k,
                anns_field=a.field,
                filter=a.filter,
                timeout=90,
                search_params={"metric_type": a.metric, "params": {"ef": a.ef}},
            )
            return (
                np.asarray([[r["id"] for r in row] for row in hits], dtype=np.int64),
                np.asarray(
                    [[r["distance"] for r in row] for row in hits], dtype=np.float32
                ),
            )

    try:
        summary = execute(
            q,
            keys,
            a.out,
            identity,
            search,
            a.policy,
            a.batch,
            a.window,
            a.k,
            a.budget,
            concurrency=a.concurrency,
            gate=gate,
        )
        print(json.dumps(summary))
        if summary["state"] != "done":
            raise SystemExit(75)
    finally:
        if a.collection:
            client.close()


if __name__ == "__main__":
    main()
