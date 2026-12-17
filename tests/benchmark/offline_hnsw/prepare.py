"""Build once. Use exactly the same graph for every run."""

import hashlib
import sys
import time
from pathlib import Path

import faiss
import h5py
import numpy as np


def main(path):
    with open(path, "rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4"
        ):
            raise ValueError("unexpected GloVe-100 file")
    with h5py.File(path) as f:
        base = f["train"][:]
        ids = np.random.default_rng(20261216).permutation(len(f["test"]))
        q = f["test"][:][ids]
        gt = f["neighbors"][:][ids]
    faiss.normalize_L2(base)
    faiss.normalize_L2(q)
    np.savez(
        "queries.npz",
        q=q[512:4608],
        truth=gt[512:4608],
        qid=ids[512:4608],
        warm=q[:128],
    )
    t = time.perf_counter()
    idx = faiss.index_factory(100, "HNSW16,SQ8", faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = 100
    idx.train(base[:100000])
    for start in range(0, len(base), 100000):
        idx.add(base[start : start + 100000])
        print(idx.ntotal, round(time.perf_counter() - t, 2), flush=True)
    faiss.write_index(idx, "graph.part")
    Path("graph.part").replace("graph.faiss")


if __name__ == "__main__":
    main(sys.argv[1])
