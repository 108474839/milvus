"""Self-contained, reproducible smoke test with clustered synthetic vectors."""

import subprocess
import sys
import tempfile
from pathlib import Path

import faiss
import numpy as np


def main():
    rng = np.random.default_rng(11)
    faiss.omp_set_num_threads(1)

    def unit(x):
        x = np.ascontiguousarray(x, dtype="float32")
        faiss.normalize_L2(x)
        return x

    anchors = unit(rng.normal(size=(64, 64)))

    def sample(n):
        return unit(
            anchors[rng.integers(64, size=n)] + rng.normal(scale=0.07, size=(n, 64))
        )

    base, q = sample(8192), sample(257)
    idx = faiss.index_factory(64, "HNSW16,SQ8", faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = 64
    idx.train(base)
    idx.add(base)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        faiss.write_index(idx, str(root / "demo.faiss"))
        np.savez(root / "in.npz", q=q, qid=np.arange(len(q))[::-1])
        for policy in ("fifo", "similar", "similar"):
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().with_name("worker.py")),
                    "in.npz",
                    policy,
                    "--index",
                    "demo.faiss",
                    "--policy",
                    policy,
                    "--batch",
                    "16",
                    "--k",
                    "10",
                    "--ef",
                    "64",
                ],
                check=True,
                cwd=root,
            )
        with (
            np.load(root / "fifo/results.npz") as a,
            np.load(root / "similar/results.npz") as b,
        ):
            for key in ("qid", "ids", "scores"):
                np.testing.assert_array_equal(a[key], b[key])
        print("Two schedules returned identical rows, top-10 IDs and scores.")


if __name__ == "__main__":
    main()
