import tempfile
import unittest
from pathlib import Path

import numpy as np

from worker import execute, plan, read_input


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = np.random.default_rng(33).normal(size=(35, 7)).astype("f")
        self.x[:, 0] = np.arange(len(self.x))
        self.keys = np.arange(len(self.x))[::-1]
        self.seen = []

    def search(self, x, k):
        ids = x[:, 0].astype("int64")
        self.seen.extend(ids)
        return ids[:, None], x[:, :1]

    def job(self, fn, version=1):
        return execute(self.x, self.keys, self.root, version, fn, "similar", 4, 13, 1)

    def test_failure(self):
        def interrupted(x, k):
            if self.seen:
                raise TimeoutError()
            return self.search(x, k)

        with self.assertRaises(TimeoutError):
            self.job(interrupted)
        self.assertFalse((self.root / "results.npz").exists())
        with self.assertRaises(ValueError):
            self.job(self.search, 2)
        self.assertEqual(self.job(self.search)["state"], "done")
        self.assertEqual(sorted(self.seen), list(range(len(self.x))))
        self.assertEqual(self.job(self.search)["new_calls"], 0)
        with np.load(self.root / "results.npz") as z:
            np.testing.assert_array_equal(z["qid"], self.keys)
            np.testing.assert_array_equal(z["ids"][:, 0], self.x[:, 0])
            np.testing.assert_array_equal(z["scores"][:, 0], self.x[:, 0])

    def test_pause(self):
        def slow(x, k):
            (self.root / "PAUSE").touch()
            return self.search(x, k)

        self.assertEqual(self.job(slow)["completed_batches"], 1)
        self.assertFalse((self.root / "results.npz").exists())
        (self.root / "PAUSE").unlink()
        self.assertEqual(self.job(self.search)["state"], "done")

    def test_invalid_response(self):
        with self.assertRaises(ValueError):
            self.job(lambda x, k: self.search(x[:1], k))
        self.assertFalse(list(self.root.glob("batch-*.npz")))

    def test_bad_key(self):
        p = self.root / "bad.npz"
        np.savez(p, q=self.x, qid=np.zeros(len(self.x), dtype=int))
        with self.assertRaises(ValueError):
            read_input(p)

    def test_plan(self):
        for mode in ("similar", "fifo"):
            for n in range(1, 36):
                chunks = plan(self.x[:n], mode, 3, 10)
                self.assertTrue(all(0 < len(ix) <= 3 for ix in chunks))
                np.testing.assert_array_equal(
                    np.sort(np.concatenate(chunks)), np.arange(n)
                )

    def test_lock(self):
        def reenter(x, k):
            with self.assertRaises(BlockingIOError):
                self.job(self.search)
            return self.search(x, k)

        self.job(reenter)


if __name__ == "__main__":
    unittest.main()
