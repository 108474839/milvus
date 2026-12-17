import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from admission import LatencyGate, dispatch
from worker import execute


class GateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "stats.json"
        self.gate = LatencyGate(self.path, 100)

    def send(self, stamp, p99=20, *, errors=0, requests=100, now=None):
        self.path.write_text(
            json.dumps(
                {
                    "timestamp": stamp,
                    "p99_ms": p99,
                    "requests": requests,
                    "errors": errors,
                }
            )
        )
        return self.gate.capacity(3, stamp if now is None else now)

    def test_hysteresis(self):
        self.assertEqual(
            [self.send(i) for i in (1, 1, 2, 3, 4, 5, 6, 7, 8)],
            [0, 0, 1, 1, 2, 2, 3, 3, 3],
        )
        self.assertEqual(self.send(9, 80), 1)
        self.assertEqual(self.send(9, 80), 1)
        self.assertEqual(self.send(10, 100), 0)
        self.assertEqual(self.send(11), 0)
        self.assertEqual(self.send(12), 1)
        self.assertEqual(self.send(13, errors=1), 0)

    def test_no_blind_restart(self):
        self.assertEqual(self.gate.capacity(3, 0), 0)
        self.send(1)
        self.assertEqual(self.send(2), 1)
        self.assertEqual(self.send(2, now=6), 0)
        self.assertEqual(self.send(7), 0)
        self.assertEqual(self.send(8), 1)
        self.assertEqual(self.send(14), 0)
        self.assertEqual(self.send(15), 1)
        self.assertEqual(self.send(14, now=15), 0)
        self.assertEqual(self.send(15), 0)
        self.assertEqual(self.send(17, now=16), 0)

    def test_backlog_stops_even_before_the_next_window(self):
        self.send(1)
        self.assertEqual(self.send(2), 1)
        sample = json.loads(self.path.read_text())
        sample["backlogged"] = True
        self.path.write_text(json.dumps(sample))
        self.assertEqual(self.gate.capacity(3, 2), 0)
        self.assertEqual(self.gate.reason, "backlog")
        self.assertEqual(self.send(2), 0)
        self.assertEqual(self.send(3), 0)
        self.assertEqual(self.send(4), 1)

    def test_full_pool_observes_backlog_before_refill(self):
        # The first job owns the only slot until the dispatcher sees pressure.
        # Keep the signal present through the next poll, then overwrite it.
        observed = threading.Event()
        self.send(1)
        self.send(2)
        gate = Mock()
        committed = []
        recovery = []

        def capacity(ceiling):
            if not committed:
                limit = self.gate.capacity(ceiling, now=3)
                if self.gate.reason == "backlog":
                    observed.set()
                return limit
            limit = self.send(4 + len(recovery))
            recovery.append(limit)
            return limit

        def run(job):
            if job == 0:
                tmp = self.path.with_suffix(".tmp")
                sample = json.loads(self.path.read_text())
                sample.update(timestamp=3, backlogged=True)
                tmp.write_text(json.dumps(sample))
                tmp.replace(self.path)
                if not observed.wait(3):
                    raise TimeoutError("no feedback poll while full")

        gate.capacity.side_effect = capacity
        dispatch(
            range(2),
            run,
            lambda j, _: committed.append(j),
            lambda: False,
            concurrency=1,
            gate=gate,
            poll=0.001,
        )
        self.assertEqual(recovery, [0, 1])
        self.assertEqual(committed, [0, 1])

    def test_bad_samples(self):
        for payload in ("{", "null", "[]", "{}"):
            self.path.write_text(payload)
            self.assertEqual(self.gate.capacity(1), 0)
        for p99 in (True, "0", -1, float("nan"), float("inf"), 10**400):
            self.assertEqual(self.send(1, p99), 0)
        self.assertEqual(self.send(2, requests=0), 0)
        self.assertEqual(self.send(3, errors=-1), 0)
        with self.assertRaises(ValueError):
            LatencyGate(self.path, float("nan"))


class DispatchTests(unittest.TestCase):
    def test_pause_drains_out_of_order(self):
        release_first = threading.Event()
        committed = []

        def run(job):
            if job == 0 and not release_first.wait(3):
                raise TimeoutError()
            return job + 10

        def commit(job, value):
            committed.append((job, value))
            release_first.set()

        dispatch(range(12), run, commit, lambda: bool(committed), 2)
        self.assertEqual(committed, [(1, 11), (0, 10)])

    def test_backoff_and_resume(self):
        gate = Mock()
        # Full-pool polls may repeat a window while a worker is running.
        limits = iter([0, 0, 1, 0, 1])
        gate.capacity.side_effect = lambda _: next(limits, 1)
        commits = []
        dispatch(
            range(3),
            lambda i: i,
            lambda i, v: commits.append((i, v)),
            lambda: False,
            1,
            gate,
            poll=0.001,
        )
        self.assertEqual(commits, [(0, 0), (1, 1), (2, 2)])
        self.assertGreaterEqual(gate.capacity.call_count, 6)

    def test_fault_with_hole_in_checkpoints(self):
        # Complete batch 1 first, then fail batch 0 after 1 was checkpointed.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = np.arange(6, dtype=np.float32)[:, None]
            keys = np.arange(6)[::-1]

            def ok(rows, k):
                return rows.astype(np.int64), rows

            def fault(rows, k):
                if rows[0, 0] == 0:
                    if not released.wait(3):
                        raise TimeoutError()
                    raise RuntimeError("offline failure")
                return ok(rows, k)

            released = threading.Event()

            def admission(_):
                if (root / "batch-000001.npz").exists():
                    released.set()
                    return 0
                return 2

            gate = Mock()
            gate.capacity.side_effect = admission
            with self.assertRaisesRegex(RuntimeError, "offline failure"):
                execute(x, keys, root, "a", fault, 1, 6, 1, concurrency=2, gate=gate)
            self.assertFalse((root / "results.npz").exists())
            self.assertTrue((root / "batch-000001.npz").exists())
            resumed = execute(x, keys, root, "a", ok, 1, 6, 1, concurrency=3)
            self.assertEqual(resumed["new_calls"], 5)
            with np.load(root / "results.npz") as z:
                np.testing.assert_array_equal(z["qid"], keys)
                np.testing.assert_array_equal(z["ids"], x)
            self.assertEqual(
                execute(x, keys, root, "a", ok, 1, 6, 1, gate=gate)["new_calls"],
                0,
            )

    def test_budget_while_waiting(self):
        with tempfile.TemporaryDirectory() as tmp:
            gate = LatencyGate(Path(tmp) / "missing", 100)
            x = np.zeros((2, 3))
            result = execute(
                x,
                np.arange(2),
                tmp,
                "a",
                self.fail,
                1,
                2,
                1,
                budget=0.02,
                gate=gate,
            )
            self.assertEqual(
                result, {"state": "paused", "completed_batches": 0, "new_calls": 0}
            )
