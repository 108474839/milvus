"""Count repeated result IDs, without inferring which graph nodes were read."""

import numpy as np

from worker import plan


def overlap(results, batches):
    total = results.size
    distinct = sum(np.unique(results[b]).size for b in batches)
    return 1 - distinct / total


if __name__ == "__main__":
    with np.load("queries.npz") as z, np.load("job/results.npz") as r:
        np.testing.assert_array_equal(z["qid"], r["qid"])
        for policy in ("fifo", "similar"):
            batches = plan(z["q"], policy, 16, 4096)
            for k in (10, 100):
                print(
                    policy,
                    k,
                    "exact duplicate share",
                    round(overlap(z["truth"][:, :k], batches), 6),
                    "ANN duplicate share",
                    round(overlap(r["ids"][:, :k], batches), 6),
                )
