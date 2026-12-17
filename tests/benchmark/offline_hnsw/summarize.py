"""Summarize paired rounds and report speed including the query planner."""

import csv
import sys
from collections import defaultdict
from statistics import median


def summarize(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if (
        not rows
        or len(
            {
                (r["index_sha256"], r["ef"], r["count"], r["k"], r["threads"])
                for r in rows
            }
        )
        != 1
    ):
        raise ValueError("expected one experiment")
    data = defaultdict(dict)
    for r in rows:
        if r["trial"] in data[r["policy"]]:
            raise ValueError("duplicate trial")
        data[r["policy"]][r["trial"]] = r
    if not set(data) == {"single", "fifo", "similar"} or not all(
        d.keys() == data["fifo"].keys() for d in data.values()
    ):
        raise ValueError("unpaired trials")
    for policy, d in data.items():

        def series(key, group=d):
            return [float(r[key]) for r in group.values()]

        vps = series("vectors_s")
        print(
            policy,
            "median",
            median(vps),
            "range",
            min(vps),
            max(vps),
            "plan_ms",
            median(series("planning_ms")),
            "recall",
            median(series("recall")),
            "cosine",
            next(iter(d.values()))["mean_cos"],
        )
        print(
            "search and reorder only",
            round(
                median(
                    [
                        float(r["count"])
                        / (float(r["wall_s"]) - float(r["planning_ms"]) / 1000)
                        for r in d.values()
                    ]
                ),
                2,
            ),
        )
    ratios = [
        float(data["fifo"][t]["wall_s"]) / float(data["similar"][t]["wall_s"])
        for t in data["fifo"]
    ]
    print(
        "paired similar/fifo throughput",
        [round(x, 4) for x in ratios],
        "median",
        round(median(ratios), 4),
    )
    print(
        "same IDs and scores",
        all(r["same_ids"] == r["same_scores"] == "True" for r in rows),
    )
    print("ndis per round", sorted({int(r["ndis"]) for r in rows}))
    print("nhops per round", sorted({int(r["nhops"]) for r in rows}))


if __name__ == "__main__":
    summarize(sys.argv[1])
