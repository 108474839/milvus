# Offline HNSW replay

This single-host Python runner defaults to one read-only search batch at a time.
It compares FIFO batching with balanced cosine splits within each window.
Both policies search the same index and restore the original query order.
Grouping is an experiment. It makes no assumption about graph traversal reuse.

## Local smoke test

Run from this directory on Linux with Python 3.12. The demo uses a temporary
Faiss HNSW-SQ8 index, compares ordered IDs and scores, and replays a completed job.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v
python demo.py
```

## Read from a Milvus master build

Use a dedicated, already loaded immutable collection. Install the same PyMilvus
client selected by this checkout's Python tests. Set MILVUS_URI, and optionally
MILVUS_TOKEN and MILVUS_DB, in the environment. Use a read-only account.

```sh
grep -E '^(--find-links |pymilvus==)' ../../python_client/requirements.txt | python -m pip install -r /dev/stdin
python worker.py input.npz job-fifo --collection frozen_v1 --snapshot v1 \
  --field v --metric IP --policy fifo --batch 16 --k 100 --ef 256
```

Create the input with `np.savez("input.npz", q=vectors, qid=unique_ids)`.
Use finite float32 rows in the collection's dimension. Optional qid values
must be unique integers or strings. The default is the original row number.
Use one access scope, metric, filter and dataset generation per job.
For IP, normalize queries only if the benchmark calls for it. Each query must
return K distinct integer primary keys. The runner reserves -1 for missing IDs.

The snapshot label participates in checkpoint validation. It cannot freeze a
live collection or pin a server timestamp. Keep the input and index immutable.
Keep job directories private because they contain filter expressions and results.

## Resume and compare

Each job saves its plan and atomically publishes a checkpoint per completed
batch. The final results.npz contains qid, ids and scores in input order.
A nonblocking file lock excludes another runner from the same job directory.
Create job-fifo/PAUSE to stop new batches and drain active calls (exit 75
if unfinished). Remove it and repeat the same command to resume. Optionally supply --budget in seconds
for a soft execution budget. A failed or interrupted uncommitted batch may
run again. Use a new directory when changing inputs or search parameters.
The input and full output matrices must fit in memory.

To test similarity grouping, change only --policy to similar and use a fresh
job directory. Compare identical snapshots, batch sizes and search parameters.
Use the local benchmark below to isolate search from checkpoint I/O.

## GloVe-100 replay with Faiss

```sh
curl -fsSL https://ann-benchmarks.com/glove-100-angular.hdf5 -o glove.h5
OMP_NUM_THREADS=6 python prepare.py glove.h5
python compare.py --output trials.csv
python summarize.py trials.csv
python worker.py queries.npz job --index graph.faiss --policy similar --batch 16
python overlap.py
```

Preparation verifies the dataset hash and normalizes vectors for inner product.
Reuse one saved graph across trials because parallel construction can vary.
The comparison rotates three policies over six rounds. Timings include planning,
gather, search and reordering, excluding graph construction, checkpoint I/O and
recall evaluation. The overlap script counts repeated result IDs within batches.
It does not measure visited nodes or hardware cache misses.

## Foreground-aware offline admission

With only `--concurrency N`, the worker runs at most N batches concurrently.
To adapt, supply an atomic local metrics file from an external foreground monitor.
Use a separate directory for each job, and only allow the designated monitor
to write the metrics file. The worker never samples Milvus internals.

```sh
python worker.py input.npz job-adaptive --collection frozen_v1 --snapshot v1 \
  --field v --batch 8 --concurrency 3 --online-stats /tmp/example/foreground.json \
  --target-ms 12 --max-age 3 --budget 1800
```

For each fresh observation, write JSON to a sibling temporary file and
rename it over the previous file. Use a strictly increasing Unix timestamp
in seconds for the end of the measurement window. Example producer code:

```python
import json
import time
from pathlib import Path

path = Path("/tmp/example/foreground.json")
path.parent.mkdir(parents=True, exist_ok=True)
sample = dict(timestamp=time.time(), requests=250, errors=0,
              p99_ms=5.4, backlogged=False)
tmp = path.with_suffix(".tmp")
tmp.write_text(json.dumps(sample))
tmp.replace(path)
```

- Use measured online values. Send `backlogged: true` immediately when a queue
  forms, and keep it set through the end of that window. The field is optional.
- Admission starts at zero. Missing, stale, future, reversed, empty or invalid
  observations, a backlog, any errors or P99 at or above the target prevent new
  starts. An observation gap beyond max age resets recovery.
- Each new window at 80–100% of target halves the limit, rounding down. Two
  fresh consecutive windows below 80% add one slot up to the configured cap.
  Re-reading a window cannot add slots. Use a positive budget to bound waiting
  when the producer stops. Without a budget the worker can wait indefinitely.
- Pause and overload cannot preempt a running call. The dispatcher never
  enqueues more calls than admitted. It alone commits completed batches,
  including out-of-order completions. On failure it waits for local calls
  to return. Uncommitted work may be retried. A client timeout cannot confirm
  that remote execution stopped.
- Admission is local to one job. The threshold is a control signal, not a
  guaranteed SLO. Cap aggregate demand separately across multiple jobs.
  Faiss uses --threads per in-flight call. Avoid oversubscribing the host.
  Existing serial checkpoints can be resumed with a different concurrency cap.

## Mixed-load experiment

After GloVe preparation, run on an isolated machine. Pick two allowed CPUs.
The following is a local Faiss contention experiment, independent of Milvus.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0,1 python mixed.py \
  --rounds 3 --steps 6 --window 0.5 --low 200 --high 700 \
  --workers 3 --cap 3 --batch 8 --target-ms 12 > mixed.jsonl
```

Each round rotates the order of online-only, fixed-cap, P99 feedback and P99
plus backlog feedback. Three phases send single-vector arrivals at low, high
and low rates. Arrival times are independent of responses. Foreground and
background read separate query slices on the same graph. The background
uses the worker dispatcher with an unlimited stream of batches and no
checkpoint I/O. In guarded mode the client reports a backlog as soon as
unfinished online calls outnumber its foreground workers.

Every JSON line contains one run. Latency starts at the scheduled arrival
and includes client queueing. Window feedback counts unfinished calls at
their age so far. Final P99 uses actual completion times, including drain.
Offline throughput counts only batches completed within the schedule.
The benchmark holds request futures for the trial and is intended for short
local runs. Adjust the rates to the measured hardware capacity.
