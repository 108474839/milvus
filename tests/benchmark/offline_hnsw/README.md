# Offline HNSW replay

This single-host Python runner defaults to one read-only search batch at a time.
Input windows are split into FIFO batches. Each result retains its query ID.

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
  --field v --metric IP --batch 16 --k 100 --ef 256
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

## GloVe-100 replay with Faiss

```sh
curl -fsSL https://ann-benchmarks.com/glove-100-angular.hdf5 -o glove.h5
OMP_NUM_THREADS=6 python prepare.py glove.h5
python worker.py queries.npz job --index graph.faiss --batch 16
```

Preparation verifies the dataset hash and normalizes vectors for inner product.
Reuse one saved graph across trials because parallel construction can vary.
