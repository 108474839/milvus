# Mixed Search on stock Milvus

Supporting data for [milvus-io/milvus#57068](https://github.com/milvus-io/milvus/issues/57068). The server used the [official master build at 1b825f65ee](https://github.com/milvus-io/milvus/commit/1b825f65ee2d7a947a21c1adb34f93bce2374ea4). This branch contains only the reproduction material.

[Download Milvus-57068-Repro.zip](Milvus-57068-Repro.zip?raw=true) (720 KiB). The archive includes 18 trial records, the analysis script and an optional live replay. To verify the recorded data on Linux, use Python 3.12 with its standard library.

```sh
echo '6194f4f01ed26c71c43e25253e684cb7d1d7e67402bde10110f3b24cfbda26c1  Milvus-57068-Repro.zip' | sha256sum -c -
unzip Milvus-57068-Repro.zip -d mixed-search
cd mixed-search
sha256sum -c SHA256SUMS
python3 check.py > checked.csv
diff -u summary.csv checked.csv
```

## Reading the results

The same 1,080 foreground queries ran in each trial. The foreground rate was 64, 232 and 64 requests/s for three seconds each. Two background producers used separate SDK clients, each with up to two requests in flight. Runs shared one HNSW_SQ index over 1,183,514 normalized GloVe vectors with six segments. The standalone server had six logical CPUs and the load generator had three.

Start with the `only` and `fixed2` rows. These rows had no client drops or RPC failures. Each cell below is a median of three trials.

| Client threads | Background | Foreground P99 (ms) | SDK P99 (ms) | Mean QN search task wait (ms) | Background vectors/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 12 | Off | 28.5 | 28.2 | 0.15 | — |
| 12 | NQ 2 | 163.5 | 78.2 | 5.02 | 255 |
| 48 | Off | 39.0 | 27.6 | 0.11 | — |
| 48 | NQ 2 | 97.8 | 97.7 | 5.22 | 254 |

Foreground latency includes client scheduling delay. The QueryNode wait metric covers both workloads. The two thread counts were tested at different times. The `fixed8` cases illustrate client saturation and include local drops. These short runs demonstrate interference without establishing a single cause.

The archive README describes measurement boundaries, the original run order and how to rerun the fixed workloads in an isolated environment. The streamlined replay driver was smoke-tested with a stub. The numbers above were recomputed from the original Milvus runs.
