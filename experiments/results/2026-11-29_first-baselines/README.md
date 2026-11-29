# First CPU and GPU baselines, 29 November 2026

Run on hclserver2040max: 64 OpenMP threads (`OMP_PROC_BIND=close`), one NVIDIA A40 (device 0).
CPU = GAP delta-stepping (`third_party/gapbs`), GPU = `src/gpu/gpu_sssp.cuh` (Near-Far, one thread per vertex).
Run with an earlier version of `experiments/bench.sh` that tuned delta on `-g 20` only and reused it for the other generated graphs.
The road graph is GAP-road from SuiteSparse (full USA, directed), converted with `converter -wb`.

`results.csv`: 16 sources per row, all verified. Edges are undirected for generated graphs, directed for road.

## Delta sweeps (mean time in seconds)

Road, 4 sources:

| CPU d | 12500 | 25000 | 50000 | 100000 |
|---|---|---|---|---|
| s | 0.28373 | **0.18254** | 0.18807 | 0.23600 |

| GPU d | 50000 | 200000 | 800000 | 3200000 |
|---|---|---|---|---|
| s | 1.17028 | 0.85326 | **0.78528** | 2.70345 |

Kronecker follow-up checks, 8 sources, not verified:

| run | d=1 | d=2 | d=4 | d=8 | d=16 | d=64 |
|---|---|---|---|---|---|---|
| CPU `-g 23` | **0.13759** | | 0.15002 | | 0.21547 | 0.33625 |
| GPU `-g 20` | 0.11231 | 0.10559 | 0.09689 | **0.08949** | 0.09769 | |
| GPU `-g 23` | | | **0.45297** | | 0.49406 | 0.55376 |

CPU `-g 23` with GAP's default delta: 0.13640.

## Takeaways

- The `cpu,-g 23` row in results.csv used d=64 and is about 2.5x too slow; d=1 gives 0.138 s. Delta must be tuned per graph and per device (the current bench.sh does this).
- At each device's best delta the GPU is 2.2x slower on kron20, 3.3x slower on kron23, 3.8x slower on road, and about 2x faster on urand20.
- Best delta on road: 25,000 (CPU) vs 800,000 (GPU).
- These numbers are the ones in Table 6.1 of the interim report.
