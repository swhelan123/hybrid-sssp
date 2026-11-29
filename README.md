# hybrid-sssp

**Partitioning for Performance: A Study of Work Distribution Strategies for Parallel Single-Source Shortest Path (SSSP) on CPU-GPU Heterogeneous Servers**

COMP30170 final year project (P041), University College Dublin, 2026/27.
Student: Shane Whelan. Supervisor: Ravi Reddy Manumachu.

The project implements parallel SSSP on multicore CPUs and Nvidia GPUs, combines them in a heterogeneous implementation that partitions the graph between the devices according to their measured speed in edges per second, and evaluates when this improves on single-device execution.

## Layout

```
docs/
  refinement/      Project refinement
  lit-review/      Literature review
  notes/           Reading notes
  interim-report/  Interim report
  final-report/    Final report
third_party/gapbs  GAP Benchmark Suite (git submodule): CPU baseline, graph loading, verifier
src/
  common/          Graph loading, CSR format, timing, verification
  cpu/             CPU implementation (C/C++, OpenMP)
  gpu/             GPU implementation (CUDA)
  hybrid/          Heterogeneous CPU-GPU implementation
experiments/       Benchmark scripts and configurations
  results/         Results (CSV)
data/              Benchmark graphs (not committed, see data/README.md)
```

## Building and running

```bash
git clone --recurse-submodules git@github.com:swhelan123/hybrid-sssp.git
cd hybrid-sssp
make               # bin/sssp (GAP CPU), bin/converter, bin/sssp_gpu (needs nvcc)
make emu           # bin/sssp_emu: GPU code run serially on the CPU, for testing without a GPU
bin/sssp_gpu -g 20 -n 4 -v      # any GAP flags work: -g/-u/-f graph, -d delta, -n trials, -v verify
experiments/bench.sh            # CPU vs GPU baselines, results in experiments/results/<timestamp>/
```

## Platform

Development and experiments run on the UCD heterogeneous server `hclserver2040max.ucd.ie` (UCD VPN required).
