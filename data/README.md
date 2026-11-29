# Benchmark graphs

The graph files used in this project are too large to store in the repository, so this directory only contains this README. The graphs can be downloaded or generated from the sources below.

## Sources

- **GAP Benchmark Suite** (Beamer et al., 2015): the twitter, web and road graphs, plus generators for the synthetic kron and urand graphs.
- **SNAP** (Stanford Large Network Dataset Collection): real-world social and web graphs.
- **Graph500**: RMAT/Kronecker generator for synthetic graphs of controlled size.

## Graphs used

On the server, graphs live in `/projects/graphs` (the scratch volume, as Ravi advised), not in this repo. `experiments/bench.sh` reads them from `$GRAPH_DIR`, default `/projects/graphs`.

| Graph | Source | Vertices | Edges | Edge weights | Notes |
|-------|--------|----------|-------|--------------|-------|
| kron20, kron23 | GAP generator (`-g 20`, `-g 23`) | 1.0M, 8.4M | 15.7M, 129.3M undirected | uniform random integers 1 to 255 | generated at run time, nothing stored |
| urand20 | GAP generator (`-u 20`) | 1.0M | 16.8M undirected | as above | generated at run time |
| usa-road | SuiteSparse GAP/GAP-road (9th DIMACS full USA) | 23.9M | 57.7M directed | road distances | `/projects/graphs/usa-road.wsg` |

The DIMACS download site (diag.uniroma1.it/challenge9) was offline in November 2026, so road networks come from SuiteSparse instead.

## Rebuilding usa-road.wsg

```bash
mkdir -p /projects/graphs/raw && cd /projects/graphs/raw
wget https://suitesparse-collection-website.herokuapp.com/MM/GAP/GAP-road.tar.gz && tar xzf GAP-road.tar.gz
cd ~/hybrid-sssp && bin/converter -f /projects/graphs/raw/GAP-road/GAP-road.mtx -wb /projects/graphs/usa-road.wsg
```

The converter should report 23,947,347 nodes and 57,708,624 directed edges.
