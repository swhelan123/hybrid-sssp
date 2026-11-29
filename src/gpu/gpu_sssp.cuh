// gpu_sssp.cuh
// Near-Far SSSP on the GPU (Davidson et al., IPDPS 2014), plugged into the
// GAP Benchmark Suite harness so it uses GAP's graph builder, source picker,
// timing and verifier unchanged.
//
// Near-Far keeps two worklists. "Near" holds vertices whose tentative
// distance is below the current threshold; they are relaxed repeatedly until
// none are left. Anything that lands at or above the threshold goes on the
// single "far" pile. When near runs dry, the threshold moves up by delta and
// the far pile is split: entries now below the threshold become the new near
// set, the rest stay far, and stale entries are dropped.
//
// One thread handles one frontier vertex and walks its edges (simple, but
// unbalanced on skewed-degree graphs; warp-per-vertex is the next step).
//
// Build with CPU_EMU defined to run the same kernels serially on the CPU,
// which is how the logic was checked before it reached a GPU.

#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include "benchmark.h"
#include "pvector.h"
#include "timer.h"

#ifdef CPU_EMU
// ---------- serial CPU stand-ins for the CUDA pieces used below ----------
struct int2 { int x, y; };
#define __global__
#define __device__
#define __forceinline__ inline
static inline int atomicMin(int* a, int v) { int o = *a; if (v < o) *a = v; return o; }
static inline int atomicAdd(int* a, int v) { int o = *a; *a += v; return o; }
static inline int atomicExch(int* a, int v) { int o = *a; *a = v; return o; }
#define GPU_CHECK(x) (x)
#define LAUNCH(kernel, count, ...) for (int64_t _t = 0; _t < (count); _t++) kernel(_t, __VA_ARGS__)
#define THREAD_ID(t) int64_t t = _tid
#define KPARAM int64_t _tid,
static inline void* dalloc(size_t b) { return malloc(b); }
static inline void dfree(void* p) { free(p); }
static inline void h2d(void* d, const void* h, size_t b) { memcpy(d, h, b); }
static inline void d2h(void* h, const void* d, size_t b) { memcpy(h, d, b); }
static inline void dsync() {}
#else
// ------------------------------ real CUDA --------------------------------
#include <cuda_runtime.h>
#define GPU_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); } } while (0)
#define LAUNCH(kernel, count, ...) do { int64_t c_ = (count); if (c_ > 0) { \
    kernel<<<(unsigned)((c_ + 255) / 256), 256>>>(__VA_ARGS__); \
    GPU_CHECK(cudaGetLastError()); } } while (0)
#define THREAD_ID(t) int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x
#define KPARAM
static inline void* dalloc(size_t b) { void* p; GPU_CHECK(cudaMalloc(&p, b)); return p; }
static inline void dfree(void* p) { if (p) cudaFree(p); }
static inline void h2d(void* d, const void* h, size_t b) { GPU_CHECK(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice)); }
static inline void d2h(void* h, const void* d, size_t b) { GPU_CHECK(cudaMemcpy(h, d, b, cudaMemcpyDeviceToHost)); }
static inline void dsync() { GPU_CHECK(cudaDeviceSynchronize()); }
#endif

static constexpr WeightT kGpuInf = std::numeric_limits<WeightT>::max() / 2;  // same as GAP's kDistInf

// Indices into the small counters array kept on the device.
enum { C_NEXT = 0, C_FAR = 1, C_NEAR = 2, C_FAR2 = 3, C_MIN = 4, C_OVERFLOW = 5, C_N = 6 };

// ------------------------------- kernels ---------------------------------

__global__ void k_init(KPARAM int* dist, int* mark, int64_t n, int src) {
  THREAD_ID(t);
  if (t >= n) return;
  dist[t] = (t == src) ? 0 : kGpuInf;
  mark[t] = -1;
}

// Relax every outgoing edge of every vertex in the near frontier.
__global__ void k_relax(KPARAM const int64_t* off, const int2* edges, int* dist,
                        const int* frontier, int64_t fsize, int threshold,
                        int* next, int* far, int64_t far_cap, int* mark, int iter,
                        int* cnt) {
  THREAD_ID(t);
  if (t >= fsize) return;
  int u = frontier[t];
  int du = dist[u];
  for (int64_t e = off[u]; e < off[u + 1]; e++) {
    int2 ed = edges[e];
    int v = ed.x;
    int nd = du + ed.y;
    if (nd < dist[v]) {
      int old = atomicMin(&dist[v], nd);
      if (nd < old) {
        if (nd < threshold) {
          if (atomicExch(&mark[v], iter) != iter) next[atomicAdd(&cnt[C_NEXT], 1)] = v;
        } else {
          int p = atomicAdd(&cnt[C_FAR], 1);
          if (p < far_cap) far[p] = v; else cnt[C_OVERFLOW] = 1;
        }
      }
    }
  }
}

// Smallest current distance among far entries at or above lo.
__global__ void k_far_min(KPARAM const int* far, int64_t fsize, const int* dist, int lo, int* cnt) {
  THREAD_ID(t);
  if (t >= fsize) return;
  int d = dist[far[t]];
  if (d >= lo) atomicMin(&cnt[C_MIN], d);
}

// Split the far pile: [lo, hi) becomes near, >= hi stays far, < lo is stale.
__global__ void k_split(KPARAM const int* far, int64_t fsize, const int* dist, int lo, int hi,
                        int* near, int* far2, int* mark, int iter, int* cnt) {
  THREAD_ID(t);
  if (t >= fsize) return;
  int v = far[t];
  int d = dist[v];
  if (d < lo) return;
  if (d < hi) {
    if (atomicExch(&mark[v], iter) != iter) near[atomicAdd(&cnt[C_NEAR], 1)] = v;
  } else {
    far2[atomicAdd(&cnt[C_FAR2], 1)] = v;
  }
}

// ----------------------------- host driver -------------------------------

struct GpuGraphState {
  int64_t n = 0, m = 0, far_cap = 0;
  int64_t* off = nullptr;
  int2* edges = nullptr;
  int *dist = nullptr, *mark = nullptr, *near = nullptr, *next = nullptr;
  int *far = nullptr, *far2 = nullptr, *cnt = nullptr;
};
static GpuGraphState gs;

// Copy the graph to the GPU once, before the timed trials (GAP likewise
// assumes the graph is already loaded). Prints how long the copy took.
static void GpuUpload(const WGraph& g) {
  static_assert(sizeof(WNode) == sizeof(int2), "WNode must be two packed 32-bit ints");
  Timer t;
  t.Start();
  gs.n = g.num_nodes();
  gs.m = g.num_edges_directed();
  gs.far_cap = 2 * gs.m + gs.n;
  pvector<SGOffset> offsets = g.VertexOffsets();
  gs.off = (int64_t*)dalloc(sizeof(int64_t) * (gs.n + 1));
  gs.edges = (int2*)dalloc(sizeof(int2) * gs.m);
  gs.dist = (int*)dalloc(sizeof(int) * gs.n);
  gs.mark = (int*)dalloc(sizeof(int) * gs.n);
  gs.near = (int*)dalloc(sizeof(int) * gs.n);
  gs.next = (int*)dalloc(sizeof(int) * gs.n);
  gs.far = (int*)dalloc(sizeof(int) * gs.far_cap);
  gs.far2 = (int*)dalloc(sizeof(int) * gs.far_cap);
  gs.cnt = (int*)dalloc(sizeof(int) * C_N);
  h2d(gs.off, offsets.data(), sizeof(int64_t) * (gs.n + 1));
  h2d(gs.edges, g.out_neigh(0).begin(), sizeof(int2) * gs.m);
  dsync();
  t.Stop();
  PrintTime("GPU Upload Time", t.Seconds());
}

// One SSSP from src. Timed by GAP: includes distance initialisation, all
// kernels, the per-phase counter reads, and copying distances back to the host.
static pvector<WeightT> GpuSSSP(const WGraph& g, NodeID src, WeightT delta) {
  int64_t n = gs.n;
  if (delta < 1) delta = 1;
  LAUNCH(k_init, n, gs.dist, gs.mark, n, (int)src);
  int h[C_N] = {0, 0, 0, 0, 0, 0};
  h2d(gs.cnt, h, sizeof(h));
  int iter = 0;
  h2d(gs.near, &src, sizeof(int));
  h2d(gs.mark + src, &iter, sizeof(int));
  int64_t near_size = 1, far_size = 0;
  int lo = 0, hi = delta;
  int* near = gs.near; int* next = gs.next;
  int* far = gs.far;   int* far2 = gs.far2;
  int64_t phases = 0;

  while (true) {
    while (near_size > 0) {                       // relax the near set until empty
      iter++; phases++;
      int zero = 0;
      h2d(gs.cnt + C_NEXT, &zero, sizeof(int));
      int fs = (int)far_size;
      h2d(gs.cnt + C_FAR, &fs, sizeof(int));       // append to the existing far pile
      LAUNCH(k_relax, near_size, gs.off, gs.edges, gs.dist, near, near_size, hi,
             next, far, gs.far_cap, gs.mark, iter, gs.cnt);
      d2h(h, gs.cnt, sizeof(h));
      if (h[C_OVERFLOW]) { fprintf(stderr, "far pile overflow\n"); exit(1); }
      near_size = h[C_NEXT];
      far_size = h[C_FAR];
      std::swap(near, next);
    }
    if (far_size == 0) break;
    lo = hi;                                       // everything below hi is settled
    int inf = kGpuInf;
    h2d(gs.cnt + C_MIN, &inf, sizeof(int));
    LAUNCH(k_far_min, far_size, far, far_size, gs.dist, lo, gs.cnt);
    d2h(h, gs.cnt, sizeof(h));
    if (h[C_MIN] >= kGpuInf) break;                // only stale entries were left
    hi = h[C_MIN] + delta;                         // skip empty buckets
    iter++;
    int zero2[2] = {0, 0};
    h2d(gs.cnt + C_NEAR, zero2, sizeof(zero2));    // C_NEAR and C_FAR2
    LAUNCH(k_split, far_size, far, far_size, gs.dist, lo, hi, near, far2, gs.mark, iter, gs.cnt);
    d2h(h, gs.cnt, sizeof(h));
    near_size = h[C_NEAR];
    far_size = h[C_FAR2];
    std::swap(far, far2);
  }

  pvector<WeightT> dist(n);
  d2h(dist.data(), gs.dist, sizeof(int) * n);
  static bool printed = false;
  if (!printed) { printf("%-21s%15lld\n", "GPU Phases (trial 1):", (long long)phases); printed = true; }
  return dist;
}
