# Builds the CPU baseline (GAP), the GPU implementation and GAP's graph
# converter into bin/.
#
#   make            everything (needs nvcc)
#   make cpu        GAP sssp and converter only
#   make gpu        GPU sssp only
#   make emu        GPU code compiled for the CPU (no GPU needed), for testing
#   make clean

GAP      := third_party/gapbs
CXX      ?= g++
NVCC     ?= nvcc
GPU_ARCH ?= sm_86
CXXFLAGS := -std=c++11 -O3 -Wall -fopenmp
NVFLAGS  := -O3 -std=c++14 -arch=$(GPU_ARCH) -Xcompiler -fopenmp
INC      := -I src/gpu -I $(GAP)/src

.PHONY: all cpu gpu emu clean
all: cpu gpu
cpu: bin/sssp bin/converter
gpu: bin/sssp_gpu
emu: bin/sssp_emu

bin build:
	mkdir -p $@

# CPU baseline: GAP's own delta-stepping, unchanged.
bin/sssp bin/converter: $(GAP)/src/sssp.cc $(GAP)/src/converter.cc | bin
	$(MAKE) -C $(GAP) sssp converter
	cp $(GAP)/sssp $(GAP)/converter bin/

# The GPU driver is GAP's sssp.cc with the kernel call swapped for GpuSSSP and
# a one-off graph upload added before the timed trials, so both versions share
# GAP's graph loading, source picking, timing and verifier.
build/sssp_gpu.cu: $(GAP)/src/sssp.cc | build
	{ echo '#include "gpu_sssp.cuh"'; \
	  sed -e 's/return DeltaStep(g, sp.PickNext(), cli.delta(), cli.logging_en());/return GpuSSSP(g, sp.PickNext(), cli.delta());/' \
	      -e '/BenchmarkKernel(cli, g, SSSPBound/i\  GpuUpload(g);' $<; } > $@
	@grep -q GpuSSSP $@ || { echo "sed patch failed: GAP's sssp.cc changed"; rm $@; exit 1; }

bin/sssp_gpu: build/sssp_gpu.cu src/gpu/gpu_sssp.cuh | bin
	$(NVCC) $(NVFLAGS) $(INC) $< -o $@ -lgomp

bin/sssp_emu: build/sssp_gpu.cu src/gpu/gpu_sssp.cuh | bin
	$(CXX) $(CXXFLAGS) -DCPU_EMU $(INC) -x c++ $< -o $@

clean:
	rm -rf bin build
	$(MAKE) -C $(GAP) clean
