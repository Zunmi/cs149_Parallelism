# CS149 Assignment 4 — NVIDIA A100

## Experimental setup

I used one NVIDIA A100-SXM4-80GB (108 SMs, compute capability 8.0) with
driver 580.173.02, Python 3.10, PyTorch 2.10.0+cu128, and Triton 3.6.0.

For Part 1, the inputs were FP32 tensors already on the GPU. After one
warm-up call and one untimed CUDA graph replay, CUDA events measured ten
groups of 32 calls during replay. I report the 99th percentile of the ten
per-call averages. The timings exclude JIT compilation, host-device copies,
and the CPU reference. Effective bandwidth counts two input reads and one
output write per vector element (307,200 useful bytes for 25,600 elements).
Cache hits contribute to this figure.

## Part 1. Vector addition and matrix transpose

### Step 1. Chunking vectors

| Vector length | ROW_CHUNK | Programs | p99 (μs) | Effective GB/s | Speedup over 1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25,600 | 1 | 25,600 | 25.216 | 12.18 | 1.00× |
| 25,600 | 128 | 200 | 2.016 | 152.38 | 12.51× |
| 25,600 | 256 | 100 | 1.952 | 157.38 | 12.92× |

All three configurations passed the correctness check. Each program used
four warps (128 threads). With `ROW_CHUNK = 1`, a whole block produced
only one distinct output. At 128, each thread produced one output and
neighboring lanes accessed consecutive floats, allowing coalesced loads
and stores. This also reduced the number of blocks to schedule from 25,600
to 200. At 256, the same 128 threads covered the larger logical tile by
processing two elements per thread.

### Step 2a. Data streaming

| FREE_DIM | Programs | p99 (μs) | Effective GB/s | Speedup over tiled (128) | Speedup over stream (2) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 100 | 2.176 | 141.18 | 0.9265× | 1.0000× |
| 200 | 1 | 49.335 | 6.23 | 0.0409× | 0.0441× |

The vector contains 25,600 / 128 = 200 rows. Each program processes up to
`FREE_DIM` rows, so 200 is the smallest value that covers the vector in
one program. At 199, a second program would still be needed for the last row.

Both settings passed the correctness check. At `FREE_DIM = 2`, each thread
advanced by 128 floats between rows, but neighboring lanes still accessed
consecutive floats within each row. At 200, those accesses remained
coalesced, yet a single block processed all 200 rows on one SM. Only four
warps were available to hide memory latency, and the other 107 SMs had no
blocks from this launch. The kernel took 22.67 times as long as at 2.

### Step 2b. Profiling

| Vector length | FREE_DIM | Traced duration (s) | Blocks | Rows per program | p99 (μs) | Effective GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256,000 | 2,000 | 0.000483871 | 1 | 2,000 | 470.232 | 6.53 |
| 256,000 | 1,000 | 0.000198912 | 2 | 1,000 | 241.443 | 12.72 |

Both runs passed the correctness check. The PyTorch Profiler traces each
show one CPU launch (`cuLaunchKernelEx`) and one GPU kernel (`_add_kernel`).
The CPU calls lasted 93.362 and 58.435 μs, respectively, and overlapped
the start of GPU execution. The GPU durations match the printed trace
summaries. The grid changed from (1, 1, 1) to (2, 1, 1), while both runs
used 128 threads per block and 16 registers per thread.

Both kernels processed 3,072,000 useful bytes. Halving `FREE_DIM` split the
rows across two independent blocks, allowing up to two SMs to work at once.
Each block ran half as many loop iterations, and eight warps in total could
issue independent memory requests while other requests were outstanding.
The p99 speedup was 470.232 / 241.443 = 1.95×, consistent with the increase
in effective bandwidth. The two traced durations give a 2.43× ratio, but
each trace captures just one additional launch. I used the repeated
measurements taken before profiling for the performance comparison.

**Nsight Compute hardware counters**

| FREE_DIM | Blocks | Theoretical occupancy | Achieved occupancy | Active warps per SM | Active SM cycles (%) | SM throughput | DRAM throughput |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1 | 100% | 6.21% | 3.97 | 0.93% | 0.02% | 0.09% |
| 1,000 | 2 | 100% | 6.29% | 4.02 | 1.84% | 0.05% | 0.19% |

With four warps per block, the 64-warp limit allows 16 resident blocks
per SM. A full wave would require 108 × 16 = 1,728 blocks. The one-block
and two-block grids filled 0.00058 and 0.00116 waves, respectively, so
Nsight Compute displayed 0.00 for both.

Each active SM had about four resident warps in both runs, which explains
why achieved occupancy stayed near 4 / 64 = 6.25%. To include idle SMs,
I calculated the fraction of active SM cycles as 108 × Average SM Active
Cycles / Total SM Elapsed Cycles. It rose from 0.93% to 1.84%, equivalent
to an average of 1.00 and 1.99 active SMs. The second block let another SM
process half the rows concurrently. This explains the near doubling of
effective bandwidth despite the small change in occupancy.

### Step 3. Matrix transpose

Each four-warp program loads a 32 × 32 tile of contiguous FP32 input,
transposes it with `tl.trans`, and writes input tile (i, j) to output tile
(j, i). The input row stride is N elements and the output row stride is M.
Both tests passed, including the rectangular case where the strides differ.

| Input shape | Grid | p99 (μs) | Effective GB/s |
| --- | ---: | ---: | ---: |
| 256 × 128 | 8 × 4 | 1.984 | 132.13 |
| 1,024 × 1,024 | 32 × 32 | 4.672 | 1,795.51 |

**Prediction before profiling.** I expect the transpose to be memory-bound.
Each element requires one 4-byte read and one 4-byte write with no
floating-point arithmetic on the value. The kernel still has to calculate
addresses and rearrange values within each tile. At 1,024 × 1,024, each
call moves 8 MiB of useful data. The input and output together fit within
the A100's 40 MB L2 cache, so repeated calls may benefit from cache reuse.
Effective bandwidth alone cannot establish whether HBM is saturated.

**Device copy comparison.** A separate run of a tiled Triton copy used the
same 1,024 × 1,024 shape, grid, four warps per program, and timing method.
It wrote each loaded tile directly to the same offsets in a separate output
buffer. The copy passed the correctness check and took 4.448 μs at p99
(1,885.93 GB/s). The transpose reached 95.2% of the copy's effective
bandwidth. This is consistent with the prediction, although the difference
between these two runs does not isolate the cost of `tl.trans`.

**Profiler evidence.** The 1,024 × 1,024 trace recorded 5.664 μs of GPU
execution with a 32 × 32 grid, 128 threads per block, 26 registers
per thread, and 4,096 bytes of shared memory per block. The benchmark
before trace collection reported 4.701 μs at p99 (1,784.39 GB/s).
The table above uses the original run without profiling.

The generated code for this build uses one tile's worth of shared memory
to redistribute values among threads before the global stores. Each thread
loads two groups of four FP32 values, writes eight values to shared memory,
waits at a block barrier, then reads eight values in the output layout
and issues two four-element stores. This explains how the kernel groups
both reads and writes into contiguous runs despite swapping the axes.

**Nsight Compute results for 1,024 × 1,024.** The kernel used 26 registers
per thread and 4 KiB of dynamic shared memory per block. Registers and warps
each limited residency to 16 blocks per SM, enough for 100% theoretical
occupancy. The 1,024 blocks filled 0.59 waves across 108 SMs. During active
SM cycles, 27.04 of 64 warp slots were occupied on average (42.25%).

| Kernel duration | SM throughput | L2 throughput | L2 hit rate | DRAM throughput | DRAM GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7.42 μs | 9.88% | 51.69% | 53.34% | 27.99% | 565.47 |

The measured DRAM rate and duration imply about 4 MiB of DRAM traffic
during the profiled interval. The benchmark counts 8 MiB of useful reads
and writes even when the cache serves some of that traffic. Nsight Compute
used 18 passes and flushes caches by default between passes, so its hit rate
may differ from that of repeated graph replays. The low compute throughput
and near-copy performance support the prediction that data movement matters
more than arithmetic. With less than one wave and 27.99% DRAM throughput,
the measurements do not establish HBM saturation or a single limiting stage.

**Extra credit, 4,096 × 4,096.** The existing 32 × 32 kernel passed the
correctness check and took **84.276 μs** at p99 without profiling, below
the 700 μs target. Reading and writing 128 MiB in total gave 1,592.59 GB/s
of effective bandwidth. Each 64 MiB matrix exceeds the 40 MB L2 cache.

To test whether changing how threads move data could improve latency, I
compared four variants in temporary copies on the same A100. Each used
four warps per block and passed all three runs. The table reports the
median of three unprofiled p99 measurements per variant, with the run
order varied between rounds.

| Tile | Transpose method | Blocks | Shared memory per block | Median p99 (μs) |
| --- | --- | ---: | ---: | ---: |
| 16 × 16 | `tl.trans` | 65,536 | 1 KiB | 100.335 |
| 32 × 32 | `tl.trans` | 16,384 | 4 KiB | 84.687 |
| 64 × 64 | `tl.trans` | 4,096 | 16 KiB | 85.524 |
| 32 × 32 | Swapped store indices only | 16,384 | 4 KiB | 84.759 |

The 32 × 32 tile cut latency by 15.6% relative to 16 × 16. It used
one quarter as many blocks and moved four FP32 values per vectorized
global load or store instead of two. Doubling the tile width again gave
no further gain. Both 32 × 32 variants compiled to shared-memory exchanges
with a block barrier, and their timings differed by less than 0.1%.
I kept the explicit `tl.trans` implementation. These measurements show
how tile size affected timing but do not isolate the cost of each change.

## Part 2. Fused convolution and max pool

### Implementation and optimization

<!-- Explain index calculations, tile shapes, loop order, on-chip reuse and pooling. -->

### Performance and profiling

| Image | Precision | Pool | Student p99 (μs) | Fast reference (μs) | Relaxed reference (μs) | MFU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 224 × 224 | FP32 | 1 | | | | |
| 224 × 224 | FP16 | 1 | | | | |
| 224 × 224 | FP32 | 2 | | | | |
| 224 × 224 | FP16 | 2 | | | | |
| 32 × 16 | FP32 | 1 | | | | |
| 32 × 16 | FP16 | 1 | | | | |
| 32 × 16 | FP32 | 2 | | | | |
| 32 × 16 | FP16 | 2 | | | | |

<!-- Interpret MFU and the traces for both precisions. -->
<!-- Extra credit: compare image sizes and describe optimizations for smaller images. -->
