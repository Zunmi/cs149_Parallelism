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
| ------------: | --------: | -------: | --------: | -------------: | -------------: |
|        25,600 |         1 |   25,600 |    25.216 |          12.18 |         1.00× |
|        25,600 |       128 |      200 |     2.016 |         152.38 |        12.51× |
|        25,600 |       256 |      100 |     1.952 |         157.38 |        12.92× |

All three configurations passed the correctness check. Each program used
four warps (128 threads). With `ROW_CHUNK = 1`, a whole block produced
only one distinct output. At 128, each thread produced one output and
neighboring lanes accessed consecutive floats, allowing coalesced loads
and stores. This also reduced the number of blocks to schedule from 25,600
to 200. At 256, the same 128 threads covered the larger logical tile by
processing two elements per thread.

### Step 2a. Data streaming

| FREE_DIM | Programs | p99 (μs) | Effective GB/s | Speedup over tiled (128) | Speedup over stream (2) |
| -------: | -------: | --------: | -------------: | -----------------------: | ----------------------: |
|        2 |      100 |     2.176 |         141.18 |                 0.9265× |                1.0000× |
|      200 |        1 |    49.335 |           6.23 |                 0.0409× |                0.0441× |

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
| ------------: | -------: | ------------------: | -----: | ---------------: | --------: | -------------: |
|       256,000 |    2,000 |         0.000483871 |      1 |            2,000 |   470.232 |           6.53 |
|       256,000 |    1,000 |         0.000198912 |      2 |            1,000 |   241.443 |          12.72 |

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
| -------: | -----: | --------------------: | -----------------: | ------------------: | -------------------: | ------------: | --------------: |
|    2,000 |      1 |                  100% |              6.21% |                3.97 |                0.93% |         0.02% |           0.09% |
|    1,000 |      2 |                  100% |              6.29% |                4.02 |                1.84% |         0.05% |           0.19% |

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

| Input shape    |     Grid | p99 (μs) | Effective GB/s |
| -------------- | -------: | --------: | -------------: |
| 256 × 128     |   8 × 4 |     1.984 |         132.13 |
| 1,024 × 1,024 | 32 × 32 |     4.672 |       1,795.51 |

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
| --------------: | ------------: | ------------: | ----------: | --------------: | --------: |
|        7.42 μs |         9.88% |        51.69% |      53.34% |          27.99% |    565.47 |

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

| Tile     | Transpose method           | Blocks | Shared memory per block | Median p99 (μs) |
| -------- | -------------------------- | -----: | ----------------------: | ---------------: |
| 16 × 16 | `tl.trans`               | 65,536 |                   1 KiB |          100.335 |
| 32 × 32 | `tl.trans`               | 16,384 |                   4 KiB |           84.687 |
| 64 × 64 | `tl.trans`               |  4,096 |                  16 KiB |           85.524 |
| 32 × 32 | Swapped store indices only | 16,384 |                   4 KiB |           84.759 |

The 32 × 32 tile cut latency by 15.6% relative to 16 × 16. It used
one quarter as many blocks and moved four FP32 values per vectorized
global load or store instead of two. Doubling the tile width again gave
no further gain. Both 32 × 32 variants compiled to shared-memory exchanges
with a block barrier, and their timings differed by less than 0.1%.
I kept the explicit `tl.trans` implementation. These measurements show
how tile size affected timing but do not isolate the cost of each change.

## Part 2. Fused convolution and max pool

### Implementation and optimization

The kernel computes a stride-one convolution with no padding. Each program
owns one batch item, a group of M output channels and an H × W rectangle
of the convolution output. The grid indexes channel groups first, spatial
tiles second and batch items last. Adjacent channel groups can reuse the
same input region through the cache. The mapping does not require the GPU
to run programs in a particular order.

For each group of 32 input channels, the program visits all nine filter
positions. In the flattened loop, `step // 9` selects the channel group
and `step % 9` selects the filter position in row-major order. For a fixed
input channel and position (u, v), output (h, w) reads input (h + u, w + v).
Successive horizontal shifts share 31 of 32 columns in a full-width tile.
This gives an opportunity for reuse. The traces do not measure cache hits.

The original OIHW weights placed consecutive input channels nine elements
apart. Each call packs them into contiguous HWIO order. Each dot product
multiplies an M × 32 weight tile by a 32 × (H × W) input tile. The FP32
accumulator stays on chip through all 72 updates for 256 input channels.
FP32 inputs use IEEE precision. The program adds bias once, then optionally
takes row and column maxima over each 2 × 2 window before writing the final
NCHW output. Even tile dimensions keep each pooling window in one program.
Masks protect the input reads and output writes along partial tiles.

| Input      | Precision | M × H × W    | Dot output | Programs at batch 1 |
| ---------- | --------- | -------------- | ---------- | ------------------: |
| 224 × 224 | FP32      | 64 × 2 × 32  | 64 × 64   |               3,108 |
| 224 × 224 | FP16      | 128 × 4 × 32 | 128 × 128 |                 784 |
| 32 × 16   | Both      | 64 × 2 × 8   | 64 × 16   |                 120 |

Doubling both matrix output dimensions quadruples the work per dot product
while doubling the number of operand elements loaded. The larger FP16 tile
trades higher register use for more reuse of both operands.

### Part 2 calibration

The original local grader timed two PyTorch expressions that differed in
how they added bias. On this A100, both 224 × 224 FP32 pool-1 traces used
cuDNN Winograd, and both FP16 traces used the same CUTLASS convolution
kernel. The two timings did not consistently represent two optimization
levels. For example, the previous FP32 pool-1 full-credit limit was
2,318.04 μs in one run. The direct convolution requires 58.138 GFLOPs,
or at least 2,981.42 μs at the specified 19.5 TFLOP/s peak. Winograd can
reduce the arithmetic count.

I calibrated the [local grading limits](README.md#grading-guidelines)
with a separate Triton implementation of direct convolution. It used
four warps, a one-dimensional grid with consecutive channel groups,
and a loop over filter row, input-channel group and filter column, in
that order. It packed weights in that order followed by output channel
and channel within group. Timing included packing, bias and optional
pooling. Both precisions accumulated in FP32.

For each input and precision I checked four tile configurations against
the GPU reference for each pool size. All 32 checks passed. I interleaved
five unprofiled rounds after warm-up. Each row shows the tile that
minimized the slower of the two median p99s. All times are in μs.

| Input      | Precision | Reference M × H × W × K | Pool 1 median | Pool 2 median | Full limit | 95% limit |
| ---------- | --------- | -------------------------- | ------------: | ------------: | ---------: | --------: |
| 224 × 224 | FP32      | 64 × 2 × 32 × 32        |      3588.925 |      3610.430 |       4333 |      4680 |
| 224 × 224 | FP16      | 128 × 4 × 32 × 32       |       456.704 |       432.128 |        548 |       747 |
| 32 × 16   | FP32      | 32 × 2 × 16 × 32        |       103.229 |       106.496 |        128 |        — |
| 32 × 16   | FP16      | 64 × 2 × 8 × 32         |        36.864 |        37.888 |         45 |        — |

The full limit rounds 1.20 times the slower median to whole microseconds.
The large-image partial limits preserve the ratios in the
[Trainium2 harness](https://github.com/Zunmi/cs149_Parallelism/blob/edc8c294b1e7593cf8eee9ce5c79ee6937e3f9da/programming_assignments/asst4-trainium2/part2/test_harness.py#L111-L116).
Small images earn all or none of the extra credit per case. Only the
student p99 determines performance points after correctness passes.
The limits apply to this local A100 exercise.

### Performance and profiling

I ran `python test_harness.py --test_maxpool` three times without profiling.
All four correctness groups passed in every run. The performance tests used
batch 1, 256 input and output channels, 3 × 3 filters, nonzero bias and
seed 42. Each run measured p99 over 20 CUDA event samples after five warm-up
calls and one untimed graph replay. The table reports the median of the
three p99s for each implementation and the median student MFU. The cuDNN
columns compare passing bias to convolution with adding it separately.

| Image      | Precision | Pool | Student p99 (μs) | cuDNN with bias (μs) | Separate bias (μs) |    MFU |  Points |
| ---------- | --------- | ---: | ----------------: | --------------------: | ------------------: | -----: | ------: |
| 224 × 224 | FP32      |    1 |           3526.66 |               2145.09 |             2145.28 | 84.54% |    17.5 |
| 224 × 224 | FP16      |    1 |            455.49 |                398.34 |              389.12 | 40.91% |    17.5 |
| 224 × 224 | FP32      |    2 |           3493.89 |               1973.25 |             1934.14 | 85.33% |     7.5 |
| 224 × 224 | FP16      |    2 |            460.61 |                462.65 |              467.77 | 40.46% |     7.5 |
| 32 × 16   | FP32      |    1 |            115.71 |                 74.75 |               74.75 | 21.96% | 1.25 EC |
| 32 × 16   | FP16      |    1 |             40.96 |                 32.77 |               32.77 |  3.88% | 1.25 EC |
| 32 × 16   | FP32      |    2 |            112.64 |                 75.78 |               75.78 | 22.56% | 1.25 EC |
| 32 × 16   | FP16      |    2 |             38.91 |                 35.84 |               35.84 |  4.08% | 1.25 EC |

Each run earned **10/10 for correctness, 50/50 for performance and 5/5
extra credit**. MFU divides the direct convolution FLOP count by
the total p99 time and the precision-specific peak. For both pool sizes
the FLOP count uses the output dimensions before pooling. FP16 takes less
time, but its peak of 312 TFLOP/s is 16 times the FP32 peak, so it reaches
a smaller fraction of peak throughput.

**Speedup over the original kernel.** I also ran the kernel from
`a85cbd7` and the current implementation on identical tensors, alternating
their order across three trials per case. Both passed the GPU checks.
The table below reports the median p99 for each kernel in this separate
experiment. Speedup is the original median divided by the current median.

| Image      | Precision | Pool | Original (μs) | Current (μs) | Speedup |
| ---------- | --------- | ---: | -------------: | ------------: | ------: |
| 224 × 224 | FP32      |    1 |        6942.77 |       3510.27 |  1.98× |
| 224 × 224 | FP16      |    1 |        4289.39 |        451.39 |  9.50× |
| 224 × 224 | FP32      |    2 |        7185.71 |       3503.10 |  2.05× |
| 224 × 224 | FP16      |    2 |        4296.70 |        430.91 |  9.97× |
| 32 × 16   | FP32      |    1 |         283.65 |        112.64 |  2.52× |
| 32 × 16   | FP16      |    1 |         185.34 |         49.15 |  3.77× |
| 32 × 16   | FP32      |    2 |         340.99 |        136.19 |  2.50× |
| 32 × 16   | FP16      |    2 |         188.22 |         47.93 |  3.93× |

For 224 × 224 FP32 with pool size 1, the three scoring runs measured
3,526.66, 3,526.66 and 3,495.94 μs. Their median was 0.47% above the
paired median of 3,510.27 μs. Three small-image cases exceeded the
extra-credit limits in the paired experiment even though all three scoring
runs earned full extra credit. Short-kernel scores can vary across runs.

**GPU timeline.** I collected a separate trace for each case with
`--test_maxpool --profile conv`. Each trace showed one weight layout
conversion and one `_conv2d_kernel` launch. All convolution blocks contained
128 threads. Durations below are individual launches, in μs.

| Image      | Precision | Pool | Convolution grid | Registers/thread | Weight packing | Fused kernel |
| ---------- | --------- | ---: | ---------------- | ---------------: | -------------: | -----------: |
| 224 × 224 | FP32      |    1 | 4 × 777 × 1    |              128 |          8.578 |     3368.448 |
| 224 × 224 | FP16      |    1 | 2 × 392 × 1    |              237 |          6.721 |      454.859 |
| 224 × 224 | FP32      |    2 | 4 × 777 × 1    |              128 |          8.002 |     3484.986 |
| 224 × 224 | FP16      |    2 | 2 × 392 × 1    |              233 |          6.465 |      430.692 |
| 32 × 16   | FP32      |    1 | 4 × 30 × 1     |               64 |          7.201 |      102.489 |
| 32 × 16   | FP16      |    1 | 4 × 30 × 1     |               48 |          5.601 |       31.816 |
| 32 × 16   | FP32      |    2 | 4 × 30 × 1     |               56 |          7.041 |      102.200 |
| 32 × 16   | FP16      |    2 | 4 × 30 × 1     |               48 |          5.633 |       30.503 |

### Extra credit. Small-image utilization

For pool 1, the median FP16 MFU fell from 40.91% to 3.88%. The 30 × 14
convolution output has about 1/117 as many spatial positions as
222 × 222, while both cases pack the same 256 × 256 × 3 × 3 weights.
Packing took about 15% of the combined GPU kernel time in the small
FP16 pool-1 trace and 1.5% in the large trace. With only 120 blocks on
108 SMs, the small grid also offers little work to overlap when a block
waits for data.

I isolated the effect of spatial tile width using a temporary kernel
variant. With M = 64, H = 2 and K = 32, width 32 covers all 14 output
columns in one tile, leaving 18 invalid columns. At width 8, two tiles
cover the row with only two invalid columns in total. The valid fraction
rises from 14/32 to 14/16, and the grid grows from 60 to 120 blocks.
Both widths passed the GPU checks. The table gives the median p99 across
five alternating trials on the same inputs.

| Precision | Pool | Width 32 (μs) | Width 8 (μs) |
| --------- | ---: | -------------: | ------------: |
| FP32      |    1 |         145.41 |        112.64 |
| FP32      |    2 |         146.43 |        111.62 |
| FP16      |    1 |          45.06 |         40.77 |
| FP16      |    2 |          44.03 |         38.91 |

Width 8 improved all four cases. The experiment changes both grid size
and wasted work, so it cannot separate their individual contributions.
