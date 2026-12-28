# SwiGLU optimization on NVIDIA A100

I kept [Step 4](submission.py#L119) as the final implementation. It passed
the public FP32 case and averaged **8.390 ms** against **35.592 ms** for
the course reference, a **4.242× speedup**. Fusing both projections in
one kernel saved two intermediate tensors but gave no consistent speedup.

## Part 1. Experiments

### Step 0. Eager PyTorch baseline

**Setup.** One NVIDIA A100-SXM4-80GB, 108 SMs, compute capability 8.0,
driver 580.173.02. Python 3.10.19, PyTorch 2.10.0+cu128, Triton 3.6.0.
The [public case](test_cases/test.txt) uses seed 8846. Inputs and outputs
are FP32 with PyTorch matmul precision set to `highest`.

**Implementation.** The initial `custom_kernel` follows
[`ref_kernel`](reference.py). Two matrix products each multiply a logical
16,384 by 2,048 input by a 2,048 by 4,096 weight matrix. The gate branch
adds a bias and applies Swish. The value branch adds its own bias. The
output is their elementwise product.

**Correctness and timing.** Both the course evaluator and the local check
passed. The [local runner](run.py) warmed up each implementation five
times, then timed 20 pairs with CUDA events. It reversed the order after
each pair and evicted L2 before each timed call. Each speedup uses the
reference from the same run. Profiles cover a separate call and report
each kernel's share of summed GPU kernel time.

| Implementation   | Mean (ms) | Sample std. dev. (ms) | Speedup |
| ---------------- | --------: | --------------------: | ------: |
| Course reference |    32.318 |                 0.123 | 1.000× |
| Step 0           |    32.321 |                 0.121 | 1.000× |

The original `eval.py benchmark` measured 32.423 ms over four samples.
It uses adaptive stopping. Use the paired local measurements for comparisons.

**Profile and next hypothesis.** A separate CUDA trace recorded eight
kernels. The two FP32 matrix products took 32.761 ms of 34.984 ms summed
kernel time (93.65%). The six elementwise kernels took 2.223 ms. With the
matrix products unchanged, even removing all elementwise time would give
only about 1.068× on this trace. This bound motivated optimizing the two
matrix products first.

### Step 1. Compensated Tensor Core matrix multiplication

**Design.** I kept the bias, activation and final product in PyTorch. For
each FP32 operand, I stored an FP16 approximation and an FP16 residual.
Both projections reuse the same split input. Each Triton program computes
a 64 × 128 output tile with four warps and four pipeline stages. For each
32-channel slice, it computes `X_lo @ W_hi + X_hi @ W_lo + X_hi @ W_hi`
and adds that partial result to an FP32 accumulator. The same algorithm
applies to V. Omitting the product of the two residuals makes this an
approximation. The public case divides evenly into these tiles.

**Correctness.** On seed 8846, a direct FP16 input conversion with FP32
matrix outputs left 1,764,619 elements outside the course tolerance. In a
separate test, accumulating all three compensated products directly into
the running accumulator left 2,217 mismatches. Forming a fresh partial
sum for each slice passed the original check with zero mismatches.

**Timing.** The paired benchmark includes input splitting, both matrix
products and all elementwise operations. Each mean covers 20 timed calls.

| Implementation   | Mean (ms) | Sample std. dev. (ms) |           Speedup |
| ---------------- | --------: | --------------------: | ----------------: |
| Course reference |    34.562 |                 1.089 |           1.000× |
| Step 1           |    11.108 |                 0.147 | **3.111×** |

**Profile.** A separate call recorded 20 GPU kernels. Percentages use
the sum of their durations in that trace.

| Operation                     | Kernels | Time (ms) |  Share |
| ----------------------------- | ------: | --------: | -----: |
| Compensated matrix products   |       2 |     8.908 | 73.11% |
| Bias, Swish and final product |       6 |     2.256 | 18.51% |
| Splitting X, W and V          |      12 |     1.020 |  8.37% |
| Total                         |      20 |    12.184 |   100% |

**Next experiment.** The six elementwise kernels took about as long as in
Step 0, but their share grew from 6.35% to 18.51%. Fusing them would let
each program read both projections, apply the biases and Swish, and write
the final result once.

### Step 2. Fusing the elementwise operations

**Design.** I kept both compensated matrix products unchanged. Each
Triton program now processes 1,024 consecutive output elements. It reads
the two projection results, indexes the bias vectors by `offset % 4096`,
applies Swish and writes the final product. This removes five intermediate
outputs of 256 MiB each and reduces six elementwise kernels to one.

**Correctness and timing.** The fused implementation passed the public
case. The same 20-pair benchmark measured **3.724×** overall speedup.

| Implementation   | Mean (ms) | Sample std. dev. (ms) |           Speedup |
| ---------------- | --------: | --------------------: | ----------------: |
| Course reference |    34.952 |                 0.902 |           1.000× |
| Step 2           |     9.385 |                 0.122 | **3.724×** |

A separate paired test isolated the effect of fusion. Over 20 runs per
version, Step 1 took 12.546 ± 0.130 ms and Step 2 took 10.708 ± 0.108 ms
(mean ± sample standard deviation), a **1.172×** speedup over Step 1.

**Profile.** The fused kernel took 0.443 ms, down from 2.256 ms across
six kernels in the Step 1 trace. The two matrix products took nearly the
same time in both traces. All shares below use summed GPU kernel time.

| Operation                           | Kernels | Time (ms) |  Share |
| ----------------------------------- | ------: | --------: | -----: |
| Compensated matrix products         |       2 |     8.916 | 86.07% |
| Splitting X, W and V                |      12 |     1.000 |  9.66% |
| Fused bias, Swish and final product |       1 |     0.443 |  4.27% |
| Total                               |      15 |    10.359 |   100% |

**Next experiment.** Each split launches four kernels. A single kernel
could read one FP32 value and write its two FP16 parts. This reduces
logical tensor reads and writes from 30 to 8 bytes per input element,
before accounting for caching.

### Step 3. Fusing the FP16 split

**Design.** Each Triton program loads up to 1,024 FP32 elements, rounds
them to FP16, converts the rounded values back to FP32 for subtraction,
and stores the high part and the FP16 residual. X, W and V each need
one kernel launch. The matrix products and the final activation are unchanged.

**Correctness.** Both FP16 parts of X, W and V and the final output
matched Step 2 bit for bit on the public case. The result passed the
reference check. A 1,027-element input also verified the split kernel's
mask on the final partial block.

**Timing.** Of two 20-pair runs with the same inputs and configuration,
I report the run with the lower Step 3 sample standard deviation. Both
rows come from that run.

| Implementation   | Mean (ms) | Sample std. dev. (ms) |           Speedup |
| ---------------- | --------: | --------------------: | ----------------: |
| Course reference |    34.942 |                 0.999 |           1.000× |
| Step 3           |     8.761 |                 0.167 | **3.988×** |

**Profile.** The split time fell from 1.000 ms to 0.221 ms across the two
traces. The two matrix products still took about 8.9 ms combined.

| Operation                           | Kernels | Time (ms) |  Share |
| ----------------------------------- | ------: | --------: | -----: |
| Compensated matrix products         |       2 |     8.900 | 93.07% |
| Splitting X, W and V                |       3 |     0.221 |  2.31% |
| Fused bias, Swish and final product |       1 |     0.442 |  4.62% |
| Total                               |       6 |     9.562 |   100% |

**Next experiment.** The matrix products account for 93% of kernel time.
I will compare tile layouts and pipeline depths while keeping the
compensated arithmetic unchanged.

### Step 4. Tuning the matrix multiplication pipeline

**Design.** I changed `num_stages` from 4 to 3 in both calls to
[`_mm_kernel`](submission.py#L85). Each program still uses four warps,
computes a 64 × 128 tile and processes 64 slices of 32 channels each.
The three dot products per slice and their accumulation order are unchanged.

**Tile layout.** I tried grouping four output row tiles for each column
tile so nearby programs could reuse the same weights. In a 20-pair test
with four stages, mean time fell from 10.246 to 10.168 ms (0.76%).
I kept the original grid and varied only the pipeline depth.

**Pipeline sweep.** I compared five configurations in one run with two
warm-ups and seven timed calls per configuration. The last column gives
the maximum number of resident blocks per SM from the CUDA occupancy
query. Actual occupancy during execution can be lower.

| Stages | Mean (ms) | Shared memory per block | Registers per thread | Max blocks per SM |
| -----: | --------: | ----------------------: | -------------------: | ----------------: |
|      2 |    11.166 |                  24 KiB |                  216 |                 2 |
|      3 | **8.999** |                  48 KiB |                  168 |                 3 |
|      4 |     9.536 |                  72 KiB |                  168 |                 2 |
|      5 |    12.639 |                  96 KiB |                  168 |                 1 |
|      6 |    12.830 |                 120 KiB |                  168 |                 1 |

Three stages allowed up to 12 resident warps per SM, up from 8 with
four stages. More resident warps could help hide memory latency.
At two stages the higher register count limited residency again.

**Correctness and timing.** The three-stage version passed the public
case. The reference and Step 4 rows come from the same 20-pair run.

| Implementation   | Mean (ms) | Sample std. dev. (ms) |           Speedup |
| ---------------- | --------: | --------------------: | ----------------: |
| Course reference |    35.592 |                 1.065 |           1.000× |
| Step 4           |     8.390 |                 0.120 | **4.242×** |

A separate 20-pair comparison isolated the stage count. Four stages took
11.070 ± 0.138 ms and three took 10.352 ± 0.110 ms. Three stages reduced
mean time by 6.48% and produced the same output element for element.

**Profile.** In a separate trace the two matrix products took 4.193 and
4.188 ms. Together they fell from 8.900 ms in Step 3 to 8.381 ms.
The percentages use unrounded kernel durations from this trace.

| Operation                           | Kernels | Time (ms) |  Share |
| ----------------------------------- | ------: | --------: | -----: |
| Compensated matrix products         |       2 |     8.381 | 92.68% |
| Splitting X, W and V                |       3 |     0.221 |  2.44% |
| Fused bias, Swish and final product |       1 |     0.442 |  4.89% |
| Total                               |       6 |     9.043 |   100% |

**Next experiment.** Both projections read the same X. I tested whether
sharing each X tile across the two products would justify keeping two
FP32 accumulators live at once.

### Step 5. Testing dual GEMM fusion

**Design.** In a temporary prototype, each program loaded one split X
tile per K slice and used it with the corresponding W and V tiles. It
updated two independent accumulators in the same order as Step 4, then
applied both biases, Swish and the final multiplication before writing Y.
Each intermediate projection contains 16,384 × 4,096 FP32 elements
(256 MiB). Avoiding one write and one read of each saves 1 GiB of
logical tensor traffic. The actual reduction in DRAM traffic depends on
caching.

**Correctness and timing.** I screened eight fused configurations and
retested the fastest one against Step 4. Both used 64 × 128 output tiles,
32 channels per slice, four warps and three stages. Their outputs matched
element for element on the public case. I timed 20 alternating pairs in
a separate run. The 10.113 ms below is the Step 4 mean from this run.
The earlier 8.390 ms belongs to the comparison with the course reference.

| Implementation | Mean (ms) | Sample std. dev. (ms) | Faster in |
| -------------- | --------: | --------------------: | --------: |
| Step 4         |    10.113 |                 0.190 |  11 of 20 |
| Dual GEMM      |    10.233 |                 0.216 |   9 of 20 |

**Profile and resource use.** The three splits remained. A single fused
kernel replaced the two matrix products and the activation, reducing
the launch count from six to four. That kernel accounted for 97.0% of
the fused trace. The following figures are per projection kernel in
Step 4 and per fused kernel in Step 5.

| Resource                 | Step 4 | Dual GEMM |
| ------------------------ | -----: | --------: |
| Registers per thread     |    168 |       255 |
| Shared memory per block  | 48 KiB |    80 KiB |
| Max resident blocks per SM |    3 |         2 |

Lower residency may have made memory latency harder to hide. The
resource counts alone cannot establish the cause. The paired timings
show that the fused version took 1.19% longer on average and won only
9 of 20 pairs, so I kept the separate projections.

## Part 2. Stopping decision

I stopped at Step 4 because the two compensated matrix products still
accounted for 92.68% of the trace. Even eliminating all remaining work
outside them would give at most another 1.079× on that trace if their
durations stayed fixed. Dual GEMM directly targeted the projections,
but its extra resource demands came with no consistent timing benefit.

The final version preserves the per-slice compensation that passed the
course check. The result applies to seed 8846 and the tested shapes.
The matrix dimensions must divide evenly into the tiles, and the
approximation passed with `rtol=atol=1e-2`. Other inputs may have
different numerical errors or favor different tile sizes.

## Part 3. LLM assistance

I used an LLM to adapt the runner to the A100, draft Triton kernels,
interpret traces and write this log. It also ran temporary variants to
compare accumulation orders, pipeline depths and fusion strategies.

The most useful comparison isolated how the three dot products were
accumulated. Adding them directly to the running accumulator left 2,217
mismatches. Summing each slice separately passed the check. The LLM
also proposed sharing X across both projections. I dropped that change
after the paired test showed that fewer launches and less intermediate
traffic did not reliably reduce runtime.
