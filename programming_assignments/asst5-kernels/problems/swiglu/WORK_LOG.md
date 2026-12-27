# SwiGLU optimization on NVIDIA A100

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
passed. The local runner used five warm-ups and 20 CUDA-event samples per
implementation, with an L2 eviction pass before each timed call.

| Implementation | Mean (ms) | Sample std. dev. (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Course reference | 32.318 | 0.123 | 1.000× |
| Step 0 | 32.321 | 0.121 | 1.000× |

The original `eval.py benchmark` measured 32.423 ms over four samples.
It uses adaptive stopping. Use the paired local measurements for comparisons.

**Profile and next hypothesis.** A separate CUDA trace recorded eight
kernels. The two FP32 matrix products took 32.761 ms of 34.984 ms summed
kernel time (93.65%). The six elementwise kernels took 2.223 ms. With the
matrix products unchanged, even removing all elementwise time would give
only about 1.068× on this trace. The first experiment will test whether
fusing elementwise operations reduces intermediate traffic and total time
while keeping the two matrix products unchanged.

## Part 2. Stopping decision

<!-- Record the final measurements, remaining bottleneck and reason to stop. -->

## Part 3. LLM assistance

An assistant set up the A100 runner, reproduced the eager baseline and
summarized the first trace.

<!-- Reflect on which suggestions helped and which the experiments ruled out. -->
