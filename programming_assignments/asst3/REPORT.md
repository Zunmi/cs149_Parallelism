# CS149 Assignment 3

## Part 1. CUDA SAXPY

The local experiment used an NVIDIA A100-SXM4-80GB (108 SMs, compute capability 8.0) and an Intel Xeon Gold 6330. Both implementations computed `result[i] = 2 * x[i] + y[i]` for 100,000,000 floats with `x[i] = y[i] = i % 10`. The GPU executable used CUDA 13.0 with `-O3 -m64 -arch=sm_80` and ran as `./cudaSaxpy -n 100000000`. The CPU baseline used the serial loop from Assignment 1, compiled with `g++ -O2` and pinned to logical CPU 0.

### Question 1. How does the GPU compare with the sequential CPU?

| Timed operation | Trial 1 (ms) | Trial 2 (ms) | Trial 3 (ms) |
| --- | ---: | ---: | ---: |
| Sequential CPU loop | 119.999 | 101.600 | 98.734 |
| GPU kernel, including launch and synchronization | 0.938 | 0.749 | 0.746 |
| GPU input copies, kernel, and result copy | 241.596 | 244.332 | 236.130 |

Using the fastest of three trials, the CPU loop took 98.734 ms and the kernel took 0.746 ms, a **132× speedup** when the arrays were already in GPU memory. When the inputs started in CPU memory and the result had to come back, the GPU path took 236.130 ms, **2.39× the CPU time**. The end-to-end timer started after device allocation and stopped after the result reached the CPU.

### Question 2. What do the two bandwidth measurements mean?

Each float occupies four bytes. SAXPY reads two floats and writes one per element, giving **1.2 GB of useful work** at this input size. Both timers use this same numerator.

| Measurement | Calculation for trial 3 | Interpretation |
| --- | --- | --- |
| End-to-end effective bandwidth | 1.2 GB / 0.236130 s = **5.08 GB/s** | Useful SAXPY bytes processed per second, including the transfers to and from the GPU |
| Kernel effective bandwidth | 1.2 GB / 0.000746 s ≈ **1,609 GB/s** | Useful SAXPY bytes processed per second while the kernel runs |

NVIDIA specifies **2,039 GB/s** of peak HBM2e bandwidth for the A100 80GB SXM. The kernel reached approximately **79%** of that peak. The program prints 4.733 for the end-to-end measurement because its helper divides bytes by 2³⁰. Its output label says GB/s, but 4.733 GiB/s equals 5.08 decimal GB/s. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)

The host–device copies moved **1.6 GB**. Three 0.4 GB arrays went to the GPU (`x`, `y`, and the initial `result`), and the final 0.4 GB result came back. Only 0.746 ms of the 236.130 ms elapsed inside the kernel timer. Dividing the transferred bytes by the remaining time gives an approximate aggregate copy rate of **6.80 GB/s**. That interval also includes host API and synchronization overhead. No hardware traffic counters were collected.

On this A100 system, `nvidia-smi` reported a **PCIe 4.0 ×16** link. Its nominal bandwidth is about **32 GB/s per direction**. The four copies ran in sequence, so the relevant comparison is the one-way link rate. The estimated 6.80 GB/s achieved about 21% of that rate. Moving the arrays across this link dominated the end-to-end time. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)

#### Copy experiment with pageable and pinned host memory

The SAXPY program uses ordinary pageable host memory from `new[]`. To isolate the cost of moving data, a separate test on the same A100 timed four sequential `cudaMemcpy` calls: three 400 MB copies to the GPU and one 400 MB copy back. The benchmark ran on logical CPU 0 and reused the same page-aligned host buffers. It measured them first as pageable memory, then pinned those same buffers with `cudaHostRegister` before timing. Each row gives the fastest of three trials after one warm-up. The timer covered only the four copies.

| Host memory | Time for 1.6 GB | Effective copy bandwidth |
| --- | ---: | ---: |
| Pageable | 211.12 ms | 7.58 GB/s |
| Pinned | 70.72 ms | 22.62 GB/s |

Pinning the same buffers raised copy throughput by **2.99×**. A pageable allocation has a stable virtual address, but its physical pages can be reclaimed or moved. For a host-to-device copy, CUDA can first copy the data into a pinned staging buffer so that the GPU's direct memory access (DMA) engine has stable pages to read. Registering the application's buffers ahead of time allows DMA to use them directly. This extra staging can cost time even when the original pages stay resident throughout the copy. [NVIDIA CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html#memcpy)

## Part 2. Exclusive Scan and Adjacent Repeats

The exclusive scan pads the working array with zeros to the next power of two. An upsweep computes subtree sums, then a downsweep starting from a zero root computes the sum of the elements before each position. The CPU launches one kernel per tree level. Each thread handles one pair of subtrees, so the launch size follows the number of pairs at that level.

For adjacent repeats, a first kernel marks each equal neighbor pair with a 1. The exclusive scan converts the marks into output offsets in place. A second kernel writes index `i` to its offset whenever the prefix increases from position `i` to `i + 1`. The final prefix gives the total count because the last input element has no right neighbor.

The course checker ran both tests with random inputs on the same local A100-SXM4-80GB, comparing the student binary with the supplied x86-64 reference executable. The table reports the fastest of three timed calls within each run.

| Elements | Scan (ms) | Scan reference (ms) | Find repeats (ms) | Find repeats reference (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 0.278 | 0.782 | 0.575 | 1.424 |
| 10,000,000 | 1.241 | 2.083 | 2.091 | 3.113 |
| 20,000,000 | 2.306 | 3.495 | 3.303 | 4.055 |
| 40,000,000 | 4.352 | 6.131 | 5.521 | 8.171 |

Both tests passed all correctness checks and earned **5/5 each** on the local checker. Full credit on each case requires the student time to be at most 1.20 times the reference time. The find-repeats timer includes the two extra kernels, temporary device allocation and release, and the copy of the match count to the CPU. 

## Part 3. Circle renderer

### Pixel-parallel baseline

The starter renderer assigns one thread to each circle. Two overlapping circles can read the same old pixel color and overwrite each other's contributions. The order in which those threads reach the pixel can also change the result because alpha blending depends on circle order.

I assigned one thread to each pixel and launched a two-dimensional grid of 16 × 16 thread blocks. Each in-bounds thread computes its pixel center once, visits every circle in input order, and calls `shadePixel` with a pointer to its own RGBA pixel. A circle contributes when the pixel center lies inside it. Each pixel has a single writer, so its updates are ordered and require no locks, atomics, or barriers inside the kernel. The host waits for the kernel to finish with `cudaDeviceSynchronize()`. 

### Local checker results

I ran the checker on local with an NVIDIA A100-SXM4-80GB (108 SMs, compute capability 8.0), using CUDA 13.0 and `-O3 -m64 -arch=sm_80`. Both executables rendered 1024 × 1024 images. Each timing run averaged four frames of clearing, animation, and rendering. The checker reported the fastest of three runs for each executable. 

| Scene name | Reference time (ms/frame) | Pixel-parallel time (ms/frame) | Score |
| --- | ---: | ---: | ---: |
| rgb | 0.1363 | 0.1058 | 9 |
| rand10k | 1.0033 | 17.4834 | 2 |
| rand100k | 7.3618 | 147.2582 | 2 |
| pattern | 0.1816 | 2.228 | 2 |
| snowsingle | 4.4473 | 127.0441 | 2 |
| biglittle | 6.0593 | 19.7424 | 5 |
| rand1M | 46.9495 | 1481.4551 | 2 |
| micro2M | 92.7956 | 2995.7118 | 2 |
| **Total** | | | **26/72** |

All eight scenes passed the image correctness check, earning 16 correctness points. The remaining 10 points came from performance on `rgb` and `biglittle`. For an image of width W and height H with N circles, the kernel performs W × H × N pixel–circle tests per frame. On `micro2M` that is 1024 × 1024 × 2,000,000, or roughly 2.10 trillion tests. Even a circle that misses an entire block still gets tested separately by every pixel in that block. The measured frame time was 32.3 times the reference time on that scene. This motivates testing each circle once against a block's bounds so that all 256 pixels can skip circles that miss the block.
