# Assignment 4: Programming a Machine Learning Accelerator #

**Original course deadline: Thursday Nov 13, 11:59pm**

**100 points total**

## Overview ##

This is the local NVIDIA A100 version of [CS149 Assignment 4](https://github.com/Zunmi/cs149_Parallelism/blob/edc8c294b1e7593cf8eee9ce5c79ee6937e3f9da/programming_assignments/asst4-trainium2/README.md). The problem order, input sizes, written questions, point allocations, and extra-credit tasks follow the course handout. The kernels use Triton, the profiler records NVIDIA GPU activity, and Part 2 uses fixed latency targets calibrated on an A100-SXM4-80GB.

In this assignment, you will learn how to implement and optimize kernels for the NVIDIA A100. Its streaming multiprocessors (SMs) have specialized units for matrix arithmetic and fast on-chip storage. The first part introduces the architecture and data movement patterns through vector addition and a matrix transpose kernel. In the second part you will implement a fused convolution and max pooling layer.

Overall, this assignment will:

1. Give you practice mapping tensor computations onto an accelerator and managing the working set on chip.
2. Show the value of locality-preserving optimizations such as loop blocking and loop fusion.

## Environment Setup ##

Use one NVIDIA A100-SXM4-80GB. The tested environment has Python 3.10, NumPy, PyTorch 2.10.0+cu128, and Triton 3.6.0. From the root of the CS149 repository, run:

```bash
cd programming_assignments/asst4-a100
source install.sh
```

The script checks the active Python environment. On this workstation it can activate the existing `cellpose` Conda environment if the packages are missing. It adds the local CUDA tools to this shell's search path and prints the GPU and package versions. Check that the device is the A100 before interpreting the performance results. Use the same environment for both parts.

Run the commands below from `part1/` or `part2/` as indicated. The benchmark keeps inputs on the device, warms up the kernel, and measures GPU execution with CUDA events during graph replay. JIT compilation, CPU reference computation and transfers between host and device are outside the timing interval. Capture a separate timeline with the profiling flags described below.

## Part 0: Getting familiar with A100 and Streaming Multiprocessor Architecture

### A100 Architecture Overview

The A100-SXM4-80GB in this lab has 108 SMs. CUDA schedules thread blocks on these SMs. Each warp consists of 32 threads. SMs can issue arithmetic and memory instructions for different warps, allowing other warps to make progress while some wait for data. Tensor Cores accelerate supported matrix products. The examples in Part 1 use four warps per Triton program, or 128 CUDA threads.

```text
                    Grid of Triton programs
                              |
           +------------------+------------------+
           |                  |                  |
          SM 0               SM 1       ...    SM 107
      resident blocks    resident blocks    resident blocks
      warps, registers, shared memory, FP32 and Tensor Cores
           |                  |                  |
           +------------------+------------------+
                         shared L2
                              |
                         80 GB HBM2e
```

A kernel can use the whole GPU. The grid and the resources consumed by each block determine how much work can run concurrently. For example, one program with four warps can occupy at most one SM. See the [Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html).

### A100 Memory Hierarchy

Recall the memory hierarchy in Assignment 3. The host prepares the inputs in DRAM. In this assignment the timed computation starts with tensors in GPU memory.

* **HBM2e** backs device global memory. Input and output tensors reside here. The 80 GB SXM model has a peak bandwidth of 2,039 GB/s.
* **L2 and L1** cache data automatically. The A100 has 40 MB of L2 shared across SMs. Repeated reads of a small input may hit cache.
* **Shared memory** is on-chip storage shared by a thread block. The A100 supports up to 164 KB per SM, divided among resident blocks. Layout conversions can use this storage to exchange data between threads.
* **Registers** hold per-thread values, including pieces of the accumulator for a matrix product. Increasing the live tile size can increase register pressure and decrease the number of resident warps.

Triton lets you specify which elements to load, how to compute a tile and when to store it. Its compiler chooses a layout across threads and manages registers and shared memory. A tile is a logical array of values. It need not reside entirely in one kind of physical storage. Think about how many times each input must be loaded and whether you can consume an intermediate result before writing it back. [A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)

## Part 1: Learning Triton with Vector Add and Matrix Transpose (30 points)

In `part1/`, study the three vector addition kernels in `kernels.py`. Then write your own kernel to transpose a 2D matrix. Use `run_benchmark.py` to verify correctness against NumPy, measure execution time, and optionally collect a profile.

```text
usage: run_benchmark.py [-h] --kernel {naive,tiled,stream,transpose} -n N [-m M] [--profile_name PROFILE_NAME]

  --kernel {naive,tiled,stream,transpose}
  -n N                         Vector length or matrix width
  -m M                         Matrix height (defaults to N)
  --profile_name PROFILE_NAME  Prefix for the CUDA timeline (.json)
```

The script uses float32 inputs. It reports p99 in microseconds and effective bandwidth. For these short kernels, each of ten timing samples averages 32 calls to reduce event overhead. The benchmark performs one warm-up call and one untimed graph replay. Effective bandwidth is useful input and output bytes divided by elapsed time. It includes the effects of caching.

### Triton Programming Model:

A kernel written in Python with `@triton.jit` runs once per program in the launch grid. In this exercise each program performs three operations on tiles:

1. **Load** elements from device memory with `tl.load`.
2. **Compute** using the values on chip.
3. **Store** the output with `tl.store`.

Here is the kernel shared by the three vector addition examples, followed by its simplest launch. All examples take two device tensors and return a new device tensor.

```python
@triton.jit
def _add_kernel(a, b, out, n, ROW_CHUNK: tl.constexpr, FREE_DIM: tl.constexpr):
    first = tl.program_id(0) * ROW_CHUNK * FREE_DIM
    for row in range(FREE_DIM):
        offsets = first + row * ROW_CHUNK + tl.arange(0, ROW_CHUNK)
        valid = offsets < n
        x = tl.load(a + offsets, mask=valid, other=0.0)
        y = tl.load(b + offsets, mask=valid, other=0.0)
        tl.store(out + offsets, x + y, mask=valid)


def vector_add_naive(a_vec, b_vec):
    # A single program covers at most one 128-element tile in this example.
    if a_vec.numel() > 128:
        raise ValueError("The naive kernel handles at most 128 elements.")
    out = torch.empty_like(a_vec)
    _add_kernel[(1,)](a_vec, b_vec, out, a_vec.numel(), 128, 1, num_warps=4)
    return out
```

* `_add_kernel[(1,)]` launches one program. `tl.program_id(0)` gives its position in the grid, starting at zero.
* `ROW_CHUNK` and `FREE_DIM` are compile-time integers. In this launch the program processes one row of 128 elements.
* `tl.arange(0, ROW_CHUNK)` creates a block of consecutive offsets. Adding offsets to a pointer specifies a block of addresses. The mask excludes elements past the end of the vector.
* `tl.load` reads the two input tiles. The addition operates element by element, and `tl.store` writes the result to the selected addresses.
* The naive launch covers only 128 elements. Run `python run_benchmark.py --kernel naive -n 128` to try it.

**Triton operations act on blocks of values.** The number of elements in a logical block can differ from the number of threads executing it. A program can process several elements per thread. The vector examples use powers of two for the extent of `tl.arange`. [Triton vector addition tutorial](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)

### Step 1: Chunking Vectors to Parallelize Across 128 CUDA Threads (6 points)

For a vector larger than 128 elements, assign successive chunks to independent programs in a grid. `triton.cdiv` rounds up the program count so that the final program also covers a partial chunk.

```python
def vector_add_tiled(a_vec, b_vec):
    ROW_CHUNK = 1  # TODO: Change this for Step 1.
    n = a_vec.numel()
    out = torch.empty_like(a_vec)
    grid = (triton.cdiv(n, ROW_CHUNK),)
    _add_kernel[grid](a_vec, b_vec, out, n, ROW_CHUNK, 1, num_warps=4)
    return out
```

With `ROW_CHUNK = 1` each program produces just one element. Each program is still launched with four warps. Compare the program count, the useful work per program, and which addresses can be accessed together as the chunk size changes.

**What you need to do:**

1. Run `vector_add_tiled` with `ROW_CHUNK = 1` on 25,600 elements. What was the execution time in microseconds?

   ```bash
   python run_benchmark.py --kernel tiled -n 25600
   ```

2. In `kernels.py`, set `ROW_CHUNK = 128` and repeat the experiment. Record the time in microseconds. How much faster is this than `ROW_CHUNK = 1`? Explain your observations in terms of parallelism within a block and memory access patterns.
3. Set `ROW_CHUNK = 256` and run the same input. Does it execute correctly with 128 threads per block? In one sentence, explain how the number of logical elements relates to the number of physical threads.

### Step 2a: Improved Data Streaming (4 points)

Now change how much data a program processes over its lifetime. Adjacent threads can access neighboring elements of a row, allowing the GPU to coalesce memory accesses. Processing more rows per program lets the program reuse its initial index computation, but also reduces the number of independent programs available to the scheduler.

Think of the vector as a row-major matrix with 128 elements per row. This extends the flattened indexing from Assignment 3. `FREE_DIM` specifies the number of consecutive rows per program. The mapping is implicit in pointer arithmetic, so no copy is required to reshape the input.

```text
                         row 0        row 1        row 2        row 3
Vector indices           0..127       128..255     256..383     384..511
Tiled, ROW_CHUNK=128     program 0    program 1    program 2    program 3
Stream, FREE_DIM=2       program 0    program 0    program 1    program 1
```

```python
def vector_add_stream(a_vec, b_vec):
    FREE_DIM = 2  # TODO: Change this for Steps 2a and 2b.
    n = a_vec.numel()
    out = torch.empty_like(a_vec)
    grid = (triton.cdiv(n, 128 * FREE_DIM),)
    _add_kernel[grid](a_vec, b_vec, out, n, 128, FREE_DIM, num_warps=4)
    return out
```

Look back at the loop in `_add_kernel`. Each iteration reads two rows and writes one row. Changing `FREE_DIM` changes the number of programs in one launch. The actual number of memory transactions depends on the access pattern and the cache hierarchy.

**What you need to do:**

1. Run `python run_benchmark.py --kernel stream -n 25600` with `FREE_DIM = 2`. How many microseconds did it take? What is the speedup relative to `vector_add_tiled` with `ROW_CHUNK = 128`?
2. Change `FREE_DIM` to minimize the number of programs for a vector of 25,600 elements. Choose the smallest value that achieves this minimum. What value did you choose and how long did it take? Compute the speedup relative to both `FREE_DIM = 2` and the tiled kernel with `ROW_CHUNK = 128`. Report ratios below one if the change slowed execution.

### Step 2b: Learning to Use the GPU Profiler (5 points)

There is a trade-off in choosing a program's tile size.

1. Too little work per program can waste lanes and increase scheduling and indexing overhead.
2. Too much work per program can leave too few independent programs to occupy the SMs. Within a program, how well the compiler overlaps memory accesses with computation also matters.

The default profiler uses PyTorch to capture CUDA activity. It works from a remote terminal and saves a trace you can inspect on your own computer. Use the timing runs without profiling for performance comparisons.

**What you need to do:**

1. Increase the vector size tenfold to 256,000. Set `FREE_DIM = 2000` in `vector_add_stream`. From `part1/` run:

   ```bash
   python run_benchmark.py --kernel stream -n 256000 --profile_name stream_256k_fd2k
   ```

   This saves `stream_256k_fd2k.json`. Now set `FREE_DIM = 1000` and run:

   ```bash
   python run_benchmark.py --kernel stream -n 256000 --profile_name stream_256k_fd1k
   ```

2. Read the summary at the end of each run. For each setting, what is the traced kernel duration in seconds? How many thread blocks were launched? How many 128-element rows does each program process? Check your predictions against the reported grid and block dimensions. A grid describes logical work distribution. Measuring physical memory transactions requires hardware counters.

3. Open each JSON file in the [Perfetto trace viewer](https://ui.perfetto.dev/) with **Open trace file**. Expand the GPU stream and select `_add_kernel`. Zoom in on the GPU interval. Inspect the duration, grid, threads per block and registers per thread. Distinguish the CPU launch from the GPU work it enqueues. Compare the CUDA timeline with the summary and the effective bandwidth from the benchmark.

   If GPU performance counters are available, repeat the following command for each setting and inspect the **Speed Of Light**, **Launch Statistics**, and **Occupancy** sections:

   ```bash
   ncu --set detailed --kernel-name regex:_add_kernel --launch-count 1 python run_benchmark.py --kernel stream -n 256000
   ```

   If the driver reports [ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM), use the JSON trace and grid analysis above. Report only the metrics you observed. An event timeline alone cannot establish achieved occupancy or DRAM utilization.

4. Explain the relative execution times for `FREE_DIM = 1000` and `FREE_DIM = 2000`. How can launching more programs reduce execution time even though both variants move the same number of useful bytes? Consider how many SMs the grid can keep busy and how memory latency can be hidden.

### Step 3: Matrix Transpose (15 points = 10 coding + 5 writeup (+ 1 EC))

### Matrix Operations on an A100 SM

The A100 supports matrix products through Tensor Cores. A transpose also changes how matrices map to memory. For a contiguous input, a row consists of adjacent addresses. After a transpose, that row becomes a column. Adjacent elements of an output column are separated by a row stride. The mapping from lanes to elements affects the efficiency of both reads and writes.

A blocked transpose moves a tile into on-chip storage, exchanges the two axes, and writes a tile of the result. Triton can use register rearrangements and shared memory for layout conversions. In Part 2, keep this distinction between the logical shape and the physical layout in mind when you prepare matrices for a dot product.

### Writing the kernel

Open `kernels.py`. Your function takes a contiguous float32 tensor of shape `(M, N)` and returns a contiguous float32 tensor of shape `(N, M)`. Both dimensions are divisible by 128. This is a condition on the test inputs. You choose the tile size.

```python
# TODO (Step 3): Define your @triton.jit transpose kernel here.


def matrix_transpose(a_tensor):
    M, N = a_tensor.shape
    assert M % 128 == N % 128 == 0, "Both dimensions must be divisible by 128."
    out = torch.empty((N, M), dtype=a_tensor.dtype, device=a_tensor.device)
    # TODO: Launch your tiled kernel here and return out. Use tl.trans for the transpose.
    raise NotImplementedError("Step 3: implement matrix_transpose in part1/kernels.py")
```

Implement the transpose in a Triton kernel. For the regular exercise, use [`tl.trans`](https://triton-lang.org/main/python-api/generated/triton.language.trans.html) as your only tile transformation. Index arithmetic, loads, stores and masking are allowed. Allocate and populate the destination. A view such as `a_tensor.T` or a library transpose bypasses the exercise.

> [!TIP]
> Consider where input tile `(i, j)` belongs in the output. Check the stride of each matrix using a rectangular input, for example `-m 256 -n 128`.

**What you need to do:**

1. Fill in the kernel. Run the following command on a 1024 × 1024 matrix and record the execution time in microseconds.

   ```bash
   python run_benchmark.py --kernel transpose -n 1024
   ```

2. Before profiling, predict whether the kernel is memory-bound or compute-bound. Explain your answer. Then use `--profile_name transpose_1024` as in Step 2b. Compare useful bytes per second with a device copy or the vector addition results. Discuss the effect of the cache and explain what your measurements support. If available, include memory and compute throughput counters. A screenshot may supplement your written description.
3. **Extra credit (1 pt).** Optimize latency for `python run_benchmark.py --kernel transpose -n 4096`. Retain the course target of less than 700 μs and measure without `--profile_name`. You may experiment with alternatives to `tl.trans` for this part. Explain how you identified and addressed the bottleneck.

## Part 2: Implementing a Fused Convolution - Max Pool Layer (70 points)

Now that you have practiced moving tiles through the GPU memory hierarchy, implement a convolution followed by a max pooling operation. These are fundamental components of convolutional neural networks (CNNs). Fuse the operations so that the intermediate convolution feature map stays on chip. Write only the final output to global memory.

### A Triton Matrix Multiplication Kernel

Suppose we want to compute `C = A × B`. For a tile of `C` with shape `(TILE_M, TILE_N)`, multiply a tile of `A` with shape `(TILE_M, TILE_K)` by a tile of `B` with shape `(TILE_K, TILE_N)`. Accumulate partial products along the shared dimension `K`. The output tile stays live until all contributions have been added.

For the example below use contiguous FP16 matrices with dimensions divisible by the chosen tile sizes. Use `TILE_M = 64`, `TILE_N = 64` and `TILE_K = 32` as a starting point. These are choices for this example. The available registers and shared memory, layout and precision constrain which configurations are practical. The [Triton matrix multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) discusses these choices in detail.

```python
import triton
import triton.language as tl

@triton.jit
def matmul_tiled(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                 TILE_M: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    rows = tl.program_id(0) * TILE_M + tl.arange(0, TILE_M)
    cols = tl.program_id(1) * TILE_N + tl.arange(0, TILE_N)
    acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for start in range(0, K, TILE_K):
        k = start + tl.arange(0, TILE_K)
        a = tl.load(A + rows[:, None] * K + k[None, :])
        b = tl.load(B + k[:, None] * N + cols[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(C + rows[:, None] * N + cols[None, :], acc)

# A, B and C are preallocated CUDA tensors with compatible dimensions.
M, K = A.shape
N = B.shape[1]
matmul_tiled[(M // 64, N // 64)](A, B, C, M, N, K, 64, 64, 32)
```

* **Input tensors.** `A` is `[M, K]`, `B` is `[K, N]`, and `C` is `[M, N]`. The contraction dimension `K` is the column dimension of `A` and the row dimension of `B`. Only the other two dimensions appear in the result.
* **Looping over tiles.** A two-dimensional grid maps each program to one output tile. The loop inside the program steps through the contraction dimension. The program initializes its private accumulator once.
* **Loading tiles.** The first pointer expression broadcasts row indices against the reduction indices. The second broadcasts reduction indices against column indices. Verify the shapes of both pointer arrays before working through the multiplication.
* **Matrix multiplication.** Each `tl.dot` adds another partial matrix product to the float32 accumulator. FP16 operands can use the Tensor Cores. For the FP32 exercise, specify `input_precision="ieee"` to keep the requested precision. [Triton dot API](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)
* **Storing results.** The program writes its completed result once. The store converts the values to the destination dtype. The example assumes complete tiles. In the convolution exercise, spatial dimensions can leave partial tiles.

### Convolution Layer Overview

Let’s now turn our focus to the convolution layer. Recall the [convolution operation](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dnninference/slide_26) discussed in class. It involves sliding a filter across an __input feature map__, where at each position the filter interacts with the overlapping input region. In each overlapping region, element-wise multiplications are performed between the filter weights and the input region values. The results of these element-wise multiplications are then added together, producing a single value for the corresponding position in the output feature map. This process captures local spatial patterns and relationships among neighboring features.

<p align="center">
  <img src="handout/convolution.png" width=55% height=55%>
</p>

The input feature map often consists of multiple channels. For example, an image usually contains three RGB channels (red, green, and blue). In this case, instead of only computing a weighted sum over the 2D spatial region, the convolution computes the weighted sum of both the 2D spatial region and channel depth. The image below depicts an example of a convolution layer being performed on a 32x32 input image with three RGB channels. In the image, a 5x5x3 filter is applied on the 32x32x3 image to produce a 28x28x1 output feature map.

<p align="center">
  <img src="handout/cs231n_convolution.png" width=55% height=55%>
  <br>
  <em>Source: CS231N https://cs231n.stanford.edu/slides/2025/lecture_5.pdf </em>
</p>

__As seen in the image, each filter produces a single channel of output.__ To generate multiple output channels, multiple filters are applied to the input feature map. In addition to this, each convolution filter also contains a scalar bias value that is to be added to each weighted sum.

The input and output of the convolution operator can be summarized as follows (ignoring bias for now):

<p align="left">
  <img src="handout/conv2d_summary.png" width=50% height=50%>
</p>

Additionally, a [convolution layer](https://pytorch.org/docs/stable/generated/torch.nn.functional.conv2d.html) can take in additional hyper-parameters such as padding and stride in addition to an input feature map, filter weights, and scalar bias. However, we have *simplified the constraints of your convolution* to make implementation easier for you. You need **only to support a stride of 1**, and you do **not have to worry about padding** as we will pad the input feature map for you before it is passed into your kernel.

### Mapping Convolution to Matrix Multiplication

Our objective is to map the convolution operator onto the A100's matrix hardware. Compare the mathematical formulations of convolution and matrix multiplication.

**Conv2D:**

<p align="center">
  <img src="handout/conv2d_formula.png" width=65% height=65%>
</p>

**Matrix Multiplication:**

<p align="center">
  <img src="handout/matmul_formula.png" width=25% height=25%>
</p>

In class we discussed how to convert convolution with many filters into a single large matrix multiplication. Here the convolution is a series of matrix products, one per filter position. This lets us work directly with slices of the image.

> [!NOTE]
> The lecture's patch matrix has one row for every spatial patch. Here, form just the input tiles you need for the current filter position.

<p align="center">
  <img src="handout/conv2d_matmul_diagram.png" width=100% height=100%>
</p>

In this approach, the height and width dimensions of the input feature map are flattened into a single dimension, reshaping the input to `(Height × Width) × Input Channels`. This reshaped input is then multiplied by each position of the filters, where `i` and `j` respectively range from `0` to `Filter Height - 1` and from `0` to `Filter Width - 1`. Each filter slice has a shape of `Input Channels × Output Channels`, and the resulting matrix multiplication contracts along the `Input Channels` dimension. To align the input with each filter slice, the input must be shifted by an offset corresponding to the filter’s current position `(i, j)`. The results of these matrix multiplications are accumulated to produce the output tensor.

The pseudocode below uses the transposed view of the same products. Its rows index output channels, and its columns index output pixels. For filter position `(i, j)`, the shifted input selects the valid spatial region starting at that offset.

```
- Have the input image with shape (Input Channels, Image Height * Image Width)
- Have the filter weights with shape (Filter Height, Filter Width, Input Channels, Output Channels)
- Initialize the output to appropriate shape of (Output Channels, Output Height * Output Width)

# Iterate over the filter height
for i in range(Filter_Height):
    # Iterate over the filter width
    for j in range(Filter_Width):

        # Shift the Input tensor by (i, j) to align with the filter's current position
        input_shifted = shift(input, (i, j))

        # Perform matrix multiplication between the input and the filter slice
        # Note that this is a full matmul, without limit on input sizes
        output += matmul(transpose(weight[i,j,:,:]), input_shifted)
```

> [!NOTE]
> This is an algorithmic description. Your task is to map the shifts, matrix products and accumulation to an efficient implementation on the A100.

### Max Pool Layer Overview
Max pooling layers are commonly used in CNNs between successive convolutional layers to reduce the size of the feature maps. Not only does this prevent excessively large feature maps which can pose a problem for computational resources, but it also reduces the amount of parameters in the CNN which effectively reduces model overfitting.

A max pooling layer operates similarly to a convolution layer in that it slides a filter spatially over an input feature map. However, instead of computing a weighted sum for each overlapping region, the max pooling layer selects the maximum value from each region and stores it in the output feature map. This operation is applied independently to each channel of the feature map, thus the number of channels remains unchanged. For instance, consider a 4x4 input image with three RGB channels passing through a max pooling layer with a 2x2 filter. The resulting output is a 2x2 image with three RGB channels, showing that the spatial dimensions are reduced by a factor of 2 while the number of channels remains the same.

<p align="center">
  <img src="handout/maxpool.png" width=37% height=37%>
</p>

As shown above, a [max pool layer](https://pytorch.org/docs/stable/generated/torch.nn.functional.max_pool2d.html#torch.nn.functional.max_pool2d) typically has separate stride and filter size hyperparameters. Similar to the convolution layer, we have simplified the constraints for the max pooling layer you are required to implement. Instead of defining both parameters, your kernel will use a single parameter, `pool_size`, which corresponds to both the filter size and the stride. The `pool_size` can only be set to either 1 or 2. When `pool_size` is 2, the max pooling operation behaves as shown in the image above. When `pool_size` is 1, the max pooling layer functions as a no-op, producing an output identical to the input. While a `pool_size` of 1 might seem pointless, it actually offers added flexibility for your fused layer, as you will soon see.

### Fusing Convolution and Max Pool

You will implement a Triton kernel that combines the convolution, bias addition and optional max pooling into one fused operation.

<p align="center">
  <img src="handout/fused_kernel.png" width=95% height=95%>
</p>

The diagram above illustrates the calculations your fused kernel would perform on a 6x6 input with a single input channel. The fused kernel performs a standard convolution with one filter and stride of 1. The fused kernel then performs a max pool on the convolution result using a 2x2 pooling filter.

Your fused kernel takes in the following parameters:
  - `X` - A batch of input images. `X` has shape `(Batch Size, Input Channels, Input Height, Input Width)`. You are guaranteed that `Input Channels` will be a multiple of 128.
  - `W` - The convolution filter weights. `W` has shape `(Output Channels, Input Channels, Filter Height, Filter Width)`. You are guaranteed that `Filter Height == Filter Width`. You are also guaranteed that `Output Channels` is a multiple of 128. Choose a weight tile that can be reused on chip.
  - `bias` - The convolution filter biases. `bias` has shape `(Output Channels)`
  - `pool_size` - The size of the max pooling filter and pooling stride. You are guaranteed that the size of the input, the size of the filter, and the `pool_size` would be such that everything is nicely divisible. More concretely, `(Input Height - Filter Height + 1) % Pool Size == 0`.  Notice that if the value of `pool_size` is `1`, then the fused kernel operates as a normal convolution kernel. This gives us the flexibility to choose whether we want max pooling or not.

Both spatial dimensions of the valid convolution output are divisible by `pool_size`. The output is a contiguous tensor of shape `(Batch Size, Output Channels, Output Height / pool_size, Output Width / pool_size)` with the input dtype and device. The input tensors are contiguous. Preserve the tensor order in the function signature.

The [course slides](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dnninference/slide_57) use `INPUT_DEPTH` for our input channels and `LAYER_NUM_FILTERS` for our output channels. The slides and this assignment use different layouts. You can reorganize the data inside your implementation. All preparation performed on each call is included in the timed operation. The NumPy convolution and max pool implementations in `part2/conv2d_numpy.py` illustrate the computation. Think about how to fuse those two loops. For pooling, see [`tl.max`](https://triton-lang.org/main/python-api/generated/triton.language.max.html). For bias addition, consider broadcasting along the spatial dimension.

### What You Need To Do

For this part of the assignment, focus exclusively on the file `part2/conv2d.py`. Complete `fused_conv2d_maxpool` and its Triton kernel. The starter raises a TODO message until you implement it.

#### General Tips

* **Prioritize correctness.** Start with a small image, zero bias and no max pool. Then handle larger images, add bias and fuse the pooling step. Optimize after the tests pass.
  * The test harness orders the cases from easy to hard. Use the default invocation while working on convolution. Add `--test_maxpool` once you implement pooling.
* **Understand your algorithm thoroughly.** Draw the shapes of the shifted input, weight slice and partial result. Identify the contraction dimension. Decide which rows and columns to compute together and which values neighboring programs can reuse.
  * A reshape preserves linear storage order. A transpose changes axis order. Work out the strides for `X` and `W` when forming each input to `tl.dot`.
* **Keep track of tile dimensions.** The output generally occupies more space than one block can hold. For a given output tile, which elements of `X` and `W` are needed? Which dimension might leave a partial tile? How does a 2 × 2 pooling window affect the choice?
* **Order the loops while keeping data locality in mind.** Consider batch, output channels, spatial positions, filter height and width, and tiles of input channels.
  * Aim to keep the partial sums on chip until the corresponding output tile is complete. Think about how many live values are required and how often you write each result to global memory.
  * Then optimize input locality. Experiment with memory layouts and loop order and explain what changes.
* **Use the profiler to guide performance tuning.** Inspect the number of blocks, duration, register count, layout conversion costs and gaps between kernels. When hardware counters are available, investigate Tensor Core activity and memory throughput.

#### Testing

From `part2/` run:

```bash
python3 test_harness.py
python3 test_harness.py --test_maxpool
```

The harness checks float32 results against `conv2d_cpu_torch` in `conv2d_numpy.py`. It uses batch size 4, 3 × 3 filters and stride 1. The 32 × 16 cases cover all four combinations of 128 and 256 input and output channels. The 224 × 224 cases use 256 input and output channels. The harness tests zero bias first, then nonzero bias, and optionally bias with 2 × 2 pooling. Run with `--seed 42` to reproduce the default inputs.

The performance tests use batch size 1, 256 input and output channels, 3 × 3 filters and nonzero bias. They time both float32 and float16 with the requested pooling configurations on large and small images. Each timed shape is also checked against a GPU reference. The float32 checks use relative and absolute tolerances of `1e-5` and `1e-8`. The float16 check uses `1e-3` for both. A failed check stops the run.

For final timings, run without `--profile`. Each configuration uses five warm-up calls, one untimed graph replay and 20 timed calls. Report p99 in microseconds and compare against the fixed A100 targets in the grading guidelines.

#### Writeup and Profiling

Describe your implementation and how you optimized it. Include the tile shapes, data layout, order of loops, and where the intermediate convolution values live. Capture a trace for both precisions with:

```bash
python3 test_harness.py --test_maxpool --profile conv
```

The harness saves a separate trace for each configuration, for example `conv_224x224_pool2_float16.json`. Open it as in Part 1. Identify your kernel, inspect its launch dimensions and duration, and look for any extra GPU kernels that copy or rearrange inputs. Use the unprofiled run to report latency and estimated Model FLOPs Utilization (MFU) for both dtypes.

For this lab, count two FLOPs per convolution multiply-add. Let `H_out` and `W_out` denote the spatial dimensions **before pooling**. Use the following convention for both pooled and unpooled runs:

```text
model FLOPs = 2 × batch × C_out × H_out × W_out × C_in × filter_h × filter_w
MFU = model FLOPs / (p99 seconds × peak FLOPs per second)
```

The timer includes bias and pooling. The FLOP count covers convolution only. Use the A100's dense peaks of **19.5 TFLOP/s for IEEE FP32** and **312 TFLOP/s for FP16 Tensor Cores**. This estimate compares useful model work with peak arithmetic throughput. Hardware counters measure other quantities, such as achieved occupancy. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)

### Tips on Using Triton

* Use `tl.load` and `tl.store` to express data movement and `tl.dot` to multiply two tiles. Keep partial sums in float32. For float32 inputs use `input_precision="ieee"` to match the reference precision.
* Define JIT kernels at module scope. Use `tl.constexpr` for compile-time tile sizes. Keep address calculations in elements, including the stride of each dimension.
* The tensor returned by a load is a tile of values. Use an explicit store to update the output buffer. Guard the tail of a tile with a mask and choose the correct neutral value for the reduction.
* To debug your implementation, run `python3 test_harness.py --simulate`. This selects the [Triton CPU interpreter](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html) before importing your kernel. It runs correctness checks only. Large inputs can take a long time because programs execute sequentially. Retest on the A100 for compilation, numerical correctness and performance.
* Review the [Triton language API](https://triton-lang.org/main/python-api/triton.language.html) for indexing, reductions and supported tile operations.

## Extra Credit

Compare MFU for the smaller images and larger images in the profiler runs. Is there a difference? How would you optimize the fused convolution for smaller images? Consider how many independent output tiles your configuration produces and how much work each SM can execute concurrently.

Up to five points of extra credit will be awarded for solutions that meet the performance goal for smaller images (a stricter target). Your write-up must clearly explain your approach and the steps you took to optimize your solution.

## Grading Guidelines

For correctness, use 32 × 16 and 224 × 224 images. Pass the correctness tests before receiving performance points. The default invocation omits max pooling. Run `--test_maxpool` for the full Part 2 evaluation.

The [local harness](part2/test_harness.py) compares the unrounded student p99 to the fixed limits below. Pool sizes 1 and 2 share the same limits and earn points separately. Times include any per-call layout conversions. The harness also checks the timed outputs against PyTorch and prints two cuDNN timings for comparison. Neither timing affects the score.

| Input | Precision | Full credit (μs) | 95% credit (μs) |
| --- | --- | ---: | ---: |
| 224 × 224 | FP32 | ≤ 4333 | > 4333 to 4680 inclusive |
| 224 × 224 | FP16 | ≤ 548 | > 548 to 747 inclusive |
| 32 × 16 | FP32 | ≤ 128 | No partial credit |
| 32 × 16 | FP16 | ≤ 45 | No partial credit |

Times above the last applicable limit earn zero for that case. The small images count only toward extra credit. These are local self-study scores. The Trainium2 grader uses its own hardware and NKI submissions.

**Calibration.** A separate four-warp Triton direct convolution used IEEE FP32 or FP16 inputs, FP32 accumulation, bias and optional fused pooling. Each candidate ran five unprofiled p99 trials per pool size on the A100. For each image size and precision, we selected the tile with the lowest worst-case median across the two pool sizes. The full-credit limit is 1.20 times that median, rounded to the nearest microsecond. For large images, we multiplied the rounded limit by the [original grader's ratio](https://github.com/Zunmi/cs149_Parallelism/blob/edc8c294b1e7593cf8eee9ce5c79ee6937e3f9da/programming_assignments/asst4-trainium2/part2/test_harness.py#L111-L116) of relaxed to full limits (4964/4596 for FP32, 1365/1002 for FP16) and rounded again. The [calibration measurements](REPORT.md#part-2-calibration) are independent of the submitted kernel.

**Write Up: 30 Points**
  - Part 1 Questions: 20 Points
  - Part 2 Questions: 10 Points

**Correctness of Matrix Transpose Kernel: 10 points (+1 Point Performance EC)**

**Correctness of Fused Convolution - MaxPool Kernel: 10 Points**
  - With Small Images: 2.5 points
  - With Large Images: 2.5 points
  - With Bias Addition: 2.5 points
  - With Max Pool: 2.5 points

**Performance of Fused Convolution - MaxPool Kernel: 50 Points (+5 Points EC)**
  - Without Max Pool (float16): 17.5 points
  - Without Max Pool (float32): 17.5 points
  - With Max Pool (float16): 7.5 points
  - With Max Pool (float32): 7.5 points
  - Without Max Pool on Smaller Images (float16): 1.25 points EC
  - Without Max Pool on Smaller Images (float32): 1.25 points EC
  - With Max Pool on Smaller Images (float16): 1.25 points EC
  - With Max Pool on Smaller Images (float32): 1.25 points EC

## Hand-in Instructions

Keep the same two deliverables for this local version:

1. Write your answers in `REPORT.md` and export the writeup as `writeup.pdf`. If working with a partner, include both names.
2. Run `sh create_submission.sh` from `asst4-a100/` to create `asst4.tar.gz`. Check the archive for these two files:
   * `part1/kernels.py` containing your matrix transpose kernel.
   * `part2/conv2d.py` containing your fused convolution and max pool kernel.
