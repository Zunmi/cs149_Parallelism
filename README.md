# Stanford CS149 · Parallel Computing

This repository documents my self-study of **Stanford CS149, Fall 2025**. The projects range from scheduling threads on a multicore CPU to tuning CUDA and Triton kernels on an NVIDIA A100. Each report explains which changes helped, which fell short, and why.

[Programming assignments](#programming-assignments) · [Run an example](#run-an-example) · [Written assignments](#written-assignments) · [Lecture slides](lectures/) · [CUDA C Programming Guide](cuda_c_programming_guide.pdf)

[![Four circle scenes from the Assignment 3 handout showing random circles, a pattern and snow](programming_assignments/asst3/handout/teaser.jpg)](programming_assignments/asst3/REPORT.md#part-3-circle-renderer)

*Scenes from the Assignment 3 handout. The [CUDA renderer](programming_assignments/asst3/render/cudaRenderer.cu) shades pixels in parallel while preserving the order of overlapping circles.*

## Programming assignments

| Assignment | Selected implementation | Analysis |
| --- | --- | --- |
| [1 · Multicore and SIMD](programming_assignments/asst1/) | [Mandelbrot with C++ threads](programming_assignments/asst1/prog1_mandelbrot_threads/mandelbrotThread.cpp), vector intrinsics, ISPC and K-means | [Report in Chinese](programming_assignments/asst1/writeup.md) |
| [2 · Task execution library](programming_assignments/asst2/) | [Spinning and sleeping thread pools](programming_assignments/asst2/part_a/tasksys.cpp) and [asynchronous task graphs](programming_assignments/asst2/part_b/tasksys.cpp) | [Report](programming_assignments/asst2/writeup.md) |
| [3 · CUDA rendering](programming_assignments/asst3/) | SAXPY, [exclusive scan](programming_assignments/asst3/scan/scan.cu) and tile-based circle rendering | [Report](programming_assignments/asst3/REPORT.md) |
| [4 · Triton on A100](programming_assignments/asst4-a100/) | Vector addition, transpose and [fused convolution with max pooling](programming_assignments/asst4-a100/part2/conv2d.py) | [Report](programming_assignments/asst4-a100/REPORT.md) |
| [5 · SwiGLU optimization](programming_assignments/asst5-kernels/) | [Compensated matrix multiplication and fused activation](programming_assignments/asst5-kernels/problems/swiglu/submission.py) | [Work log](programming_assignments/asst5-kernels/problems/swiglu/WORK_LOG.md) |

I ran the CPU experiments on Intel Xeon Gold 6330 processors and the GPU experiments on one NVIDIA A100-SXM4-80GB. Assignment 4 adapts the Trainium2 exercises to Triton on the A100. Assignment 5 focuses on the SwiGLU workload.

### Three results worth exploring

- **Load balance.** Assigning every eighth row to the same worker spread expensive Mandelbrot pixels across eight threads. Median speedups over serial execution reached **7.28×** and **7.04×** on the two views, using [four physical cores](programming_assignments/asst1/LOCAL_EXPERIMENTS.md).
- **Work elimination.** In the [circle renderer](programming_assignments/asst3/REPORT.md#block-level-filtering-and-candidate-compaction), a prefix scan packed the circles that might touch a tile into an ordered list. On `micro2M`, this cut frame time from **1,830 to 92 ms** compared with checking every flag at every pixel. All eight scenes passed image comparison.
- **Fusion has a cost.** In the [SwiGLU benchmark](programming_assignments/asst5-kernels/problems/swiglu/WORK_LOG.md), the final implementation averaged **8.390 ms** against **35.592 ms** for the eager PyTorch reference, a **4.242× speedup**. Fusing both projections eliminated 1 GiB of intermediate tensor reads and writes, but increased register use and won only 9 of 20 paired trials. The final version keeps the projections separate.

## Run an example

Start each example from the repository root.

### CPU · Mandelbrot

On Linux with GNU Make and `g++`, run the serial and eight-thread versions on the same view.

```bash
cd programming_assignments/asst1/prog1_mandelbrot_threads
make
./mandelbrot -t 8 --view 1
cmp mandelbrot-serial.ppm mandelbrot-thread.ppm
```

The program prints both timings and the speedup. If the images match byte for byte, `cmp` exits silently.

### GPU · SwiGLU

The tested environment used Python 3.10, PyTorch 2.10.0+cu128 and Triton 3.6.0 with a CUDA GPU.

```bash
cd programming_assignments/asst5-kernels/problems/swiglu
python run.py test
python run.py benchmark
python run.py profile
```

All three modes check the output against the reference. The benchmark alternates the two implementations over 20 pairs. The profiler writes a separate GPU timeline to `profile_data/swiglu.json`.

## Written assignments

Each answer PDF includes the original questions. The worked solutions cover the graded problems, with practice questions retained for review.

| Problem set | Topics | Answers | Source |
| --- | --- | --- | --- |
| [1](written_assignments/asst1/written_asst1.pdf) | Instruction dependencies, pipeline throughput and SIMD utilization | [PDF](written_assignments/asst1/build/answers.pdf) | [LaTeX](written_assignments/asst1/answers.tex) |
| [2](written_assignments/asst2/written_asst2.pdf) | Load balancing, synchronization and segmented scans | [PDF](written_assignments/asst2/build/answers.pdf) | [LaTeX](written_assignments/asst2/answers.tex) |
| [3](written_assignments/asst3/written_asst3.pdf) | Arithmetic intensity, GPU latency hiding and stencil computations | [PDF](written_assignments/asst3/build/answers.pdf) | [LaTeX](written_assignments/asst3/answers.tex) |
| [4](written_assignments/asst4/written_asst4.pdf) | Cache coherence, locks and concurrent data structures | [PDF](written_assignments/asst4/build/answers.pdf) | [LaTeX](written_assignments/asst4/answers.tex) |

The lecture slides, handouts and starter code come from Stanford CS149. The solutions, local adaptations and measurements here are my study work.
