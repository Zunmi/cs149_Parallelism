# Stanford CS149 · Parallel Computing

This repository documents my self-study of **Stanford CS149, Fall 2025**.

## Programming assignments

| Assignment                                                        | Selected implementation                                                                                                                                               | Analysis                                                                     |
| ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| [1 · Multicore and SIMD](programming_assignments/asst1/)          | [Mandelbrot with C++ threads](programming_assignments/asst1/prog1_mandelbrot_threads/mandelbrotThread.cpp), vector intrinsics, ISPC and K-means                        | [Report in Chinese](programming_assignments/asst1/writeup.md)                 |
| [2 · Task execution library](programming_assignments/asst2/)      | [Spinning and sleeping thread pools](programming_assignments/asst2/part_a/tasksys.cpp) and [asynchronous task graphs](programming_assignments/asst2/part_b/tasksys.cpp) | [Report](programming_assignments/asst2/writeup.md)                            |
| [3 · CUDA rendering](programming_assignments/asst3/)              | SAXPY, [exclusive scan](programming_assignments/asst3/scan/scan.cu) and tile-based circle rendering                                                                    | [Report](programming_assignments/asst3/REPORT.md)                             |
| [4 · Triton on A100](programming_assignments/asst4-a100/)         | Vector addition, transpose and [fused convolution with max pooling](programming_assignments/asst4-a100/part2/conv2d.py)                                                | [Report](programming_assignments/asst4-a100/REPORT.md)                        |
| [5 · SwiGLU optimization](programming_assignments/asst5-kernels/) | [Compensated matrix multiplication and fused activation](programming_assignments/asst5-kernels/problems/swiglu/submission.py)                                          | [Work log](programming_assignments/asst5-kernels/problems/swiglu/WORK_LOG.md) |

I ran the CPU experiments on Intel Xeon Gold 6330 processors and the GPU experiments on one NVIDIA A100-SXM4-80GB. Assignment 4 adapts the Trainium2 exercises to Triton on the A100. Assignment 5 focuses on the SwiGLU workload.

## Written assignments

Each answer PDF includes the original questions. The worked solutions cover the graded problems, with practice questions retained for review.

| Problem set                                     | Topics                                                             | Answers                                           | Source                                        |
| ----------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------- | --------------------------------------------- |
| [1](written_assignments/asst1/written_asst1.pdf) | Instruction dependencies, pipeline throughput and SIMD utilization | [PDF](written_assignments/asst1/build/answers.pdf) | [LaTeX](written_assignments/asst1/answers.tex) |
| [2](written_assignments/asst2/written_asst2.pdf) | Load balancing, synchronization and segmented scans                | [PDF](written_assignments/asst2/build/answers.pdf) | [LaTeX](written_assignments/asst2/answers.tex) |
| [3](written_assignments/asst3/written_asst3.pdf) | Arithmetic intensity, GPU latency hiding and stencil computations  | [PDF](written_assignments/asst3/build/answers.pdf) | [LaTeX](written_assignments/asst3/answers.tex) |
| [4](written_assignments/asst4/written_asst4.pdf) | Cache coherence, locks and concurrent data structures              | [PDF](written_assignments/asst4/build/answers.pdf) | [LaTeX](written_assignments/asst4/answers.tex) |

The lecture slides, handouts and starter code come from Stanford CS149. The solutions, local adaptations and measurements here are my study work.
