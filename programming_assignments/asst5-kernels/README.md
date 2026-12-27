# CS149 Assignment 5 · SwiGLU on A100

Optimize `custom_kernel(data)` in [submission.py](problems/swiglu/submission.py).
Keep the [reference](problems/swiglu/reference.py) and [public case](problems/swiglu/test_cases/test.txt) unchanged.

```bash
conda activate cellpose
cd /data/users/huanghao/cs149/programming_assignments/asst5-kernels/problems/swiglu
python run.py test
python run.py benchmark
python run.py profile
```

The local environment uses Python 3.10, PyTorch 2.10.0+cu128 and Triton 3.6.0.
For `data = (x, W, V, b, c, beta)`, compute `g = x @ W + b` and return
`g * sigmoid(beta * g) * (x @ V + c)`. The public case uses FP32, seed 8846,
`x[256, 64, 2048]`, `W,V[2048, 4096]`, `b,c[4096]` and `beta = 1.0`.

- All modes check the CUDA output shape `[256, 64, 4096]`, dtype, device and values (`rtol=atol=1e-2`).
- `benchmark` warms up each implementation five times, then measures 20 alternating pairs using CUDA events. L2 eviction occurs before timing. Speedup is reference mean time divided by your mean time on the same A100.
- `profile` traces one call, reports each GPU kernel's share of summed kernel time and writes `profile_data/swiglu.json`.

## Work log and handin

For each significant experiment, save the code and update [WORK_LOG.md](problems/swiglu/WORK_LOG.md).
Describe the design, runtime, profiler evidence, suspected bottleneck and next change.
Finish by explaining why you stopped and how LLM assistance affected your work.
The course handin is one ZIP containing `handin.pdf` and the corresponding code snapshots.

The original rubric awards 80 points for basic improvements, 95 for a solid investigation
guided by measurements, and up to 110 for exceptional results. There is no fixed A100 time target.
