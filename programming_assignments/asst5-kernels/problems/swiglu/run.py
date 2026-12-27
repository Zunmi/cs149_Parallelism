"""Run the course SwiGLU case locally on an A100."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from reference import check_implementation, generate_input, ref_kernel
from submission import custom_kernel


def benchmark(data):
    kernels = [ref_kernel, custom_kernel]
    times = {kernel: [] for kernel in kernels}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        for kernel in kernels:
            kernel(data)
    torch.cuda.synchronize()

    cache_buffer = torch.empty((32, 1024, 1024), dtype=torch.int64, device="cuda")
    for _ in range(20):
        for kernel in kernels:
            cache_buffer.fill_(42)  # Evict L2 before timing each call.
            start.record()
            result = kernel(data)
            end.record()
            end.synchronize()
            times[kernel].append(start.elapsed_time(end))
            del result
        kernels.reverse()  # Alternate which implementation runs first.

    for kernel in kernels:
        samples = times[kernel]
        print(f"{kernel.__name__}: mean={mean(samples):.3f} ms, std={stdev(samples):.3f} ms, "
              f"runs={len(samples)}")
    print(f"Speedup: {sum(times[ref_kernel]) / sum(times[custom_kernel]):.3f}x")


def profile(data):
    from torch.profiler import ProfilerActivity, profile as capture

    torch.cuda.synchronize()
    with capture(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True) as trace:
        custom_kernel(data)
        torch.cuda.synchronize()
    path = Path("profile_data/swiglu.json")
    path.parent.mkdir(exist_ok=True)
    trace.export_chrome_trace(str(path))
    print(f"Trace: {path}")
    events = json.loads(path.read_text())["traceEvents"]
    ops = {e["args"]["External id"]: e["name"] for e in events
           if e.get("cat") == "cpu_op" and "External id" in e["args"]}
    kernels = [e for e in events if e.get("cat") == "kernel"]
    if not kernels:
        raise RuntimeError("No GPU kernels in trace. Check CUPTI availability.")
    total = sum(e["dur"] for e in kernels)
    print("GPU kernel time (ms, share of summed kernel time)")
    for e in sorted(kernels, key=lambda event: event["ts"]):
        name = ops.get(e["args"].get("External id"), e["name"])
        print(f'{e["dur"] / 1000:8.3f}  {100 * e["dur"] / total:5.1f}%  {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["test", "benchmark", "profile"])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Activate the cellpose environment and check nvidia-smi.")
    print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__} | "
          f"matmul precision: {torch.get_float32_matmul_precision()}")
    spec = (Path(__file__).parent / "test_cases/test.txt").read_text().strip()
    print(spec)
    fields = (field.split(":") for field in spec.split(";"))
    data = generate_input(**{key.strip(): int(value) for key, value in fields})
    x, W, V, b, c, beta = data
    print(f"x={tuple(x.shape)}, W={tuple(W.shape)}, V={tuple(V.shape)}, "
          f"b={tuple(b.shape)}, c={tuple(c.shape)}, beta={beta}")
    output = custom_kernel((x.clone(), W.clone(), V.clone(), b.clone(), c.clone(), beta))
    shape = (*x.shape[:-1], W.shape[1])
    if output.shape != shape or output.dtype != x.dtype or output.device != x.device:
        raise AssertionError(f"Unexpected output: {output.shape}, {output.dtype}, {output.device}")
    ok, message = check_implementation(data, output)
    if not ok:
        raise AssertionError(message)
    print(f"Correctness passed! Output: {tuple(output.shape)}, {output.dtype}")
    del output

    if args.mode == "benchmark":
        benchmark(data)
    elif args.mode == "profile":
        profile(data)


if __name__ == "__main__":
    main()
