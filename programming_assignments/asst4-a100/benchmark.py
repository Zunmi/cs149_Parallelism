"""GPU timing and tracing shared by both parts of Assignment 4."""

import json

import numpy as np
import torch


def benchmark_us(operation, warmup, iters, repeats=1):
    # Capture the timing events too, so short kernels do not measure Python dispatch.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            operation()
    stream.synchronize()

    events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(iters + 1)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        events[0].record()
        for end in events[1:]:
            for _ in range(repeats):
                operation()
            end.record()
    graph.replay()  # Exclude graph initialization from the first sample.
    graph.replay()
    torch.cuda.synchronize()
    times_ms = [start.elapsed_time(end) for start, end in zip(events, events[1:])]
    return float(np.percentile(times_ms, 99)) * 1000 / repeats


def save_trace(operation, name):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True) as trace:
        operation()
        torch.cuda.synchronize()
    filename = f"{name}.json"
    trace.export_chrome_trace(filename)
    print(f"Trace: {filename}")
    with open(filename) as file:
        events = json.load(file)["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    if not kernels:
        raise RuntimeError("No CUDA kernels in trace. Check CUPTI availability.")
    for event in kernels:
        args = event["args"]
        print(f"{event['name']}: {event['dur']:.3f} us, grid={args['grid']}, "
              f"block={args['block']}, registers/thread={args.get('registers per thread', 'n/a')}")
