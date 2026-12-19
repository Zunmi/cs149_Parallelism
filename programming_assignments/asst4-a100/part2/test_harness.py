"""Check Part 2 against the course CPU reference and time it on a local A100."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from conv2d_numpy import conv2d_cpu_torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import benchmark_us, save_trace


# A100 p99 limits in microseconds (full, 95%). Both pool sizes share a limit.
# Equal limits give the small-image extra-credit cases a single cutoff.
LIMITS_US = {
    (224, torch.float32): (4333, 4680),
    (224, torch.float16): (548, 747),
    (32, torch.float32): (128, 128),
    (32, torch.float16): (45, 45),
}


def performance_fraction(student_us, full_us, relaxed_us):
    if student_us <= full_us:
        return 1.0
    if student_us <= relaxed_us:
        return 0.95
    return 0.0


def test_performance_limits():
    for (height, _), (full, relaxed) in LIMITS_US.items():
        assert performance_fraction(full, full, relaxed) == 1.0
        if height == 224:
            assert performance_fraction(full + 0.01, full, relaxed) == 0.95
            assert performance_fraction(relaxed, full, relaxed) == 0.95
        else:
            assert full == relaxed
        assert performance_fraction(relaxed + 0.01, full, relaxed) == 0.0


def check_output(actual, expected):
    if actual.device != expected.device or actual.dtype != expected.dtype or not actual.is_contiguous():
        raise AssertionError("Check output device, dtype and contiguous NCHW layout.")
    if actual.shape != expected.shape:
        raise AssertionError(f"Expected {expected.shape}, got {actual.shape}")
    if actual.dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


def check_correctness(kernel, device, test_maxpool):
    # Each group is worth 2.5 points. The first group covers four channel pairs.
    groups = [(32, 16, False, 1), (224, 224, False, 1), (224, 224, True, 1)]
    if test_maxpool:
        groups.append((224, 224, True, 2))

    for height, width, use_bias, pool in groups:
        channels = [128, 256] if height == 32 else [256]
        for cin in channels:
            for cout in channels:
                print(f"Checking {height}x{width}, channels={cin}->{cout}, "
                      f"bias={use_bias}, pool={pool}", flush=True)
                x = np.random.rand(4, cin, height, width).astype(np.float32)
                w = np.random.rand(cout, cin, 3, 3).astype(np.float32)
                bias = np.random.rand(cout).astype(np.float32) if use_bias else np.zeros(cout, np.float32)
                inputs = [torch.from_numpy(a).to(device) for a in (x, w, bias)]
                actual = kernel(*inputs, pool_size=pool)
                expected = conv2d_cpu_torch(x, w, bias, pool_size=pool)
                check_output(actual, expected.to(device))
        print("Passed (+2.5)")
    return 2.5 * len(groups)


def measure_case(kernel, height, width, dtype, pool, profile):
    x = torch.rand((1, 256, height, width), device="cuda", dtype=dtype)
    w = torch.rand((256, 256, 3, 3), device="cuda", dtype=dtype)
    bias = torch.rand(256, device="cuda", dtype=dtype)

    def student():
        return kernel(x, w, bias, pool_size=pool)

    def reference(separate_bias=False):
        if separate_bias:
            y = F.conv2d(x, w) + bias[None, :, None, None]
        else:
            y = F.conv2d(x, w, bias)
        return F.max_pool2d(y, pool) if pool == 2 else y

    # Check the timed shape and precision too, including the small-image EC cases.
    check_output(student(), reference())
    direct_us = benchmark_us(reference, warmup=5, iters=20)
    separate_us = benchmark_us(lambda: reference(True), warmup=5, iters=20)
    student_us = benchmark_us(student, warmup=5, iters=20)
    flops = 2 * (height - 2) * (width - 2) * 256 * 256 * 3 * 3
    peak_tflops = 312 if dtype == torch.float16 else 19.5
    mfu = flops / (student_us * 1e6 * peak_tflops)
    print(f"p99 (us): student={student_us:.2f}, cuDNN with bias={direct_us:.2f}, "
          f"separate bias={separate_us:.2f}, estimated MFU={100 * mfu:.2f}%")
    full_us, relaxed_us = LIMITS_US[height, dtype]
    if height == 224:
        print(f"A100 limits (us): full <= {full_us}, 95% <= {relaxed_us}")
    else:
        print(f"A100 extra credit (us): p99 <= {full_us}")
    if profile:
        save_trace(student, profile)

    return performance_fraction(student_us, full_us, relaxed_us)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_maxpool", action="store_true", help="Also test 2x2 max pooling")
    parser.add_argument("--profile", help="Prefix for per-case CUDA timelines (.json)")
    parser.add_argument("--simulate", action="store_true", help="CPU interpreter, correctness only")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Triton selects its interpreter when the decorated kernel is imported.
    if args.simulate:
        os.environ["TRITON_INTERPRET"] = "1"
    simulate = os.environ.get("TRITON_INTERPRET") == "1"
    if simulate and args.profile:
        parser.error("CUDA profiling requires GPU execution.")
    from conv2d import fused_conv2d_maxpool

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    device = "cpu" if simulate else "cuda"
    correctness = check_correctness(fused_conv2d_maxpool, device, args.test_maxpool)
    print(f"Correctness: {correctness:g} points")
    if simulate:
        return

    scores = []
    for height, width in [(224, 224), (32, 16)]:
        points = 0.0
        for pool in ([1, 2] if args.test_maxpool else [1]):
            for dtype in [torch.float32, torch.float16]:
                label = f"{height}x{width}_pool{pool}_{str(dtype).split('.')[-1]}"
                print(f"\nBenchmarking {label}")
                prefix = f"{args.profile}_{label}" if args.profile else None
                fraction = measure_case(fused_conv2d_maxpool, height, width, dtype, pool, prefix)
                weight = 17.5 if pool == 1 else 7.5
                if height == 32:
                    weight = 1.25
                print(f"Points: {fraction * weight:g} / {weight:g}")
                points += fraction * weight
        scores.append(points)
    performance, extra = scores
    print(f"\nPerformance: {performance:g}, extra credit: {extra:g}")
    print(f"Local Part 2 score (excluding writeup): {correctness + performance:g} / "
          f"{60 if args.test_maxpool else 42.5} (+{extra:g} EC)")


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        sys.exit(str(error))
