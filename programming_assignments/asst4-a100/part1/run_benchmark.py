"""Check Part 1 kernels against NumPy and measure A100 execution time."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from kernels import matrix_transpose, vector_add_naive, vector_add_stream, vector_add_tiled

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import benchmark_us, save_trace


def benchmark_kernel(kernel, *args, profile_name=None):
    expected = args[0].T if kernel == matrix_transpose else args[0] + args[1]
    tensors = [torch.from_numpy(array).cuda() for array in args]

    def run():
        return kernel(*tensors)

    out = run()
    if not out.is_cuda or out.dtype != torch.float32 or not out.is_contiguous():
        raise AssertionError("Expected a contiguous float32 CUDA output.")
    np.testing.assert_allclose(out.cpu().numpy(), expected)
    print("Correctness passed!")
    time_us = benchmark_us(run, warmup=1, iters=10, repeats=32)
    bytes_moved = sum(array.nbytes for array in args) + expected.nbytes
    print(f"Execution time (p99): {time_us:.3f} us")
    print(f"Effective bandwidth: {bytes_moved / (time_us * 1000):.2f} GB/s")
    if profile_name:
        save_trace(run, profile_name)


def main():
    kernels = {
        "naive": vector_add_naive,
        "tiled": vector_add_tiled,
        "stream": vector_add_stream,
        "transpose": matrix_transpose,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", choices=kernels, required=True)
    parser.add_argument("-n", type=int, required=True, help="Vector length or matrix width")
    parser.add_argument("-m", type=int, help="Matrix height (defaults to width)")
    parser.add_argument("--profile_name", help="Prefix for the CUDA timeline (.json)")
    args = parser.parse_args()
    if args.n <= 0 or (args.m is not None and args.m <= 0):
        parser.error("Dimensions must be positive.")

    rng = np.random.default_rng(149)
    kernel = kernels[args.kernel]
    if kernel == matrix_transpose:
        inputs = [rng.random((args.m or args.n, args.n), dtype=np.float32)]
    else:
        inputs = [rng.random(args.n, dtype=np.float32) for _ in range(2)]
    print(f"Running {kernel.__name__} with shape {inputs[0].shape}")
    try:
        benchmark_kernel(kernel, *inputs, profile_name=args.profile_name)
    except NotImplementedError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
