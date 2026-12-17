"""CS149 Assignment 4, Part 1. Vector addition and matrix transpose on A100."""

import torch
import triton
import triton.language as tl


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


def vector_add_tiled(a_vec, b_vec):
    ROW_CHUNK = 256  # TODO: Change this for Step 1.
    n = a_vec.numel()
    out = torch.empty_like(a_vec)
    grid = (triton.cdiv(n, ROW_CHUNK),)
    _add_kernel[grid](a_vec, b_vec, out, n, ROW_CHUNK, 1, num_warps=4)
    return out


def vector_add_stream(a_vec, b_vec):
    FREE_DIM = 2000  # TODO: Change this for Steps 2a and 2b.
    n = a_vec.numel()
    out = torch.empty_like(a_vec)
    grid = (triton.cdiv(n, 128 * FREE_DIM),)
    _add_kernel[grid](a_vec, b_vec, out, n, 128, FREE_DIM, num_warps=4)
    return out


# TODO (Step 3): Define your @triton.jit transpose kernel here.

@triton.jit
def _transpose_kernel(A,B,M,N,TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    rows = tl.program_id(0) * TILE_M + tl.arange(0, TILE_M)
    cols = tl.program_id(1) * TILE_N + tl.arange(0, TILE_N)
    
    inOffsets = rows[:, None] * N + cols[None, :]
    tile = tl.load(A + inOffsets)
    
    tile_t = tl.trans(tile)
    
    outOffsets = cols[:, None] * M + rows[None, :]
    tl.store(B + outOffsets, tile_t)


def matrix_transpose(a_tensor):
    M, N = a_tensor.shape
    assert M % 128 == N % 128 == 0, "Both dimensions must be divisible by 128."
    out = torch.empty((N, M), dtype=a_tensor.dtype, device=a_tensor.device)
    # TODO: Launch your tiled kernel here and return out. Use tl.trans for the transpose.
    
    TILE_M = 32
    TILE_N = 32
    grid = (M // TILE_M, N // TILE_N)
    _transpose_kernel[grid](a_tensor, out, M, N, TILE_M, TILE_N, num_warps=4)
    
    return out
