import torch
import triton
import triton.language as tl

from task import input_t, output_t


@triton.jit
def _mm_kernel(
    XH, XL, WH, WL, Y,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)

        ix = rows[:, None] * K + k[None, :]
        iw = k[:, None] * N + cols[None, :]

        xh = tl.load(XH + ix)
        xl = tl.load(XL + ix)
        wh = tl.load(WH + iw)
        wl = tl.load(WL + iw)

        part = tl.dot(xl, wh)
        part = tl.dot(xh, wl, part)
        part = tl.dot(xh, wh, part)

        acc += part

    tl.store(Y + rows[:, None] * N + cols[None, :], acc)


@triton.jit
def _split_kernel(A, HI, LO, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size

    a = tl.load(A + offsets, mask=valid, other=0.0)

    hi = a.to(tl.float16)
    lo = (a - hi.to(tl.float32)).to(tl.float16)

    tl.store(HI + offsets, hi, mask=valid)
    tl.store(LO + offsets, lo, mask=valid)


def _split(a):
    hi = torch.empty_like(a, dtype=torch.float16)
    lo = torch.empty_like(hi)

    size = a.numel()
    BLOCK = 1024
    grid = (triton.cdiv(size, BLOCK),)

    _split_kernel[grid](a, hi, lo, size, BLOCK=BLOCK)

    return hi, lo


def _mm(xh, xl, w):
    B, S, K = xh.shape
    M = B * S
    N = w.shape[1]

    BM, BN, BK = 64, 128, 32

    assert M % BM == 0 and N % BN == 0 and K % BK == 0

    wh, wl = _split(w)

    y = torch.empty(
        (B, S, N),
        dtype=torch.float32,
        device=xh.device
    )

    grid = (N // BN, M // BM)

    _mm_kernel[grid](
        xh, xl, wh, wl, y,
        N, K, BM, BN, BK,
        num_warps=4,
        num_stages=3,
    )

    return y


@triton.jit
def _swiglu_kernel(
    P, Q, B, C, Y,
    beta, size,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)

    valid = offsets < size

    cols = offsets % N

    p = tl.load(P + offsets, mask=valid, other=0.0)
    q = tl.load(Q + offsets, mask=valid, other=0.0)

    gate = p + tl.load(B + cols)
    value = q + tl.load(C + cols)

    y = gate * tl.sigmoid(beta * gate) * value

    tl.store(Y + offsets, y, mask=valid)


def custom_kernel(data: input_t) -> output_t:
    x, W, V, b, c, beta = data

    xh, xl = _split(x)

    P = _mm(xh, xl, W)
    Q = _mm(xh, xl, V)

    Y = torch.empty_like(P)

    BLOCK = 1024
    grid = (triton.cdiv(P.numel(), BLOCK),)

    _swiglu_kernel[grid](
        P, Q, b, c, Y, beta, P.numel(),
        N=P.shape[-1], BLOCK=BLOCK,
    )

    return Y