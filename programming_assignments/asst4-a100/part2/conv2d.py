"""CS149 Assignment 4, Part 2. Fused convolution, bias and optional max pooling."""

import torch
import triton
import triton.language as tl


# TODO: Define your @triton.jit kernel here. Accumulate in float32 on chip.

@triton.jit
def _conv2d_kernel(
    X, W, Bias, Y, 
    CIN:tl.constexpr, COUT:tl.constexpr, 
    IN_H:tl.constexpr, IN_W:tl.constexpr, 
    OUT_H:tl.constexpr, OUT_W:tl.constexpr, 
    FH:tl.constexpr, FW:tl.constexpr, 
    POOL:tl.constexpr, TILES_W:tl.constexpr, 
    BLOCK_M:tl.constexpr, BLOCK_H:tl.constexpr,BLOCK_W:tl.constexpr, BLOCK_K:tl.constexpr
    ):
    
    pid_m = tl.program_id(0)
    pid = tl.program_id(1)
    b = tl.program_id(2)
    
    h0 = (pid // TILES_W) * BLOCK_H
    w0 = (pid % TILES_W) * BLOCK_W
    
    oc = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    
    p = tl.arange(0, BLOCK_H * BLOCK_W)
    h = h0 + (p // BLOCK_W)
    w = w0 + (p % BLOCK_W)
    
    valid = (h < OUT_H) & (w < OUT_W)
    
    acc = tl.zeros((BLOCK_M, BLOCK_H * BLOCK_W), dtype=tl.float32)
    
    for step in range((CIN // BLOCK_K) * FH * FW):
        k0 = (step // (FH * FW)) * BLOCK_K

        uv = step % (FH * FW)
        u = uv // FW
        v = uv % FW

        ic = k0 + tl.arange(0, BLOCK_K)

        weight_offset = (
            (uv * COUT + oc[:, None]) * CIN
            + ic[None, :]
        )

        weight_tile = tl.load(W + weight_offset)

        input_spatial = (h + u) * IN_W + (w + v)
        input_plane = (b * CIN + ic) * IN_H * IN_W

        input_offset = (
            input_plane[:, None] + input_spatial[None, :]
        )

        input_tile = tl.load(
            X + input_offset,
            mask=valid[None, :],
            other=0
        )

        acc = tl.dot(
            weight_tile,
            input_tile,
            acc,
            input_precision="ieee"
        )
            
    bias = tl.load(Bias + oc)
    acc = acc + bias[:,None]
            
    PH: tl.constexpr = BLOCK_H // POOL
    PW: tl.constexpr = BLOCK_W // POOL
            
    if POOL == 2:
        windows = tl.reshape(acc, (BLOCK_M, PH, 2, PW, 2))
        row_max = tl.max(windows,axis=4)
        pooled = tl.max(row_max,axis=2)
        result = tl.reshape(pooled,(BLOCK_M,PH * PW))
    else:
       result = acc
                
    Y_H = OUT_H // POOL
    Y_W = OUT_W // POOL
            
    q = tl.arange(0,PH * PW)
    yh = h0 // POOL + q // PW
    yw = w0 // POOL + q % PW
            
    keep = (yh < Y_H) & (yw < Y_W)
            
    plane = (b * COUT + oc) * Y_H * Y_W
    spatial = yh * Y_W + yw
    offsets = plane[:,None] + spatial[None,:]
            
    tl.store(Y + offsets, result, mask=keep[None,:])
    

def fused_conv2d_maxpool(X, W, bias, pool_size=1):
    """Return a contiguous NCHW tensor with the dtype and device of X."""
    batch_size, in_channels, input_height, input_width = X.shape
    out_channels, weight_channels, filter_height, filter_width = W.shape
    assert weight_channels == in_channels and bias.shape == (out_channels,)
    assert in_channels % 128 == out_channels % 128 == 0
    assert filter_height == filter_width
    assert pool_size in (1, 2)

    out_height = input_height - filter_height + 1
    out_width = input_width - filter_width + 1
    assert out_height % pool_size == out_width % pool_size == 0
    X_out = torch.empty(
        (batch_size, out_channels, out_height // pool_size, out_width // pool_size),
        dtype=X.dtype, device=X.device,
    )

    # TODO: Choose tile sizes and a launch grid, launch your kernel and return X_out.
    
    large_fp16 = X.dtype == torch.float16 and out_width >= 32

    Block_M = 128 if large_fp16 else 64
    Block_H = 4 if large_fp16 else 2
    Block_W = 32 if out_width >= 32 else 8
    Block_K = 32
    
    tiles_h = triton.cdiv(out_height, Block_H)
    tiles_w = triton.cdiv(out_width, Block_W)
    
    grid = (out_channels // Block_M, tiles_h * tiles_w, batch_size)
    
    W_packed = W.permute(2, 3, 0, 1).contiguous()
    
    _conv2d_kernel[grid](
        X, W_packed, bias, X_out,
        in_channels, out_channels,
        input_height, input_width,
        out_height, out_width,
        filter_height,filter_width,
        pool_size,tiles_w,
        Block_M, Block_H, Block_W, Block_K,
        num_warps=4
    )
    
    return X_out
