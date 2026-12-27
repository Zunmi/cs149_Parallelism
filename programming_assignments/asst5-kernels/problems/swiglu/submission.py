import torch

from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
    """Step 0: eager FP32 baseline. Optimize this function in later steps."""
    x, W, V, b, c, beta = data
    gate = x @ W + b
    swish_gate = gate * torch.sigmoid(beta * gate)
    value = x @ V + c
    return swish_gate * value
