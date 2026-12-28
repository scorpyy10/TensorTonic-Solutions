import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, out_ptr, x_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)

    # Load input row
    x = tl.load(x_ptr + row * x_row_stride + cols,mask=cols < n_cols,other=float('-inf'))

    # Numerical stability
    row_max = tl.max(x, axis=0)
    x = x - row_max

    # Exponentiation
    numerator = tl.exp(x)

    # Sum reduction
    denominator = tl.sum(numerator, axis=0)

    # Normalize
    result = numerator / denominator

    # Store output
    tl.store(out_ptr + row * out_row_stride + cols,result,mask=cols < n_cols)


def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch softmax_kernel with one program per row.
    """
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    softmax_kernel[grid](
        x, out, x.stride(0), out.stride(0), N, BLOCK_SIZE=BLOCK_SIZE,
    )