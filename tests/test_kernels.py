import pytest
import torch

from kernels.cuda_reference import cuda_residual_rms_fp8
from kernels.reference import dense_tree_masks, torch_residual_rms_fp8, torch_tree_attention
from kernels.rmsnorm_fp8 import residual_rms_fp8
from kernels.tree_attention import ancestor_bits, tree_paged_attention
from spec_engine.tree import Node


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an RTX 4090 GPU")


@pytest.mark.parametrize("dtype,width,lengths,prefixes", [
    (torch.bfloat16, 128, [1], [0]),
    (torch.bfloat16, 128, [7, 3], [596, 2]),
    (torch.float16, 37, [5, 17], [4, 71]),
    (torch.bfloat16, 64, [32], [33]),
])
def test_tree_paged_attention(dtype, width, lengths, prefixes):
    torch.manual_seed(12)
    device = "cuda"
    q = torch.randn((sum(lengths), 8, width * 2), device=device, dtype=dtype)[..., ::2]
    pages_per_request = [length + prefix for length, prefix in zip(lengths, prefixes, strict=True)]
    total = sum(pages_per_request)
    k = torch.randn((2 * total, 2, width), device=device, dtype=dtype)
    v = torch.randn_like(k)
    pages = (torch.randperm(2 * total, device=device)[:total]).int()
    bits = []
    for length in lengths:
        nodes = [Node(0, (i - 1) // 2 if i else -1, 0, 0.0) for i in range(length)]
        bits.extend(ancestor_bits(nodes))
    qptr = torch.tensor([0, *lengths], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    kptr = torch.tensor([0, *pages_per_request], dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    masks = dense_tree_masks(lengths, pages_per_request, bits, device)
    expected = torch_tree_attention(q, k, v, pages.split(pages_per_request), masks)
    actual = tree_paged_attention(q, k, v, qptr, kptr, pages, torch.tensor(bits, device=device, dtype=torch.int32),
                                  max_queries=max(lengths))
    torch.testing.assert_close(actual, expected, rtol=0.024, atol=0.008)


@pytest.mark.parametrize("implementation", [residual_rms_fp8, cuda_residual_rms_fp8])
@pytest.mark.parametrize("rows,width", [(1, 1), (5, 133), (7, 5120), (0, 65)])
def test_residual_rmsnorm_fp8(implementation, rows, width):
    torch.manual_seed(98)
    x = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.rand(width, device="cuda", dtype=x.dtype) + 0.25
    if rows > 2:
        x[1].zero_()
        residual[1].zero_()
    actual = implementation(x, residual, weight)
    expected = torch_residual_rms_fp8(x, residual, weight)
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[2], expected[2], atol=1e-6, rtol=0.009)
    torch.testing.assert_close(actual[1].float() * actual[2][:, None],
                               expected[1].float() * expected[2][:, None], atol=0.04, rtol=0.12)
