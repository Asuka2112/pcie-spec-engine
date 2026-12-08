from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import div_even

from .base import BaseOP, OPList


class _LinearTPImpl(BaseOP):
    """Real implementation of a linear layer with tensor parallelism."""

    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
    ):
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        self.weight = torch.empty(local_osize, local_isize)
        self.bias = torch.empty(local_osize) if has_bias else None
        self._fp8_scale: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_scale is None:
            return F.linear(x, self.weight, self.bias)
        original_shape = x.shape
        matrix, scale = quantize_e4m3(x.reshape(-1, original_shape[-1]).contiguous())
        output = torch._scaled_mm(
            matrix, self.weight.T, scale_a=scale, scale_b=self._fp8_scale,
            out_dtype=x.dtype, bias=self.bias,
        )
        return output.reshape(*original_shape[:-1], self.local_output_size)


    @property
    def fp8_enabled(self) -> bool:
        return self._fp8_scale is not None

    def forward_unit_activation_scale(self, input_fp8: torch.Tensor, output_dtype: torch.dtype):
        assert self._fp8_scale is not None and self.bias is None
        unity = torch.ones_like(self._fp8_scale)
        return torch._scaled_mm(
            input_fp8, self.weight.T, scale_a=unity, scale_b=self._fp8_scale, out_dtype=output_dtype,
        )


class LinearReplicated(_LinearTPImpl):
    """
    Linear layer where weights are replicated (not sharded) across all TP ranks.
    Each GPU holds the full weight matrix.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        super().__init__(
            full_isize=input_size,
            full_osize=output_size,
            local_isize=input_size,
            local_osize=output_size,
            has_bias=has_bias,
        )


class LinearColParallelMerged(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        has_bias: bool,
    ):
        # check that all output sizes are divisible by tp_size
        tp_info = get_tp_info()
        tp_output_sizes = [div_even(size, tp_info.size) for size in output_sizes]
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        super().__init__(input_size, output_size, input_size, tp_output_size, has_bias)


class LinearQKVMerged(_LinearTPImpl):
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()

        local_num_qo = div_even(num_qo_heads, tp_info.size)
        local_num_kv = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        full_isize = hidden_size
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        local_isize = hidden_size
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)


class LinearOProj(_LinearTPImpl):
    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        tp_info = get_tp_info()
        full_isize = input_size
        full_osize = output_size
        local_isize = div_even(input_size, tp_info.size)
        local_osize = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y


class LinearRowParallel(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()
        local_input_size = div_even(input_size, tp_info.size)
        local_output_size = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(input_size, output_size, local_input_size, local_output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y


def quantize_e4m3(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    maximum = torch.finfo(torch.float8_e4m3fn).max
    fp32 = value.float()
    scale = (fp32.abs().amax() / maximum).clamp_min(torch.finfo(torch.float32).tiny)
    return (fp32 / scale).clamp(-maximum, maximum).to(torch.float8_e4m3fn), scale


def materialize_fp8_weights(model: BaseOP, device: torch.device) -> int:
    """Move CPU shards to GPU one layer at a time, quantizing dense TP weights."""
    seen = set()

    def materialize(op: BaseOP) -> int:
        if id(op) in seen:
            return 0
        seen.add(id(op))
        if isinstance(op, OPList):
            return sum(materialize(child) for child in op.op_list)
        count = 0
        for name, value in vars(op).items():
            if name.startswith("_"):
                continue
            if isinstance(value, BaseOP):
                count += materialize(value)
            elif isinstance(value, torch.Tensor):
                tensor = value.to(device)
                if isinstance(op, _LinearTPImpl) and name == "weight":
                    if tensor.shape[0] % 16 == 0 and tensor.shape[1] % 16 == 0:
                        tensor, op._fp8_scale = quantize_e4m3(tensor)
                        count += 1
                setattr(op, name, tensor)
        return count

    return materialize(model)
