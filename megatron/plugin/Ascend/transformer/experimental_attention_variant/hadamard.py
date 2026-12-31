# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""Hadamard rotation shared by the Ascend DSA and CSA indexers."""

from functools import lru_cache

import torch

from megatron.plugin.platform import get_platform


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _hadamard_matrix(width, device):
    """Materialize the leading square of the zero-padded Sylvester transform."""
    matrix = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    while matrix.size(0) < width:
        upper = torch.cat((matrix, matrix), dim=1)
        lower = torch.cat((matrix, -matrix), dim=1)
        matrix = torch.cat((upper, lower), dim=0)
    return matrix[:width, :width].contiguous().to(device)


def _hadamard_transform(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Zero-pad the last axis, rotate in FP32, then trim to the original shape."""
    if x.numel() == 0:
        return x.clone()
    width = x.size(-1)
    padded_width = 1 << (width - 1).bit_length()
    rows_per_chunk = max(1, (8 * 1024 * 1024) // padded_width)
    if (
        x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float16)
        and 1 < width <= 256
        and not get_platform().is_matmul_hf32_enabled()
        and not get_platform().is_current_stream_capturing()
    ):
        matrix = _hadamard_matrix(width, x.device)
        with torch.autocast(device_type=x.device.type, enabled=False):
            parts = [
                ((rows.float() @ matrix) * scale).to(x.dtype)
                for rows in x.reshape(-1, width).split(rows_per_chunk)
            ]
        result = parts[0] if len(parts) == 1 else torch.cat(parts)
        return result.reshape_as(x)
    outputs = []
    for rows in x.reshape(-1, width).split(rows_per_chunk):
        values = torch.nn.functional.pad(rows.float(), (0, padded_width - width))
        stride = 1
        while stride < padded_width:
            left, right = values.reshape(rows.size(0), -1, 2, stride).unbind(dim=2)
            values = torch.stack((left + right, left - right), dim=2)
            stride *= 2
        rotated = values.reshape(rows.size(0), padded_width)[:, :width]
        outputs.append((rotated * scale).to(x.dtype))
    return torch.cat(outputs).reshape_as(x)
