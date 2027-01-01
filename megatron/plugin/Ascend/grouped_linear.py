"""Dense expert-parameter ownership in MG, grouped GEMM execution in TE-FL."""

import logging
import os
from dataclasses import replace
from functools import lru_cache
from math import prod

import torch

from megatron.plugin.platform import get_platform


@lru_cache(maxsize=8)
def _log_dense_layout(experts, dtype):
    logging.getLogger(__name__).info(
        "[Ascend GroupedLinear] dense parent weight, local_experts=%d dtype=%s", experts, dtype
    )


def supports_dense(config):
    """Validate the parameter layout. TE selects the implementation at execution."""
    supported = (
        get_platform().device_name() == "npu"
        and not config.fp8
        and not config.fp4
        and config.params_dtype in (torch.bfloat16, torch.float16)
        and not config.gradient_accumulation_fusion
        and not config.add_bias_linear
        and not config.moe_single_grouped_bias
        and not config.delay_wgrad_compute
        and not config.overlap_dispatch_backward_with_experts_wgrad
        and not config.cpu_offloading
    )
    if not supported:
        return False

    # The adapter owns a dense Parameter and uses the public split_alignment
    # op. The generic MLP fuser constructs a different TE op without that API.
    fuser = getattr(config, "use_transformer_engine_op_fuser", False)
    for name in ("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM"):
        value = os.getenv(name)
        if value is None and not fuser:
            continue
        if value != "1":
            raise ValueError(
                f"NPU moe_single_grouped_weight=True conflicts with {name}={value!r}. "
                "Use moe_single_grouped_weight=False for per-expert parameters or leave "
                "both flags unset with use_transformer_engine_op_fuser=False."
            )
    return True


def _expert_partition_dim(self):
    """TP axis of one expert's 2-D weight, or None when the layer has no TP layout."""
    return {"column": 0, "row": 1}.get(self._original_parallel_mode)


def set_parallel_attributes(self):
    """Mark expert weights as TP shards so they are not treated as duplicates.

    When explicit_expert_comm clears TE's parallel_mode, the indexed weights receive
    no tensor_model_parallel, so every one of them looks like a duplicate to
    param_is_not_tensor_parallel_duplicate(). Gradient norm, clipping and the zero
    count then keep the expert weights of tensor-parallel rank 0 only. The other
    ranks do not hold copies of them: they hold another shard of each expert when
    the expert TP size is above one, or other experts under expert parallelism.

    The dense parent Parameter needs the same treatment, and its TP axis is shifted
    by one because the expert index occupies dimension 0. The Core default has
    already set allreduce on it, since it iterates over every parameter.
    """
    from megatron.core.extensions.transformer_engine import TEGroupedLinear

    if get_platform().device_name() != "npu":
        return TEGroupedLinear._set_parallel_attributes.__wrapped__(self)
    if (
        self.config.moe_single_grouped_weight
        and not (self.config.fp8 or self.config.fp4)
        and not self.single_grouped_weight
    ):
        raise RuntimeError(
            "NPU dense grouped weights require a consistent layout throughout initialization"
        )
    TEGroupedLinear._set_parallel_attributes.__wrapped__(self)
    part_dim = _expert_partition_dim(self)
    if part_dim is None:
        return

    if getattr(self, "_mg_dense_grouped_weight", False):
        self.weight.tensor_model_parallel = self.explicit_expert_comm
        self.weight.partition_dim = part_dim + 1
        self.weight.partition_stride = 1
    elif self.explicit_expert_comm:
        for i in range(self.num_gemms):
            indexed = getattr(self, f"weight{i}", None)
            if indexed is not None:
                indexed.tensor_model_parallel = True


def make_grouped_weights(self, defer_init=False):
    """Replace TE's per-expert Parameters with one dense parent Parameter.

    TE calls this from reset_parameters() only, and TEGroupedLinear.reset_parameters()
    re-applies the parallel attributes right after, so they are not set here.
    """
    from megatron.core.extensions.transformer_engine import TEGroupedLinear

    if get_platform().device_name() != "npu":
        return TEGroupedLinear.make_grouped_weights.__wrapped__(self, defer_init)
    if getattr(self, "_mg_dense_grouped_weight", False):
        # Already packed. TE re-initializes the parent Parameter in place, and the
        # indexed Parameters no longer exist, so there is nothing to rebuild.
        return
    if not supports_dense(self.config):
        if not (self.config.fp8 or self.config.fp4):
            raise RuntimeError(
                "NPU dense grouped weights require a consistent layout throughout initialization"
            )
        return TEGroupedLinear.make_grouped_weights.__wrapped__(self, defer_init)
    if defer_init:
        return
    if not 0 < self.num_gemms <= 128:
        raise ValueError("NPU dense grouped GEMM requires 1..128 local experts")
    weights = [getattr(self, f"weight{i}") for i in range(self.num_gemms)]
    self.register_parameter(
        "weight",
        torch.nn.Parameter(torch.stack([w.detach() for w in weights])),
        init_fn=self.init_method,
        get_rng_state_tracker=self.get_rng_state_tracker,
        fp8_meta_index=self._offsets["weight"],
    )
    for i in range(self.num_gemms):
        self.register_parameter(f"weight{i}", None)
    self._mg_dense_grouped_weight = True
    _log_dense_layout(self.num_gemms, self.weight.dtype)


def get_weight_tensors(self):
    from megatron.core.extensions.transformer_engine import TEGroupedLinear

    if getattr(self, "_mg_dense_grouped_weight", False):
        # Recreate views after DDP or checkpoint storage rebinding.
        return list(self.weight.unbind(0))
    return TEGroupedLinear._get_weight_tensors.__wrapped__(self)


def _dense_op(self):
    """Bind the current parent without registering a second checkpoint or DDP parameter."""
    from transformer_engine.pytorch import ops

    cached = getattr(self, "_dense_grouped_ops", None)
    if cached is None or cached[0].weight is not self.weight:
        op = ops.GroupedLinear(
            self.num_gemms,
            self.in_features,
            self.out_features,
            bias=False,
            device="meta",
            dtype=self.weight.dtype,
            single_grouped_weight=True,
            split_alignment=1,
        )
        op.weight = self.weight
        # Keep only the operation graph. A new Parameter invalidates the binding,
        # while storage changes on the same Parameter are visible on every call.
        cached = (op, ops.Sequential(op))
        self._dense_grouped_ops = cached
    return cached


def forward_grouped_linear(self, x, m_splits, is_first_microbatch=None):
    from megatron.core.extensions.transformer_engine import TEGroupedLinear

    if not getattr(self, "_mg_dense_grouped_weight", False):
        return TEGroupedLinear._forward_grouped_linear.__wrapped__(
            self, x, m_splits, is_first_microbatch
        )
    # Parameter ownership is fixed at construction; TE-FL dispatches each GEMM.
    if self.use_bias or self.primary_weights_in_fp8:
        raise RuntimeError("Dense NPU grouped layout cannot be used with this configuration")
    if x.device.type != "npu" or x.device != self.weight.device:
        raise ValueError("Dense grouped input and weight must share an NPU device")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("Dense NPU grouped GEMM requires BF16 or FP16 input")
    if x.shape[-1] != self.in_features:
        raise ValueError("Dense grouped input feature dimension does not match the weight")
    # TE checks the counts before uploading them. Do not send a host list to the
    # device just to read it back for validation.
    splits = torch.as_tensor(m_splits, dtype=torch.int64)
    if splits.shape != (self.num_gemms,):
        raise ValueError("Expected one split per local expert")
    x = self.prepare_forward(x, num_gemms=self.num_gemms)
    try:
        if self.fp8 or self.fp8_calibration or self.is_debug_iter():
            raise NotImplementedError(
                "Dense NPU adapter does not support quantized/debug execution"
            )
        op, sequence = _dense_op(self)
        flat = x.reshape(-1, self.in_features)
        if self.weight.dtype == x.dtype and self.weight.is_contiguous():
            out = sequence(flat, splits)
        else:
            # Autocast or a strided parameter must keep its gradient connection to
            # the original parent. Never cache a differentiable cast across steps.
            weight = self.weight.to(dtype=x.dtype).contiguous()
            out = torch.func.functional_call(op, {"weight": weight}, (flat, splits))
        return out.reshape(*x.shape[:-1], self.out_features)
    finally:
        self.end_forward()


def sharded_state_dict_grouped(self, tp_axis_map, prefix="", sharded_offsets=(), metadata=None):
    """Keep the dense parent Parameter visible to distributed optimizer checkpoints."""
    from megatron.core.extensions.transformer_engine import TEGroupedLinear

    sharded_state_dict = TEGroupedLinear._sharded_state_dict_grouped.__wrapped__(
        self, tp_axis_map, prefix, sharded_offsets, metadata
    )
    # Keep the real dense parent identity for distributed optimizer state
    # mapping. Returning only detached expert views loses that identity.
    weight = getattr(self, "weight", None)
    if getattr(self, "_mg_dense_grouped_weight", False):
        from megatron.core.dist_checkpointing.mapping import (
            LocalNonpersistentObject,
            ShardedTensorFactory,
        )

        if (metadata or {}).get('singleton_local_shards', False):
            raise NotImplementedError("Dense grouped weights require singleton_local_shards=False")
        shape = tuple(weight.shape)
        templates = [sharded_state_dict.pop(f"{prefix}weight{i}") for i in range(self.num_gemms)]
        if self.config.gated_linear_unit and _expert_partition_dim(self) == 0:
            from megatron.core.transformer.mlp import apply_swiglu_sharded_factory

            # Match TEGroupedMLP's gate/up mapping before combining the experts.
            # TP shards contain local gate then local up, not a global row interval.
            templates = [
                part
                for template in templates
                for part in apply_swiglu_sharded_factory(
                    template,
                    tuple(
                        (axis, template.global_offset[axis], template.global_shape[axis])
                        for axis in range(template.prepend_axis_num)
                    ),
                ).build()
            ]
        templates = [replace(template, data=None) for template in templates]

        def build(key, tensor, replica_id, flattened_range):
            full = flattened_range is None
            # Express full weights and optimizer slices as rectangular shards;
            # this backend does not accept ShardedTensor.flattened_range.
            start, stop, step = (flattened_range or slice(None)).indices(prod(shape))
            if step != 1:
                raise ValueError("Grouped optimizer shards must be contiguous")
            if start == stop:
                return {"flat": [LocalNonpersistentObject(tensor.reshape(-1))]}
            flat = tensor.reshape(-1)
            shard_size, width = prod(shape) // len(templates), shape[-1]
            shards = []
            for i, template in enumerate(templates):
                first = max(start, i * shard_size)
                end = min(stop, (i + 1) * shard_size)
                while first < end:
                    row, col = divmod(first - i * shard_size, width)
                    count = min(end - first, width - col)
                    if col == 0 and end - first >= width:
                        count = (end - first) // width * width
                    local_shape = (count // width, width) if count >= width else (1, count)
                    local_shape = (1,) * template.prepend_axis_num + local_shape
                    offset = (
                        *template.global_offset[:-2],
                        template.global_offset[-2] + row,
                        template.global_offset[-1] + col,
                    )
                    shards.append(
                        replace(
                            template,
                            key=key,
                            data=flat[first - start : first - start + count].view(local_shape),
                            dtype=tensor.dtype,
                            replica_id=replica_id,
                            local_shape=local_shape,
                            global_offset=offset,
                            axis_fragmentations=None,
                            prepend_axis_num=0,
                        )
                    )
                    first += count
            return {"full" if full else "flat": shards}

        def merge(shards):
            parts = shards["full"] if "full" in shards else shards["flat"]
            tensor = torch.cat([part.reshape(-1) for part in parts])
            return tensor.reshape(shape) if "full" in shards else tensor

        sharded_state_dict[f"{prefix}weight"] = ShardedTensorFactory(
            templates[0].key, weight, build, merge, templates[0].replica_id
        )
    return sharded_state_dict
