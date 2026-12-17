"""Select the sequence-parallel TE operation for the supported dense training recipe."""

import torch

from megatron.core import parallel_state as mpu

from .recompute import active_replay, supports_parallel_layout


def _forward(module, x, original):
    if (
        not module.training
        or not isinstance(x, torch.Tensor)
        or x.device.type != "npu"
        or module.config.experimental_attention_variant != "gated_delta_net"
        or not module.sequence_parallel
        or module.tp_size != 4
        or getattr(module.config, "num_moe_experts", None)
        or module.config.tensor_model_parallel_size != module.tp_size
        or module.config.context_parallel_size != 1
        or module.config.pipeline_model_parallel_size != 4
        or module.config.hidden_dropout != 0.0
        or module.config.attention_dropout != 0.0
        or module.config.fp8
        or module.config.fp4
        or module.config.cpu_offloading
        or module.config.delay_wgrad_compute
        or module.config.gradient_accumulation_fusion
        or module.config.add_bias_linear
        or module.config.tp_comm_overlap
        or module.te_quant_params is not None
        or module.te_return_bias
        or not supports_parallel_layout()
        or module.tp_group is not mpu.get_tensor_model_parallel_group()
        or torch.npu.is_current_stream_capturing()
    ):
        return original(module, x)

    from transformer_engine.plugin.core.manager import get_default_manager

    manager = get_default_manager()
    try:
        selected = manager.get_selected_impl_id("sequence_parallel_linear")
    except RuntimeError:
        return original(module, x)
    if selected != "vendor.npu":
        return original(module, x)
    # Only the MLP output projection owns a replay slot. Its weight is TP-sharded.
    recording = active_replay()
    if recording is not None:
        config = module.config
        weight = getattr(module, "weight", None)
        if (
            module.parallel_mode != "row"
            or weight is None
            or not config.ffn_hidden_size
            or config.ffn_hidden_size % module.tp_size
            or weight.shape != (config.hidden_size, config.ffn_hidden_size // module.tp_size)
        ):
            recording = None
    output = manager.call("sequence_parallel_linear", module, x, recording)
    if recording is not None and recording.replaying:
        recording.record_row_result(output)
    if output is None:
        return original(module, x)
    module.is_first_microbatch = False
    return output, None


def linear_forward(self, x):
    from megatron.core.extensions.transformer_engine import TELinear

    return _forward(self, x, TELinear.forward.__wrapped__)


def norm_linear_forward(self, x):
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

    return _forward(self, x, TELayerNormColumnParallelLinear.forward.__wrapped__)
