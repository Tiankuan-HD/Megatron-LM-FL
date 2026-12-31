"""Keep the Megatron projection's training topology alongside its model config."""

from megatron.core import parallel_state as mpu
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.plugin.platform import get_platform

from .recompute import supports_parallel_layout


def _forward(module, x, original):
    # These projections normally receive only tp_group at construction. A
    # caller-provided collection, even a partial one, belongs to the model.
    if (
        not module.sequence_parallel
        or module.config.experimental_attention_variant != "gated_delta_net"
        or hasattr(module, "pg_collection")
        or get_platform().platform_name() != "npu"
        or not supports_parallel_layout()
    ):
        return original(module, x)

    # Keep runtime process groups out of module state between calls. The TP
    # group may be rebuilt or the active parallel context may switch.
    groups = ProcessGroupCollection()
    groups.tp = mpu.get_tensor_model_parallel_group()
    groups.pp = mpu.get_pipeline_model_parallel_group()
    groups.cp = mpu.get_context_parallel_group()
    groups.dp = mpu.get_data_parallel_group()
    module.pg_collection = groups
    try:
        return original(module, x)
    finally:
        del module.pg_collection


def linear_forward(self, x):
    """Keep the original quantization, microbatch and return-value handling."""
    from megatron.core.extensions.transformer_engine import TELinear

    return _forward(self, x, TELinear.forward.__wrapped__)


def norm_linear_forward(self, x):
    """Run the original normalized projection wrapper."""
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear

    return _forward(self, x, TELayerNormColumnParallelLinear.forward.__wrapped__)
