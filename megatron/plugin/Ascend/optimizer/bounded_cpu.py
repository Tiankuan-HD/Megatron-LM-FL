"""Bound the number of outstanding CPU AdamW gradient copies on Ascend."""

import os

import torch

from megatron.core.optimizer.cpu_offloading import hybrid_optimizer as h


def step_sub_optimizers(self, closure=None):
    """Stage full CPU offload in batches without changing AdamW or its H2D hooks."""
    batch_size = int(os.environ.get("MG_FL_NPU_CPU_GRAD_BATCH_SIZE", "0"))
    optimizers = self.cpu_optimizers
    if (
        batch_size <= 0
        or self.gpu_optimizer is not None
        or self.offload_fraction != 1.0
        or not self.overlap_cpu_optimizer_d2h_h2d
        or not self.param_update_in_fp32
        or closure is not None
        or not all(isinstance(opt, torch.optim.AdamW) for opt in optimizers)
    ):
        return h.HybridDeviceOptimizer._step_sub_optimizers.__wrapped__(self, closure)

    platform = h.cur_platform
    self._d2h_stream.wait_stream(platform.current_stream())
    for start in range(0, len(optimizers), batch_size):
        batch = optimizers[start : start + batch_size]
        with platform.stream(self._d2h_stream):
            self._set_sub_optimizer_grads(cpu_optimizers=batch)

        for optimizer in batch:
            event = self._cpu_optimizer_map_data_event.pop(optimizer, None)
            if event is not None:
                event.synchronize()
            optimizer.step(closure)
            for param in h._param_generator(optimizer):
                param.grad = None
                self.cpu_copy_map_grad.pop(param, None)
