"""Bounded pinned BF16 staging for fully offloaded AdamW updates."""

import weakref

import torch

from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import (
    HybridDeviceOptimizer,
    _param_generator,
    cur_platform,
)
from megatron.plugin.Ascend.tensor_parallel.recompute import supports_parallel_layout

_MIB = 1 << 20


def _align(n):
    # BF16 elements, 512-byte start alignment, padding is never transferred.
    return (n + 255) // 256 * 256


def _pin(n):
    buf = torch.empty(n, dtype=torch.bfloat16, device="cpu", pin_memory=True)
    if not buf.is_pinned():
        raise RuntimeError("unregistered host staging buffer")
    return buf


class _StagingPool:
    """Three regular windows and one optional large window, in BF16 elements."""

    def __init__(self, pairs):
        self.buffer = None
        self.window = self.large = self.slots = 0
        self.ready = None
        regular = []
        for param, dst in pairs:
            if not self._eligible(param, dst):
                continue
            count = _align(param.numel())
            if count <= 85 * _MIB // 2:
                regular.append(count)
            else:
                self.large = max(self.large, count)
        self.window = max(regular, default=0)
        self.slots = min(3, len(regular))
        base = self.window * self.slots
        if (base + self.large) * 2 > 1024 * _MIB:
            self.large = 0
        if base + self.large:
            try:
                self.buffer = _pin(base + self.large)
            except (MemoryError, RuntimeError):
                # No transfers have started. Use ordinary copies for this optimizer.
                return

    @staticmethod
    def _eligible(p, dst):
        return (
            p.device.type == "cpu"
            and dst.device.type == "npu"
            and p.dtype == torch.float32
            and dst.dtype == torch.bfloat16
            and p.shape == dst.shape
            and p.is_contiguous()
            and dst.is_contiguous()
            and p.numel() * 2 >= _MIB
        )

    def wait(self):
        # CPU writers must observe DMA completion before they reuse pinned storage.
        if self.ready is not None:
            self.ready.synchronize()
            self.ready = None

    def copy(self, optimizer, destinations, stream):
        self.wait()
        fences = [None] * (self.slots + 1)
        index, offset = -1, 0
        for param in _param_generator(optimizer):
            target = destinations[param]
            n = _align(param.numel())
            if (
                self.buffer is None
                or not self._eligible(param, target)
                or n > max(self.window, self.large)
            ):
                target.data.copy_(param.data, non_blocking=True)
                continue
            if n > self.window:
                slot = self.slots
                start = slot * self.window
            else:
                if index < 0 or offset + n > self.window:
                    if index >= 0:
                        fences[index] = stream.record_event()
                    index = (index + 1) % self.slots
                    offset = 0
                slot = index
                start = index * self.window + offset
                offset += n
            if fences[slot] is not None:
                fences[slot].synchronize()
                fences[slot] = None
            buf = self.buffer.narrow(0, start, param.numel()).view_as(param)
            buf.copy_(param.detach())
            target.data.copy_(buf, non_blocking=True)
            if slot == self.slots:
                fences[slot] = stream.record_event()
        self.ready = stream.record_event()


def register_copy_back(self):
    """Retain the standard hooks for mixed offload and FP32 device parameters."""
    if (
        self.overlap_cpu_optimizer_d2h_h2d
        or self.gpu_optimizer is not None
        or not self.param_update_in_fp32
        or self.offload_fraction != 1.0
        or len(self.cpu_optimizers) != 1
        or not isinstance(self.cpu_optimizers[0], torch.optim.AdamW)
        or not supports_parallel_layout()
        or not any(
            _StagingPool._eligible(param, dst)
            for param, dst in self.cpu_copys_map_gpu_param.items()
        )
    ):
        return HybridDeviceOptimizer._register_param_copy_back_gpu_hook.__wrapped__(self)

    pool = None
    owner = weakref.ref(self)

    @torch.no_grad()
    def copy_back(optimizer, args, kwargs):
        nonlocal pool
        instance = owner()
        if instance is None or instance.cpu_optimizers != [optimizer]:
            raise RuntimeError("Stale CPU optimizer copy-back hook")
        targets = instance.cpu_copys_map_gpu_param
        if pool is None:
            pool = _StagingPool((p, targets[p]) for p in _param_generator(optimizer))
            weakref.finalize(optimizer, pool.wait)
        stream = instance._h2d_stream
        current = cur_platform.current_stream()
        stream.wait_stream(current)
        try:
            with cur_platform.stream(stream):
                pool.copy(optimizer, targets, stream)
            pool.ready.wait(current)
        except BaseException:
            stream.synchronize()
            raise

    self.cpu_optimizers[0].register_step_post_hook(copy_back)
