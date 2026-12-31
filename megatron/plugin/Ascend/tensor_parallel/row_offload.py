"""Bounded pinned storage for row-parallel outputs exceeding the device budget."""

import threading
import weakref

import torch

from megatron.plugin.platform import get_platform

_SLOT_BYTES = 160 << 20
_MAX_SLOTS = (10 << 30) // _SLOT_BYTES


class _Buffer:
    def __init__(self, data):
        self.data = data
        self.ready = None


def _version_probe(out):
    # Retain only the shared version counter. set_ would bump out._version.
    # The fresh detached TensorImpl can instead swap its own storage.
    with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
        probe = out.detach()
        probe.data = out.new_empty(0)
    if probe.untyped_storage().nbytes() or probe._version != out._version:
        raise RuntimeError("Cannot retain FC2 version without its storage")
    return probe


class _Copies:
    """One D2H and one H2D stream for the rank's single NPU."""

    def __init__(self, stages, api, slot_bytes):
        self.api = api
        self.max_stages = stages
        self.numel = slot_bytes // 2
        self.device = None
        self.stages = []
        self.cursor = 0
        self.d2h = self.h2d = None

    def pin(self):
        x = torch.empty(self.numel, device="cpu", dtype=torch.bfloat16, pin_memory=True)
        if not self.api.is_pinned(x):
            raise RuntimeError("FC2 host buffer is not pinned")
        return x

    def record(self, t, stream):
        t.record_stream(stream)

    def mark(self, stream):
        event = self.api.Event()
        event.record(stream)
        return event

    @torch.no_grad()
    def save(self, slot, out):
        if self.device is None:
            self.device = out.device
            self.d2h = self.api.Stream(device=out.device)
            self.h2d = self.api.Stream(device=out.device)
        if self.device != out.device:
            raise RuntimeError("Expected one NPU per process")
        compute = self.api.current_stream(out.device)
        if len(self.stages) < self.max_stages:
            self.stages.append(_Buffer(out.new_empty(self.numel)))
        stage = self.stages[self.cursor]
        self.cursor = (self.cursor + 1) % self.max_stages
        if stage.ready is not None:
            compute.wait_event(stage.ready)
        src = stage.data[: out.numel()].view(out.shape)
        self.record(src, compute)
        # Snapshot on the original stream before downstream in-place use.
        src.copy_(out.detach(), non_blocking=True)
        with self.api.stream(self.d2h):
            self.d2h.wait_stream(compute)
            if slot.ready is not None:
                # May still be in use by an earlier checkpoint's H2D.
                self.d2h.wait_event(slot.ready)
            self.record(src, self.d2h)
            slot.data[: out.numel()].view(out.shape).copy_(src, non_blocking=True)
            stage.ready = slot.ready = self.mark(self.d2h)

    @torch.no_grad()
    def load(self, slot, info):
        device, dtype, shape, _stride = info
        with self.api.stream(self.h2d):
            self.h2d.wait_event(slot.ready)
            result = torch.empty(shape, device=device, dtype=dtype)
            result.copy_(slot.data[: result.numel()].view(shape), non_blocking=True)
            slot.ready = self.mark(self.h2d)
        return result

    def join(self, slot, out):
        compute = self.api.current_stream(out.device)
        compute.wait_event(slot.ready)
        self.record(out, compute)


class _HostShard:
    def __init__(self, pool, slot, out):
        self.pool = pool
        self.slot = slot
        self.info = (out.device, out.dtype, out.shape, out.stride())
        self.version = out._version
        self.probe = _version_probe(out)
        self.host_version = slot.data._version
        self.loaded = None
        self.release = weakref.finalize(self, pool.recycle, slot)

    def prefetch(self):
        with self.pool.lock:
            if not self.release.alive:
                raise RuntimeError("FC2 shard already consumed")
            self.loaded = self.pool.io.load(self.slot, self.info)

    def load(self):
        with self.pool.lock:
            if self.probe._version != self.version or self.slot.data._version != self.host_version:
                raise RuntimeError("FC2 shard mutated before replay")
            self.pool.io.join(self.slot, self.loaded)
            self.release()
            return self.loaded


class _Pool:
    def __init__(self):
        self.lock = threading.RLock()
        self.io = _Copies(2, get_platform(), _SLOT_BYTES)
        self.free = []
        self.allocated = 0

    def recycle(self, slot):
        # The next D2H waits on the slot's last DMA event, even for discarded checkpoints.
        with self.lock:
            self.free.append(slot)

    def save(self, out):
        with self.lock:
            if self.free:
                slot = self.free.pop()
            elif self.allocated < _MAX_SLOTS:
                try:
                    slot = _Buffer(self.io.pin())
                except (MemoryError, RuntimeError):
                    return None
                self.allocated += 1
            else:
                return None
            self.io.save(slot, out)
            return _HostShard(self, slot, out)


_pool = None


def offload(output):
    """Use one pool per rank. Unsupported shards are ordinary cache misses."""
    global _pool
    if (
        output.device.type != "npu"
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or output.numel() * output.element_size() > _SLOT_BYTES
    ):
        return None
    if _pool is None:
        _pool = _Pool()
    if _pool.io.device is not None and _pool.io.device != output.device:
        return None
    return _pool.save(output)
