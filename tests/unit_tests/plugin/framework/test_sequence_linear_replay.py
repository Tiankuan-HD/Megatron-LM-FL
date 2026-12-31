# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Megatron owns training topology and checkpoint storage, never TE dispatch."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.tensor_parallel import random
from megatron.plugin.Ascend.tensor_parallel import recompute, sequence_linear


@pytest.mark.parametrize('supplied', [True, False])
@pytest.mark.parametrize('fails', [True, False])
def test_projection_scopes_real_groups(monkeypatch, supplied, fails):
    module = SimpleNamespace(
        config=SimpleNamespace(experimental_attention_variant='gated_delta_net'),
        sequence_parallel=True,
    )
    existing = SimpleNamespace(tp=object())
    if supplied:
        module.pg_collection = existing
    monkeypatch.setattr(sequence_linear, 'supports_parallel_layout', lambda: True)
    platform = SimpleNamespace(platform_name=lambda: 'npu')
    monkeypatch.setattr(sequence_linear, 'get_platform', lambda: platform)
    groups = {'tp': 'tensor_model', 'pp': 'pipeline_model', 'dp': 'data', 'cp': 'context'}
    inputs = torch.ones(1)
    for _ in range(2):
        current = {name: object() for name in groups}
        for name, kind in groups.items():
            monkeypatch.setattr(
                sequence_linear.mpu, f'get_{kind}_parallel_group', Mock(return_value=current[name])
            )

        def original(self, x):
            assert self is module and x is inputs
            if supplied:
                assert self.pg_collection is existing
                assert set(vars(existing)) == {'tp'}
            else:
                assert vars(self.pg_collection) == current
            if fails:
                raise ValueError('projection failure')
            return x, None

        if fails:
            with pytest.raises(ValueError, match='projection failure'):
                sequence_linear._forward(module, inputs, original)
        else:
            assert sequence_linear._forward(module, inputs, original) == (inputs, None)
        assert getattr(module, 'pg_collection', None) is (existing if supplied else None)
        assert set(vars(module)) == {'config', 'sequence_parallel'} | (
            {'pg_collection'} if supplied else set()
        )


def test_reentrant_recording_and_nested_queues(monkeypatch):
    monkeypatch.setattr(random, 'IS_CHECKPOINTING', False)
    outer = recompute._Recording((1024, 1024))
    inner = recompute._Recording((0, 0))
    before = recompute._activations.live, recompute._rows.live
    value = torch.randn(2, 4)
    with torch.no_grad(), outer:
        assert random.is_checkpointing()
        outer.apply('gdn', 'g', lambda: value)
        with inner:
            assert recompute.active_replay() is inner
            inner.apply('fa', 'f', lambda: value)
        assert recompute.active_replay() is outer
        outer.apply('fa', 'f', lambda: (value, 7))
        outer.save_row('row', value)
    assert not random.is_checkpointing() and recompute.active_replay() is None
    with torch.enable_grad(), outer:
        torch.testing.assert_close(outer.apply('gdn', 'g', pytest.fail), value)
        with inner:
            assert inner.apply('fa', 'f', lambda: 'recomputed') == 'recomputed'
        torch.testing.assert_close(outer.apply('fa', 'f', pytest.fail), (value, 7))
        cached, invalid = outer.take_row('row')
        assert not invalid
        torch.testing.assert_close(cached, value)
    with torch.enable_grad(), outer as state:
        assert state is None and recompute.active_replay() is None
    assert not random.is_checkpointing()
    assert (recompute._activations.live, recompute._rows.live) == before


@pytest.fixture
def cpu_checkpoint(monkeypatch):
    """Exercise the real MG and TE reentrant functions without accelerator RNG calls."""
    td = pytest.importorskip('transformer_engine.pytorch.distributed')
    from transformer_engine.pytorch import quantization

    monkeypatch.setattr(random, 'IS_CHECKPOINTING', False)
    tracker = SimpleNamespace(get_states=lambda: {}, set_states=lambda state: None)
    monkeypatch.setattr(random, 'get_cuda_rng_tracker', lambda: tracker)
    monkeypatch.setattr(recompute.mpu, 'get_tensor_model_parallel_group', lambda: group)
    group = object()
    for module in (td, random):
        monkeypatch.setattr(module, '_get_cuda_rng_state', lambda **kw: None)
        monkeypatch.setattr(module, '_set_cuda_rng_state', lambda *args, **kw: None)
    monkeypatch.setattr(td, '_get_active_autocast_contexts', lambda: (nullcontext(), nullcontext()))
    monkeypatch.setattr(quantization, 'get_device_compute_capability', lambda: (9, 0))
    monkeypatch.setattr(quantization, '_MXFP8_SUPPORT', (False, ''))
    monkeypatch.setattr(td.activation_recompute_forward, '_is_first_fp8_module', [])
    before = recompute._activations.live, recompute._rows.live
    yield
    assert not random.is_checkpointing() and recompute.active_replay() is None
    assert (recompute._activations.live, recompute._rows.live) == before


@pytest.mark.parametrize('child', ['replay', 'native', 'budget_miss'])
def test_nested_checkpoint_entry_and_retained_backward(monkeypatch, cpu_checkpoint, child):
    """An inner native forward must not leave records on the outer checkpoint."""
    limits = (0, 0) if child == 'budget_miss' else (1024, 1024)
    monkeypatch.setattr(
        recompute, '_limits', lambda x: None if child == 'native' and x.ndim == 2 else limits
    )
    calls = []
    draws = []

    def mark(tag, value):
        recording = recompute.active_replay()
        if recording is not None:
            recording.apply('gdn', tag, lambda: value.detach())
            if recording.replaying:
                assert recording.take_row(tag) == (None, False)
            else:
                recording.save_row(tag, None)

    def inner(x):
        assert random.is_checkpointing()
        calls.append((torch.is_grad_enabled(), recompute.active_replay()))
        mark('inner', x)
        draws.append(torch.rand_like(x))
        return x.sin() * draws[-1]

    def outer(x):
        parent = recompute.active_replay()
        mark('before', x)
        x_child = x.squeeze(1) if child == 'native' else x
        result = recompute.checkpoint(inner, False, x_child)
        assert random.is_checkpointing() and recompute.active_replay() is parent
        mark('after', x)
        return result.view_as(x) + x

    x = torch.randn(4, 1, 8, requires_grad=True)
    y = recompute.checkpoint(outer, False, x)
    assert calls == [(False, None)]
    rng = torch.get_rng_state()
    noise = draws[0].view_as(x)
    torch.testing.assert_close(y, x.sin() * noise + x)
    for retain in (True, False):
        x.grad = None
        y.sum().backward(retain_graph=retain)
        torch.testing.assert_close(x.grad, x.cos() * noise + 1)
        assert torch.equal(torch.get_rng_state(), rng)
        assert not random.is_checkpointing() and recompute.active_replay() is None
        assert calls[-2][0] is False and calls[-1][0] is True
        assert calls[-2][1] is calls[-1][1]
        assert (calls[-1][1] is None) == (child == 'native')
    assert len(calls) == 5
    for draw in draws[1:]:
        torch.testing.assert_close(draw, draws[0], atol=0, rtol=0)


def test_nested_native_failure_restores_parent(monkeypatch, cpu_checkpoint):
    monkeypatch.setattr(recompute, '_limits', lambda x: (1024, 1024))

    def inner(x):
        assert recompute.active_replay() is None
        raise ValueError('nested failure')

    def outer(x):
        parent = recompute.active_replay()
        parent.apply('gdn', 'before', lambda: x)
        with pytest.raises(ValueError, match='nested failure'):
            recompute.checkpoint(inner, False, x)
        assert recompute.active_replay() is parent and parent.replaying is False
        assert random.is_checkpointing()
        raise RuntimeError('outer failure')

    with pytest.raises(RuntimeError, match='outer failure'):
        recompute.checkpoint(outer, False, torch.ones(4, requires_grad=True))


@pytest.mark.parametrize('failure', ['modified', 'skipped', 'order', 'metadata', 'extra'])
def test_replay_error_releases_budgets(failure):
    before = recompute._activations.live, recompute._rows.live
    rec = recompute._Recording((1024, 1024))
    x = torch.ones(2)
    with torch.no_grad(), rec:
        rec.apply('fa', ('mask', 0.125), lambda: x)
        rec.save_row('row', x)
    if failure == 'modified':
        x.add_(1)
    with pytest.raises(RuntimeError), torch.enable_grad(), rec:
        if failure != 'skipped':
            kind = 'gdn' if failure == 'order' else 'fa'
            key = ('mask', 0.25 if failure == 'metadata' else 0.125)
            rec.apply(kind, key, pytest.fail)
            if failure == 'extra':
                rec.apply(kind, key, pytest.fail)
    assert not rec.rows and not rec.ops and recompute.active_replay() is None
    assert (recompute._activations.live, recompute._rows.live) == before


def test_fc2_placeholder_miss_and_mutation(monkeypatch):
    from megatron.plugin.Ascend.tensor_parallel import row_offload

    monkeypatch.setattr(row_offload, 'offload', lambda _: None)
    rec = recompute._Recording((0, 0))
    x = torch.ones(2)
    rec.save_row(None, None)
    rec.save_row('row', x)
    rec.save_row('row', x)
    assert rec.take_row('row') == (None, False)
    assert rec.take_row('row') == (None, False)
    assert rec.take_row('wrong') == (None, True)
    assert rec.take_row('empty') == (None, True)
    rec = recompute._Recording((0, 1024))
    rec.save_row('row', x)
    x.add_(1)
    assert rec.take_row('row') == (None, True)


@pytest.mark.parametrize(
    'stage,maximum,limits',
    [
        (0, 32768, (8, 8)),
        (0, 65536, (12, 4)),
        (1, 65536, (12, 6)),
        (2, 65536, (12, 8)),
        (3, 65536, (12, 8)),
    ],
)
def test_replay_uses_configured_budget_and_preserves_training_args(
    monkeypatch, stage, maximum, limits
):
    import sys

    args = SimpleNamespace(
        seq_length=maximum,
        sequence_parallel=True,
        experimental_attention_variant='gated_delta_net',
        num_experts=None,
        hidden_size=8,
        fp8=None,
        fp4=None,
    )
    original = vars(args).copy()
    monkeypatch.setitem(sys.modules, 'megatron.training', SimpleNamespace(get_args=lambda: args))
    platform = SimpleNamespace(
        platform_name=lambda: 'npu',
        device_name=lambda: 'cpu',
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setattr(recompute, 'get_platform', lambda: platform)
    monkeypatch.setattr(recompute.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(recompute.dist, 'get_world_size', lambda: 64)
    monkeypatch.setattr(recompute.mpu, 'model_parallel_is_initialized', lambda: True)
    monkeypatch.setattr(recompute.mpu, 'get_pipeline_model_parallel_rank', lambda: stage)
    for axis, size in [
        ('tensor_model', 4),
        ('pipeline_model', 4),
        ('virtual_pipeline_model', 2),
        ('context', 1),
        ('data', 4),
    ]:
        monkeypatch.setattr(
            recompute.mpu, f'get_{axis}_parallel_world_size', Mock(return_value=size)
        )
    short_pack = torch.empty(16, 1, 8, dtype=torch.bfloat16)
    assert recompute._limits(short_pack) == tuple(gib << 30 for gib in limits)
    assert vars(args) == original
    for field, value in [
        ('fp8', 'hybrid'),
        ('fp4', True),
        ('num_experts', 8),
        ('seq_length', 65537),
        ('seq_length', 63),
        ('experimental_attention_variant', 'dsv4_hybrid'),
    ]:
        with monkeypatch.context() as local:
            local.setattr(args, field, value)
            assert recompute._limits(short_pack) is None
    assert recompute._limits(short_pack.float()) is None
    monkeypatch.setattr(recompute.mpu, 'get_tensor_model_parallel_world_size', lambda: 1)
    monkeypatch.setattr(recompute.mpu, 'get_context_parallel_world_size', lambda: 8)
    assert recompute._limits(short_pack) is None
    assert vars(args) == original
