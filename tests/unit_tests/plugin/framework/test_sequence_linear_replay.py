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
    outer = recompute._Recording(recompute._ReplayPolicy(1024, 1024))
    inner = recompute._Recording(recompute._ReplayPolicy(0, 0))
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
    budget = 0 if child == 'budget_miss' else 1024
    limits = recompute._ReplayPolicy(budget, budget)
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
    monkeypatch.setattr(recompute, '_limits', lambda x: recompute._ReplayPolicy(1024, 1024))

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
    rec = recompute._Recording(recompute._ReplayPolicy(1024, 1024))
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
    # Zero bytes still exercises dense row offload and the TP vote.
    rec = recompute._Recording(recompute._ReplayPolicy(0, 0))
    assert not rec.local_only
    x = torch.ones(2)
    rec.save_row(None, None)
    rec.save_row('row', x)
    rec.save_row('row', x)
    assert rec.take_row('row') == (None, False)
    assert rec.take_row('row') == (None, False)
    assert rec.take_row('wrong') == (None, True)
    assert rec.take_row('empty') == (None, True)
    rec = recompute._Recording(recompute._ReplayPolicy(0, 1024))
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
    assert recompute._limits(short_pack) == recompute._ReplayPolicy(*(gib << 30 for gib in limits))
    monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY', '1')
    monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY_MAX_MIB', 'invalid')
    assert recompute._limits(short_pack) == recompute._ReplayPolicy(*(gib << 30 for gib in limits))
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


def _set_layout(monkeypatch, args, *, tp, pp, dp, ep, etp, edp, cp=1):
    """Represent the last rank of both meshes without starting any collectives."""
    world = tp * pp * dp * cp
    args.world_size = world
    args.sequence_parallel = tp > 1
    monkeypatch.setattr(recompute.dist, 'get_world_size', lambda: world)
    monkeypatch.setattr(recompute.dist, 'get_rank', lambda group: group.size() - 1)
    for axis, size in [
        ('tensor_model', tp),
        ('pipeline_model', pp),
        ('context', cp),
        ('data', dp),
        ('expert_model', ep),
        ('expert_tensor', etp),
        ('expert_data', edp),
    ]:
        group = recompute.dist.ProcessGroup(size - 1, size)
        setattr(args, f'{axis}_parallel_size', size)
        monkeypatch.setattr(recompute.mpu, f'get_{axis}_parallel_group', Mock(return_value=group))
        monkeypatch.setattr(
            recompute.mpu, f'get_{axis}_parallel_world_size', Mock(return_value=size)
        )


def _activation(width=3072):
    return torch.empty(1, 1, width, dtype=torch.bfloat16, requires_grad=True)


@pytest.fixture
def moe_replay(monkeypatch):
    """Model the live TP4/PP2/EP16 process groups without initializing a backend."""
    import sys

    args = SimpleNamespace(
        experimental_attention_variant='gated_delta_net',
        sequence_parallel=True,
        seq_length=65536,
        num_experts=256,
        hidden_size=3072,
        bf16=True,
        params_dtype=torch.bfloat16,
        fp16=False,
        fp8=None,
        fp4=None,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        recompute_granularity='full',
        recompute_method='uniform',
        recompute_num_layers=1,
    )
    monkeypatch.setitem(sys.modules, 'megatron.training', SimpleNamespace(get_args=lambda: args))
    monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY', '1')
    monkeypatch.delenv('MG_ASCEND_MOE_FA_REPLAY_MAX_MIB', raising=False)
    platform = SimpleNamespace(
        platform_name=lambda: 'npu',
        device_name=lambda: 'cpu',
        total_memory=Mock(return_value=64 << 30),
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setattr(recompute, 'get_platform', lambda: platform)
    monkeypatch.setattr(sequence_linear, 'get_platform', lambda: platform)
    monkeypatch.setattr(recompute.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(recompute.mpu, 'model_parallel_is_initialized', lambda: True)
    monkeypatch.setattr(
        recompute.mpu, 'get_virtual_pipeline_model_parallel_world_size', lambda: None
    )
    monkeypatch.setattr(
        recompute.mpu, 'get_dualpipev_pipeline_model_parallel_world_size', lambda: None
    )
    _set_layout(monkeypatch, args, tp=4, pp=2, dp=8, ep=16, etp=1, edp=2)
    return args


def test_moe_replay_is_local_and_requires_supported_training(monkeypatch, moe_replay):
    original = vars(moe_replay).copy()
    x = _activation()
    assert not recompute.supports_parallel_layout()
    for rows in (1, 15007, 16384):
        assert recompute._limits(x.expand(rows, -1, -1)) == recompute._ReplayPolicy(
            8 << 30, 0, local_only=True
        )
    for invalid in (
        x.float(),
        x.half(),
        torch.empty(x.shape, layout=torch.sparse_coo, dtype=x.dtype),
        x[..., :0],
        x[:0],
        x.squeeze(1),
        x.expand(1, 2, -1),
        x.expand(16385, -1, -1),
    ):
        assert recompute._limits(invalid) is None
    with torch.inference_mode():
        inference = _activation()
        assert recompute._limits(x) is None
    assert recompute._limits(inference) is None
    monkeypatch.setattr(recompute.mpu, 'get_expert_model_parallel_group', pytest.fail)
    for flag in ('', '0', 'true', None):
        if flag is None:
            monkeypatch.delenv('MG_ASCEND_MOE_FA_REPLAY')
        else:
            monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY', flag)
        assert recompute._limits(x) is None
    assert vars(moe_replay) == original


@pytest.mark.parametrize('flag', [None, 'auto'])
def test_automatic_moe_replay_budget(monkeypatch, moe_replay, flag):
    if flag is None:
        monkeypatch.delenv('MG_ASCEND_MOE_FA_REPLAY')
    else:
        monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY', flag)
    budget = recompute._Budget()
    monkeypatch.setattr(recompute, '_activations', budget)
    platform = recompute.get_platform()
    platform.current_device = lambda: 2
    platform.get_device_properties = lambda index: SimpleNamespace(name='Ascend910_93')
    platform.free_memory = Mock(return_value=6 << 30)
    x = SimpleNamespace(
        device=SimpleNamespace(index=2), shape=(4096, 1, 3072), is_inference=lambda: False
    )

    def limits():
        return recompute._moe_limits(moe_replay, x, platform)

    moe_replay.transformer_impl = 'transformer_engine'
    assert limits() is None
    moe_replay.sft_packing = True
    assert limits() == recompute._ReplayPolicy(3 << 30, 0, local_only=True)
    assert budget.reserve(1 << 30, 3 << 30)
    platform.free_memory.return_value = 24 << 30
    assert limits().activation_bytes == 3 << 30
    platform.free_memory.assert_called_once_with(2)
    budget.release(1 << 30)
    assert limits().activation_bytes == 8 << 30
    platform.free_memory.return_value = 6 << 30
    platform.memory_stats = lambda index: {
        'reserved_bytes.all.current': 40 << 30,
        'active_bytes.all.current': 32 << 30,
        'inactive_split_bytes.all.current': 2 << 30,
    }
    assert limits().activation_bytes == 6 << 30
    monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY_MAX_MIB', '128')
    assert limits().activation_bytes == 128 << 20
    for invalid in (None, 0, -1, True, 65 << 30):
        platform.free_memory.return_value = invalid
        assert limits() is None
    platform.free_memory = pytest.fail
    moe_replay.deterministic_mode = True
    assert limits() is None
    moe_replay.deterministic_mode = False
    platform.get_device_properties = lambda index: SimpleNamespace(name='Ascend910B')
    assert limits() is None


def test_moe_replay_budget_uses_activation_device(monkeypatch, moe_replay):
    platform = recompute.get_platform()
    x = _activation()
    assert recompute._limits(x) == recompute._ReplayPolicy(8192 << 20, 0, local_only=True)
    platform.total_memory.assert_called_once_with(x.device.index)
    for invalid in (None, True, -1, 0, 4 << 30, 8 << 30):
        platform.total_memory.return_value = invalid
        assert recompute._limits(x) is None
    platform.total_memory.return_value = (8 << 30) + 1
    assert recompute._limits(x).activation_bytes == 8 << 30
    platform.total_memory.return_value = 64 << 30
    for mib in (1, 8192, 12288, 65535):
        monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY_MAX_MIB', str(mib))
        assert recompute._limits(x) == recompute._ReplayPolicy(mib << 20, 0, local_only=True)
        platform.total_memory.assert_called_with(x.device.index)
    # Compare bytes before rounding. The device can have a fractional MiB.
    monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY_MAX_MIB', '65536')
    assert recompute._limits(x) is None
    platform.total_memory.return_value = (64 << 30) + 1
    assert recompute._moe_budget(platform, 6) == 64 << 30
    platform.total_memory.assert_called_with(6)
    for invalid in (None, True, 0, -1, '68719476736'):
        platform.total_memory.return_value = invalid
        assert recompute._limits(x) is None


def test_local_replay_never_enters_row_protocol_even_with_space():
    rec = recompute._Recording(recompute._ReplayPolicy(1024, 1024, local_only=True))
    before = recompute._rows.live
    rec.save_row('row', torch.ones(2))
    assert rec.local_only and not rec.rows and recompute._rows.live == before
    assert rec.take_row('row') == (None, False)


def test_moe_replay_rejects_invalid_budget(monkeypatch, moe_replay):
    x = _activation()
    for value in (
        '',
        ' ',
        ' 1',
        '1\n',
        '0',
        '-1',
        '+1',
        '1.5',
        '1e3',
        '0x1',
        '４',
        'NaN',
        '65536',
        '65537',
        '9' * 5000,
    ):
        monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY_MAX_MIB', value)
        assert recompute._limits(x) is None


def test_moe_live_budget_counts_backing_storage_and_preserves_misses(monkeypatch, moe_replay):
    monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY_MAX_MIB', '1')
    limits = recompute._limits(_activation())
    first, second = recompute._Recording(limits), recompute._Recording(limits)
    view = torch.ones(1 << 19, dtype=torch.bfloat16)[:1]
    small = torch.zeros_like(view)
    with torch.no_grad(), first:
        first.apply('fa', 'a', lambda: (view, None))
    assert recompute._activations.live == 1 << 20
    with torch.no_grad(), second:
        second.apply('gdn', 'b', lambda: small)
    with torch.enable_grad(), first:
        result, _ = first.apply('fa', 'a', pytest.fail)
        assert torch.equal(result, view)
    assert recompute._activations.live == 0
    # Freeing the first checkpoint does not turn a previous miss into a hit.
    with torch.enable_grad(), second:
        assert second.apply('gdn', 'b', lambda: small) is small
    third = recompute._Recording(limits)
    with torch.no_grad(), third:
        third.apply('gdn', 'b', lambda: small)
        third.apply('fa', 'a', lambda: view)
    assert recompute._activations.live == small.element_size()
    with torch.enable_grad(), third:
        assert torch.equal(third.apply('gdn', 'b', pytest.fail), small)
        assert third.apply('fa', 'a', lambda: view) is view
    assert recompute._activations.live == 0


@pytest.mark.parametrize(
    'tp,pp,dp,ep,etp,edp,experts,width,length',
    [
        (4, 2, 8, 16, 1, 2, 256, 3072, 65536),
        (8, 2, 4, 8, 1, 4, 128, 2048, 131072),
        (2, 3, 6, 3, 2, 2, 27, 1536, 65538),
        (4, 4, 1, 1, 4, 1, 8, 4096, 8192),
        (2, 1, 4, 2, 4, 1, 24, 768, 1024),
        (1, 2, 4, 4, 1, 1, 12, 512, 65537),
        (1, 1, 1, 1, 1, 1, 3, 384, 1),
    ],
)
def test_moe_replay_uses_live_meshes(
    monkeypatch, moe_replay, tp, pp, dp, ep, etp, edp, experts, width, length
):
    args = moe_replay
    _set_layout(monkeypatch, args, tp=tp, pp=pp, dp=dp, ep=ep, etp=etp, edp=edp)
    args.num_experts, args.hidden_size, args.seq_length = experts, width, length
    original = vars(args).copy()
    x = _activation(width)
    assert recompute._limits(x) == recompute._ReplayPolicy(8 << 30, 0, local_only=True)
    assert recompute._limits(x.expand(length // tp, -1, -1)) == recompute._ReplayPolicy(
        8 << 30, 0, local_only=True
    )
    assert recompute._limits(x.expand(length // tp + 1, -1, -1)) is None
    assert vars(args) == original
    assert not sequence_linear.supports_parallel_layout()
    module = SimpleNamespace(sequence_parallel=args.sequence_parallel, config=args)

    def projection(self, inp):
        assert not hasattr(self, 'pg_collection')
        return inp, None

    assert sequence_linear._forward(module, x, projection) == (x, None)
    args.sequence_parallel = not args.sequence_parallel
    assert recompute._limits(x) is None


@pytest.mark.parametrize(
    'axis',
    [
        'tensor_model',
        'pipeline_model',
        'data',
        'context',
        'expert_model',
        'expert_tensor',
        'expert_data',
    ],
)
def test_moe_replay_rejects_stale_or_missing_groups(monkeypatch, moe_replay, axis):
    x = _activation()
    name = f'{axis}_parallel_size'
    size = getattr(moe_replay, name)
    group = f'get_{axis}_parallel_group'
    effective = f'get_{axis}_parallel_world_size'
    with monkeypatch.context() as local:
        local.setattr(moe_replay, name, size * 2)
        assert recompute._limits(x) is None
    for bad in (None, False, 0, -1, float(size), size * 2):
        with monkeypatch.context() as local:
            local.setattr(recompute.mpu, effective, Mock(return_value=bad))
            assert recompute._limits(x) is None
    for bad in (None, object(), recompute.dist.ProcessGroup(0, size + 1)):
        with monkeypatch.context() as local:
            local.setattr(recompute.mpu, group, Mock(return_value=bad))
            assert recompute._limits(x) is None
    monkeypatch.setattr(recompute.mpu, group, Mock(side_effect=AssertionError('uninitialized')))
    assert recompute._limits(x) is None


def test_moe_replay_rejects_inconsistent_meshes(monkeypatch, moe_replay):
    x = _activation()
    for rank in (-1, 0, 4):
        with monkeypatch.context() as local:
            local.setattr(recompute.dist, 'get_rank', Mock(return_value=rank))
            assert recompute._limits(x) is None
    with monkeypatch.context() as local:
        local.setattr(recompute.dist, 'get_rank', Mock(side_effect=ValueError('stale group')))
        assert recompute._limits(x) is None
    for axis in ('virtual_pipeline_model', 'dualpipev_pipeline_model'):
        with monkeypatch.context() as local:
            local.setattr(recompute.mpu, f'get_{axis}_parallel_world_size', lambda: 2)
            assert recompute._limits(x) is None
    # CP cannot be folded into DP even if both factorizations match WORLD.
    _set_layout(monkeypatch, moe_replay, tp=4, pp=2, dp=4, cp=2, ep=16, etp=1, edp=2)
    assert recompute._limits(x) is None
    # Each size agrees with its own group, but ETP * EP * EDP * PP is wrong.
    _set_layout(monkeypatch, moe_replay, tp=4, pp=2, dp=8, ep=16, etp=2, edp=2)
    assert recompute._limits(x) is None
    moe_replay.world_size = 128
    monkeypatch.setattr(recompute.dist, 'get_world_size', lambda: 128)
    assert recompute._limits(x) is None


@pytest.mark.parametrize(
    'field,value',
    [
        ('num_experts', 127),
        ('num_experts', -16),
        ('num_experts', 0),
        ('num_experts', True),
        ('num_experts', '256'),
        ('num_experts', None),
        ('hidden_size', 2048),
        ('hidden_size', 3072.0),
        ('world_size', 32),
        ('virtual_pipeline_model_parallel_size', 2),
        ('dualpipev_pipeline_model_parallel_size', 2),
        ('use_dualpipev', True),
        ('sequence_parallel', False),
        ('experimental_attention_variant', None),
        ('experimental_attention_variant', 'dsa'),
        ('experimental_attention_variant', 'dsv4_hybrid'),
        ('bf16', False),
        ('params_dtype', torch.float32),
        ('fp16', True),
        ('fp8', 'hybrid'),
        ('fp4', True),
        ('attention_dropout', 0.1),
        ('hidden_dropout', 0.1),
        ('distribute_saved_activations', True),
        ('recompute_granularity', 'selective'),
        ('recompute_method', 'block'),
        ('recompute_num_layers', 2),
        ('recompute_num_layers', True),
        ('recompute_num_layers_per_stage_micro_batch', [[1, 2]]),
        ('recompute_method_per_stage_micro_batch', [[0, 1]]),
        ('recompute_granularity_per_stage_micro_batch', [[0, 1]]),
        ('seq_length', None),
        ('seq_length', 65536.0),
        ('seq_length', -1),
        ('seq_length', 3),
    ],
)
def test_moe_replay_rejects_other_recipes(monkeypatch, moe_replay, field, value):
    monkeypatch.setattr(moe_replay, field, value, raising=False)
    assert recompute._limits(_activation()) is None


def test_moe_replay_requires_initialized_world(monkeypatch, moe_replay):
    x = _activation()
    with monkeypatch.context() as uninitialized:
        uninitialized.setattr(recompute.dist, 'is_initialized', lambda: False)
        uninitialized.setattr(recompute.get_platform(), 'is_current_stream_capturing', pytest.fail)
        assert recompute._limits(x) is None
    for owner, name, value in [
        (recompute.dist, 'get_world_size', 32),
        (recompute.mpu, 'model_parallel_is_initialized', False),
        (recompute.get_platform(), 'is_current_stream_capturing', True),
        (recompute.get_platform(), 'platform_name', 'cuda'),
        (recompute.get_platform(), 'device_name', 'npu'),
    ]:
        with monkeypatch.context() as local:
            local.setattr(owner, name, Mock(return_value=value))
            assert recompute._limits(x) is None


@pytest.mark.parametrize('kind', ['fa', 'gdn'])
@pytest.mark.parametrize('mode', ['hit', 'miss', 'disabled'])
def test_moe_local_replay_rebuilds_backward(monkeypatch, cpu_checkpoint, moe_replay, kind, mode):
    """Only cache work inside an autograd Function, exactly as for the local inverse."""
    calls = []
    if mode == 'disabled':
        monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY', '0')
    if mode == 'miss':
        monkeypatch.setattr(recompute._activations, 'reserve', lambda size, limit: False)

    class Square(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            recording = recompute.active_replay()

            def compute():
                calls.append('compute')
                return x.square()

            return compute() if recording is None else recording.apply(kind, x.shape, compute)

        @staticmethod
        def backward(ctx, dy):
            (x,) = ctx.saved_tensors
            calls.append('backward')
            return 2 * x * dy

    x = torch.randn(4, 1, 3072, dtype=torch.bfloat16, requires_grad=True)
    y = recompute.checkpoint(Square.apply, False, x)
    y.sum().backward()
    assert torch.equal(y, x.square()) and torch.equal(x.grad, 2 * x)
    assert calls == ['compute'] * (1 if mode == 'hit' else 2) + ['backward']


def test_moe_checkpoint_requires_a_grad_input_not_necessarily_hidden(cpu_checkpoint, moe_replay):
    x = torch.ones_like(_activation())
    states = []

    def run(hidden, mask, context):
        states.append(recompute.active_replay())
        return hidden * context

    assert not recompute.checkpoint(run, False, x, None, x).requires_grad
    assert states == [None]
    context = torch.full_like(x, 2, requires_grad=True)
    y = recompute.checkpoint(run, False, x, None, context)
    y.sum().backward()
    assert len(states) == 3 and states[1] is states[2] and states[1].local_only
    assert torch.equal(context.grad, x)


@pytest.mark.parametrize(
    'reason', ['disabled', 'budget', 'sharded', 'no_grad', 'warmup', 'capture']
)
def test_moe_checkpoint_preserves_native_calls(monkeypatch, moe_replay, reason):
    from megatron.core.transformer import cuda_graphs

    if reason == 'disabled':
        monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY', '0')
    elif reason == 'budget':
        monkeypatch.setenv('MG_ASCEND_MOE_FA_REPLAY_MAX_MIB', '65536')
    elif reason == 'warmup':
        monkeypatch.setattr(cuda_graphs, 'is_graph_warmup', lambda: True)
    elif reason == 'capture':
        monkeypatch.setattr(cuda_graphs, 'is_graph_capturing', lambda: True)
    native = Mock()
    monkeypatch.setattr(recompute, '_native_checkpoint', native)
    monkeypatch.setattr(recompute, '_Recording', pytest.fail)
    args = (torch.sin, reason == 'sharded', _activation(), None)
    with torch.set_grad_enabled(reason != 'no_grad'):
        assert recompute.checkpoint(*args) is native.return_value
    native.assert_called_once_with(*args)


def test_moe_checkpoint_isolates_fc2_and_communication(monkeypatch, cpu_checkpoint, moe_replay):
    from transformer_engine.pytorch import distributed as td

    from megatron.plugin.Ascend.tensor_parallel import row_offload

    monkeypatch.setattr(recompute._rows, 'reserve', pytest.fail)
    monkeypatch.setattr(recompute._Recording, 'prefetch_rows', pytest.fail)
    monkeypatch.setattr(row_offload, 'offload', pytest.fail)
    for name in (
        'all_reduce',
        'reduce_scatter_tensor',
        'all_gather_into_tensor',
        'all_to_all_single',
    ):
        monkeypatch.setattr(recompute.dist, name, pytest.fail)
    module = SimpleNamespace(config=moe_replay, sequence_parallel=True)
    calls = []
    x = torch.ones_like(_activation(), requires_grad=True)
    weight = torch.nn.Parameter(torch.full_like(x, 3))
    before = {key: n for key, n in recompute._stats.items() if key.startswith('fc2')}

    def projection(self, hidden):
        assert not hasattr(self, 'pg_collection')
        calls.append('fc2')
        return hidden * weight, None

    def communicate(value):
        calls.append('all_to_all')
        return value + 1

    def run(hidden):
        state = recompute.active_replay()
        if state is None:  # Subsequent backward after the first queue has been consumed.
            return communicate(sequence_linear._forward(module, hidden, projection)[0])
        ctx, shared = td._checkpoint_context.get()
        assert shared is ctx.recompute_ctx is state and state.local_only
        assert ctx.tp_group is recompute.mpu.get_tensor_model_parallel_group()
        assert state.replaying is torch.is_grad_enabled()
        for name in ('apply', 'save_row', 'take_row', 'record_row_result'):
            assert callable(getattr(type(state), name))
        if not state.replaying:
            state.save_row(None, None)
            state.save_row('fc2', hidden)
        else:
            assert state.take_row('fc2') == (None, False)
            state.record_row_result(None)
        output, _ = state.apply(
            'fc2', 'row', lambda: sequence_linear._forward(module, hidden, projection)
        )
        result = state.apply('all_to_all', 'ep', lambda: communicate(output))
        assert not state.ops and not state.rows
        return result

    y = recompute.checkpoint(run, False, x)
    assert torch.equal(y, x * weight + 1)
    for retain in (True, False):
        x.grad = weight.grad = None
        y.sum().backward(retain_graph=retain)
        assert torch.equal(x.grad, weight) and torch.equal(weight.grad, x)
    assert calls == ['fc2', 'all_to_all'] * 3
    assert {key: n for key, n in recompute._stats.items() if key.startswith('fc2')} == before
