# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check packed replay agreement before the interleaved schedule posts P2P."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.pipeline_parallel import schedules
from megatron.plugin.Ascend import packed_shape_plan as plans


@pytest.fixture
def replay(monkeypatch):
    args = SimpleNamespace(
        global_batch_size=2,
        consumed_train_samples=2,
        rampup_batch_size=None,
        sft_online_packing=True,
        sft_pack_order_costs=(1, 2, 3),
        sft_packing_window_size=8,
        seed=123,
    )
    row = {
        "settings": dict(
            dp=1, count=2, capacity=8, alignment=2, costs=[1, 2, 3], window=8, seed=123
        ),
        "lengths": [4, 8],
        "balanced": [[1, 0]],
        "local": [[0, 1]],
    }
    cfg = SimpleNamespace(
        variable_seq_lengths=True,
        sequence_parallel=True,
        overlap_p2p_comm=True,
        pipeline_dtype=torch.bfloat16,
    )
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    platform = SimpleNamespace(
        platform_name=lambda: "npu",
        device_name=lambda: "cpu",
        is_available=lambda: True,
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setenv("PACK_DIR", "cache")
    monkeypatch.setenv("PACK_MODE", "all")
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(get_args=lambda: args))
    monkeypatch.setattr(parallel_state, "get_data_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parallel_state, "get_pipeline_model_parallel_group", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(plans, "get_platform", lambda: platform)
    monkeypatch.setattr(plans, "manifest", Mock(return_value=[row] * 3))
    monkeypatch.setattr(plans.dist, "is_initialized", lambda: True)
    table = schedules.get_schedule_table(2, 2, 2)

    def build(schedule=table, forward_only=False):
        return plans.begin(
            cfg, schedule, group.rank(), 2, 1, 2, [4, 1, 8], forward_only, pp_group=group
        )

    return SimpleNamespace(build=build, group=group, args=args, cfg=cfg, row=row, table=table)


@pytest.mark.parametrize(
    "case",
    [
        "absent",
        "base",
        "no_sp",
        "offline",
        "forward_only",
        "unreadable",
        "args",
        "boundary",
        "index",
        "duplicate",
        "audit",
        "step",
        "order",
        "length",
        "schedule",
        "sha",
        "dtype",
    ],
)
def test_dynamic_plan_one_stage_differs(replay, monkeypatch, case):
    """Collect both real proposals, then feed the identical vote back to both stages."""
    headers = []

    def collect(out, local, *, group):
        assert group is replay.group
        headers.append(local)
        out.copy_(local.repeat(2))

    def agree(out, local, *, group):
        assert group is replay.group
        assert torch.equal(local, headers[group.rank()])
        out.copy_(torch.cat(headers))

    def stage(rank, gather):
        with monkeypatch.context() as patch:
            patch.setattr(replay.group, "rank", lambda: rank)
            patch.setattr(plans.dist, "all_gather_into_tensor", gather)
            if rank:
                if case == "absent":
                    patch.delenv("PACK_DIR")
                elif case == "base":
                    patch.setenv("PACK_MODE", "base")
                elif case == "forward_only":
                    return replay.build(forward_only=True)
                elif case == "no_sp":
                    patch.setattr(replay.cfg, "sequence_parallel", False)
                elif case == "offline":
                    patch.setattr(replay.args, "sft_online_packing", False)
                elif case == "unreadable":
                    patch.setattr(plans, "manifest", Mock(side_effect=FileNotFoundError))
                elif case == "args":
                    patch.setattr(
                        sys.modules["megatron.training"], "get_args", Mock(side_effect=RuntimeError)
                    )
                elif case == "index":
                    patch.setitem(replay.row, "balanced", [[0, -1]])
                elif case == "duplicate":
                    patch.setitem(replay.row, "balanced", [[0, 0]])
                elif case in ("boundary", "audit", "step"):
                    samples = {"boundary": 1, "audit": 0, "step": 4}[case]
                    patch.setattr(replay.args, "consumed_train_samples", samples)
                elif case == "length":
                    patch.setitem(replay.row, "lengths", [4, 6])
                elif case == "order":
                    patch.setenv("PACK_MODE", "shape")
                elif case == "schedule":
                    return replay.build(replay.table[::-1])
                elif case == "sha":
                    patch.setitem(replay.row, "sha", "different")
                elif case == "dtype":
                    patch.setattr(replay.cfg, "pipeline_dtype", torch.float16)
            return replay.build()

    invalid = case in ("unreadable", "args", "boundary", "index", "duplicate")
    stage(0, collect)
    if invalid:
        with pytest.raises(ValueError, match="Invalid packed PP plan"):
            stage(1, collect)
    else:
        stage(1, collect)
    assert len(headers) == 2
    for rank in range(2):
        if case in ("absent", "base", "no_sp", "offline"):
            assert stage(rank, agree) is None
        else:
            with pytest.raises(
                ValueError, match="Invalid packed PP plan" if invalid else "disagree"
            ):
                stage(rank, agree)


@pytest.mark.parametrize("mode", [None, "cache", "shape", "dp", "check", "all"])
def test_dynamic_agreement_keeps_replay_order_and_audit(replay, monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv("PACK_MODE")
    else:
        monkeypatch.setenv("PACK_MODE", mode)
    gather = Mock(side_effect=lambda out, local, group: out.copy_(local.repeat(group.size())))
    monkeypatch.setattr(plans.dist, "all_gather_into_tensor", gather)
    lengths = [2, 4] if mode in ("cache", "shape") else [4, 2]
    for step in (0, 1):
        replay.args.consumed_train_samples = step * 2
        plan = replay.build()
        assert plan.audit == (step == 0)
        assert plan.pp_group is replay.group
        assert [shape[0] for shape in plan.send_f] == lengths * 2
        assert [shape[0] for shape in plan.recv_f] == lengths
    assert gather.call_count == 2
    gather.side_effect = RuntimeError("transport failed")
    with pytest.raises(RuntimeError, match="transport failed"):
        replay.build()
    assert gather.call_count == 3


@pytest.mark.parametrize("backend,mode", [("megatron", None), ("swift", "all")])
def test_dynamic_non_replay_joins_vote_without_reading_manifest(replay, monkeypatch, backend, mode):
    monkeypatch.setattr(replay.args, "sft_data_backend", backend, raising=False)
    if mode is None:
        monkeypatch.delenv("PACK_MODE")
    gather = Mock(side_effect=lambda out, local, group: out.copy_(local.repeat(group.size())))
    monkeypatch.setattr(plans.dist, "all_gather_into_tensor", gather)
    assert replay.build() is None
    assert replay.build(forward_only=True) is None
    assert gather.call_count == 2
    plans.manifest.assert_not_called()


def test_fixed_mhc_binds_actual_group_without_agreement(replay, monkeypatch):
    cfg = replay.cfg
    cfg.variable_seq_lengths = cfg.sequence_parallel = False
    cfg.enable_hyper_connections = True
    monkeypatch.setattr(plans, "_uses_flagcx", lambda group: True)
    monkeypatch.setattr(plans.dist, "all_gather_into_tensor", Mock(side_effect=AssertionError))
    monkeypatch.setattr(plans.dist, "all_reduce", Mock(side_effect=AssertionError))
    table = schedules.get_schedule_table(128, 2, 4)
    for rank in range(4):
        group = SimpleNamespace(size=lambda: 4, rank=lambda rank=rank: rank)
        args = cfg, table, rank, 4, 8, 1, [4096, 1, 16384]
        assert schedules.build_pipeline_shape_plan.__wrapped__(*args, False, pp_group=group) is None
        assert plans.begin(*args, True, pp_group=group) is None
        plan = plans.begin(*args, False, pp_group=group)
        assert plan.overlap and plan.fixed_mhc and plan.pp_group is group
        assert plan.max_shape == (4096, 1, 16384)
        count = 384 if rank in (0, 3) else 512
        assert len(plan.send_f) + len(plan.send_b) == count
        assert len(plan.recv_f) + len(plan.recv_b) == count
    plans.manifest.assert_not_called()
