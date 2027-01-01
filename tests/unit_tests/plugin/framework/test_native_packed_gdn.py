"""Packed GDN with the MG forward and optional AscendC gradients."""

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.plugin.Ascend.ssm import chunk_gated_delta_rule as gdn
from megatron.plugin.Ascend.ssm import native_packed_gdn as native

# Synthetic manifests should describe the installed ABI independently of the guard.
_OPS = {
    "chunk_bwd_dv_local": ("q k d_o g A", "d_v"),
    "chunk_gated_delta_rule_bwd_dhu": ("q k w d_o dv g h0 dht", "dh dh0 dv2"),
    "chunk_bwd_dqkwg": ("q k v g h dox dh dv", "dq dk dw dg"),
    "prepare_wy_repr_bwd_da": ("k v beta A dw du g", "dA"),
    "prepare_wy_repr_bwd_full": ("k v beta A dA dw du g", "dk dv dbeta dg"),
}


def _layer(tp=4, keys=16, values=64):
    config = SimpleNamespace(
        deterministic_mode=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=tp,
        context_parallel_size=1,
        linear_num_key_heads=keys,
        linear_num_value_heads=values,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    return SimpleNamespace(
        config=config,
        training=True,
        use_qk_l2norm=True,
        tp_size=tp,
        cp_size=1,
        gated_delta_rule=Mock(),
    )


@pytest.mark.parametrize("flag", [None, "0", "true", "1"])
def test_dispatch_preserves_original_call(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("MG_ASCEND_GDN_NATIVE", raising=False)
    else:
        monkeypatch.setenv("MG_ASCEND_GDN_NATIVE", flag)
    layer = _layer()
    fallback = Mock()
    prepare = Mock(return_value=None)
    monkeypatch.setattr(gdn, "chunk_gated_delta_rule", fallback)
    monkeypatch.setattr(native, "prepare_native", prepare)
    args = (object(), object(), object())
    kw = dict(g=object(), beta=object(), cu_seqlens=object(), scale=0.125)
    assert gdn.gated_delta_rule(layer, *args, **kw) is fallback.return_value
    fallback.assert_called_once_with(*args, **kw)
    if flag == "1":
        prepare.assert_called_once_with(layer, *args, kw)
    else:
        prepare.assert_not_called()
    layer.config.deterministic_mode = True
    prepare.reset_mock()
    assert gdn.gated_delta_rule(layer, *args, **kw) is layer.gated_delta_rule.return_value
    layer.gated_delta_rule.assert_called_once_with(*args, **kw)
    prepare.assert_not_called()
    fallback.assert_called_once()


@pytest.mark.parametrize("flag", [None, "auto", "0", "invalid"])
def test_automatic_native_gdn_checks_moe_and_packed_input(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("MG_ASCEND_GDN_NATIVE", raising=False)
    else:
        monkeypatch.setenv("MG_ASCEND_GDN_NATIVE", flag)
    layer = _layer()
    layer.config.experimental_attention_variant = "gated_delta_net"
    layer.config.num_moe_experts = 12
    fallback, plan = Mock(), Mock()
    prepare = Mock(return_value=plan)
    monkeypatch.setattr(gdn, "chunk_gated_delta_rule", fallback)
    monkeypatch.setattr(native, "prepare_native", prepare)
    q, k, v, kw = _batch()
    unpacked = dict(kw, cu_seqlens=None)
    assert gdn.gated_delta_rule(layer, q, k, v, **unpacked) is fallback.return_value
    prepare.assert_not_called()
    result = gdn.gated_delta_rule(layer, q, k, v, **kw)
    if flag in (None, "auto"):
        prepare.assert_called_once_with(layer, q, k, v, kw)
        assert result == (plan.run.return_value, None)
    else:
        prepare.assert_not_called()
        assert result is fallback.return_value
    prepare.reset_mock()
    layer.config.num_moe_experts = None
    assert gdn.gated_delta_rule(layer, q, k, v, **kw) is fallback.return_value
    prepare.assert_not_called()


def _batch(heads=16, dtype=torch.int32):
    q = torch.zeros((1, 132, heads, 128), dtype=torch.bfloat16, device="cpu")
    g = q.new_full(q.shape[:-1], -0.125, dtype=torch.float32)
    cu = q.new_tensor([0, 64, 132], dtype=dtype)
    return q, q + 1, q + 2, dict(g=g, beta=g.sigmoid().bfloat16(), cu_seqlens=cu)


@pytest.fixture
def backend(monkeypatch):
    """Allow CPU tensors past the device check. Exercise the real prepare_native."""
    monkeypatch.setenv("MG_ASCEND_GDN_NATIVE", "1")
    monkeypatch.delenv("FLA_DISABLE_BACKEND_DISPATCH", raising=False)
    monkeypatch.setattr(native, "_native_stream", Mock(return_value=object()))
    ac = Mock(spec=["npu_" + op for op in _OPS])
    monkeypatch.setattr(native, "_kernels", Mock(return_value=ac))
    monkeypatch.setattr(native, "_local", SimpleNamespace())
    return ac


def test_cpu_declines_before_vendor_import(monkeypatch):
    monkeypatch.setattr(native, "_kernels", Mock(side_effect=AssertionError))
    assert native.prepare_native(_layer(), *_batch()) is None


@pytest.mark.parametrize(
    "tp,keys,values",
    [(1, 8, 8), (2, 16, 32), (4, 16, 48), (4, 16, 64), (8, 16, 64), (2, 8, 48), (2, 16, 64)],
)
def test_match_expanded_local_heads(backend, tp, keys, values):
    layer = _layer(tp, keys, values)
    assert native.prepare_native(layer, *_batch(values // tp)) is not None
    assert native.prepare_native(layer, *_batch(values // tp + 1)) is None


@pytest.mark.parametrize(
    "tp,keys,values", [(0, 16, 64), (4, 2, 64), (4, 12, 64), (4, 0, 64), (4, None, 64), (4, 16, 63)]
)
def test_invalid_head_groups(backend, tp, keys, values):
    assert native.prepare_native(_layer(tp, keys, values), *_batch()) is None
    native._kernels.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("training", False),
        ("use_qk_l2norm", False),
        ("cp_size", 2),
        ("tensor_model_parallel_size", 8),
        ("linear_num_value_heads", 32),
        ("linear_key_head_dim", 64),
        ("linear_value_head_dim", 64),
        ("bf16", False),
        ("fp8", "e4m3"),
        ("params_dtype", torch.float16),
        ("deterministic_mode", True),
    ],
)
def test_training_contract(backend, field, value):
    layer = _layer()
    setattr(layer if hasattr(layer, field) else layer.config, field, value)
    assert native.prepare_native(layer, *_batch()) is None
    native._kernels.assert_not_called()


@pytest.mark.parametrize(
    "extra",
    [
        dict(initial_state=object()),
        dict(output_final_state=True),
        dict(head_first=True),
        dict(use_qk_l2norm_in_kernel=True),
        dict(scale=0.5),
        dict(unknown=True),
        dict(cu_seqlens=None),
        dict(beta=None),
    ],
)
def test_unsupported_call(backend, extra):
    q, k, v, kw = _batch()
    assert native.prepare_native(_layer(), q, k, v, kw | extra) is None
    native._kernels.assert_not_called()


def test_layout_and_mode_guards(monkeypatch, backend):
    q, k, v, kw = _batch()
    layer = _layer()
    assert native.prepare_native(layer, q.float(), k, v, kw) is None
    assert native.prepare_native(layer, q, k, v.transpose(1, 2), kw) is None
    for key, value in (("beta", kw["beta"].float()), ("g", kw["g"].half()), ("cu_seqlens", q)):
        assert native.prepare_native(layer, q, k, v, kw | {key: value}) is None
    with torch.inference_mode():
        assert native.prepare_native(layer, q, k, v, kw) is None
    monkeypatch.setenv("FLA_DISABLE_BACKEND_DISPATCH", "1")
    assert native.prepare_native(layer, q, k, v, kw) is None
    native._kernels.assert_not_called()


@pytest.mark.parametrize(
    "device_name,heads,expected",
    [
        ("Ascend910_9382", 13, True),
        ("Ascend910C", 13, True),
        ("Ascend910B", 13, False),
        (None, 13, False),
        ("Ascend910_9382", 14, False),
    ],
)
def test_device_and_grid_compatibility(monkeypatch, device_name, heads, expected):
    platform = Mock()
    platform.platform_name.return_value = "npu"
    platform.current_device.return_value = 0
    platform.is_current_stream_capturing.return_value = False
    platform.get_device_properties.return_value.name = device_name
    platform.has_plain_storage.return_value = True
    monkeypatch.setitem(
        sys.modules, "megatron.plugin.platform", SimpleNamespace(get_platform=lambda: platform)
    )
    monkeypatch.setattr(native, "torch", SimpleNamespace(is_autocast_enabled=lambda _: False))
    monkeypatch.setattr(native, "_fla_grid_limit", lambda: 52)
    tensor = SimpleNamespace(shape=(1, 128, heads, 128))
    stream = native._native_stream(SimpleNamespace(type="npu", index=0), (tensor,))
    assert stream is (platform.current_stream.return_value if expected else None)


def test_fla_preflight_needs_real_launch_helpers(monkeypatch):
    monkeypatch.setattr(native, "supports_fla", lambda: True)
    helpers = SimpleNamespace(_launch_fwd_h_kernel=Mock(), chunk_gated_delta_rule_fwd_h_npu=Mock())
    abi = {
        "fla.ops.common.backends.triton_ascend.chunk_delta_h": helpers,
        "fla.ops.common.chunk_delta_h": SimpleNamespace(chunk_gated_delta_rule_bwd_dhu=Mock()),
        "fla.ops.common.chunk_o": SimpleNamespace(chunk_fwd_o=Mock()),
        "fla.ops.gated_delta_rule.wy_fast": SimpleNamespace(recompute_w_u_fwd=Mock()),
        "fla.ops.utils": SimpleNamespace(prepare_chunk_offsets=Mock()),
        "fla.ops.utils.constant": SimpleNamespace(RCP_LN2=1.4426950216),
        "fla.ops.utils.op": SimpleNamespace(exp2=Mock()),
        "fla.utils.ascend_ub_manager": SimpleNamespace(ASCEND_MAX_GRID_DIM=127),
    }
    for name, module in abi.items():
        monkeypatch.setitem(sys.modules, name, module)
    probe = native._fla_grid_limit.__wrapped__
    assert probe() == 127
    for module in abi.values():
        for name in vars(module):
            with monkeypatch.context() as patch:
                patch.setattr(module, name, None)
                assert probe() == 0
    helpers._launch_fwd_h_kernel.assert_not_called()
    del helpers._launch_fwd_h_kernel
    assert probe() == 0


@pytest.mark.parametrize("reason", ["model", "device", "capture", "storage", "autocast"])
def test_device_guard(monkeypatch, reason):
    platform = Mock()
    platform.platform_name.return_value = "npu"
    platform.current_device.return_value = int(reason == "device")
    platform.is_current_stream_capturing.return_value = reason == "capture"
    platform.get_device_properties.return_value.name = (
        "Ascend910B" if reason == "model" else "Ascend910_93"
    )
    platform.has_plain_storage.return_value = reason != "storage"
    monkeypatch.setitem(
        sys.modules, "megatron.plugin.platform", SimpleNamespace(get_platform=lambda: platform)
    )
    runtime = Mock(bfloat16=torch.bfloat16)
    runtime.is_autocast_enabled.return_value = reason == "autocast"
    runtime.get_autocast_dtype.return_value = torch.float16
    monkeypatch.setattr(native, "torch", runtime)
    assert native._native_stream(SimpleNamespace(type="npu", index=0), (object(),)) is None
    platform.current_stream.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_plan_follows_document_boundaries_and_stream(backend, dtype):
    layer = _layer()
    q, k, v, kw = _batch(dtype=dtype)
    cu = kw["cu_seqlens"]
    with torch.no_grad():
        plan = native.prepare_native(layer, q, k, v, kw | {"scale": 128**-0.5})
    assert plan.ac is backend and plan.bounds == (0, 64, 132)
    assert plan.flat == (0, 0, 1, 0, 1, 1) and plan.indices.dtype == dtype
    assert native.prepare_native(layer, q, k, v, kw) is plan
    cu[1] = 65
    changed = native.prepare_native(layer, q, k, v, kw)
    assert changed.indices.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert changed.flat == tuple(changed.indices.flatten().tolist())
    native._native_stream.return_value = object()
    other = native.prepare_native(layer, q, k, v, kw)
    assert other is not changed
    kw["cu_seqlens"] = cu.clone()
    assert native.prepare_native(layer, q, k, v, kw) is not other


@pytest.mark.parametrize(
    "bounds", [[0], [1, 132], [0, 131], [0, 0, 132], [0, 68, 67, 132], list(range(134))]
)
def test_malformed_pack(backend, bounds):
    q, k, v, kw = _batch()
    kw["cu_seqlens"] = kw["cu_seqlens"].new_tensor(bounds)
    assert native.prepare_native(_layer(), q, k, v, kw) is None


def test_pack_limits_depend_on_state_and_input_offsets(monkeypatch, backend):
    q, k, v, kw = _batch()
    kw["cu_seqlens"] = torch.tensor([*range(66), 132], dtype=torch.int32)
    plan = native.prepare_native(_layer(), q, k, v, kw)
    assert len(plan.bounds) == 67 and len(plan.indices) == 67
    # Shrink the signed offset range to cover the real boundary without a huge tensor.
    state_elements = q.shape[2] * q.shape[-1] ** 2
    monkeypatch.setattr(native, "_INDEX_MAX", 66 * state_elements)
    kw["cu_seqlens"] = kw["cu_seqlens"].clone()
    assert native.prepare_native(_layer(), q, k, v, kw) is None
    monkeypatch.setattr(native, "_INDEX_MAX", q.numel())
    assert native.prepare_native(_layer(), q, k, v, kw) is None


def test_missing_backend_preserves_dispatch(monkeypatch, backend):
    native._kernels.return_value = None
    fallback = Mock()
    monkeypatch.setattr(gdn, "chunk_gated_delta_rule", fallback)
    q, k, v, kw = _batch()
    assert gdn.gated_delta_rule(_layer(), q, k, v, **kw) is fallback.return_value
    fallback.assert_called_once_with(q, k, v, **kw)
    native._kernels.assert_called_once()


@pytest.fixture
def wheel(monkeypatch, tmp_path):
    package = tmp_path / "fla_npu"
    opp = package / "opp"
    vendor = opp / "vendors/fla_npu_transformer"
    lib = vendor / "op_api/lib/libcust_opapi.so"
    lib.parent.mkdir(parents=True)
    lib.touch()
    kernel = vendor / "op_impl/ai_core/tbe/kernel"
    config = kernel / "config/ascend910_93"
    config.mkdir(parents=True)

    def fields(names):
        fp32 = ("g", "beta", "dg", "dbeta")
        return [dict(name=x, dtype="float32" if x in fp32 else "bfloat16") for x in names.split()]

    for op, (inputs, outputs) in _OPS.items():
        binary = kernel / "ascend910_93" / op / "kernel.o"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"op")
        info = binary.with_suffix(".json")
        info.touch()
        entry = dict(
            inputs=fields(inputs)
            + [dict(name=x, dtype="int64") for x in ("cu_seqlens", "chunk_indices")],
            outputs=fields(outputs),
            binInfo=dict(jsonFilePath=str(info.relative_to(kernel))),
        )
        manifest = config / f"{op}.json"
        manifest.write_text(json.dumps({"binList": [entry]}))

    spec = SimpleNamespace(origin=str(package / "__init__.py"))
    monkeypatch.setattr(native, "util", SimpleNamespace(find_spec=Mock(return_value=spec)))
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", os.pathsep.join(map(str, (opp, vendor))))
    monkeypatch.setenv("FLA_NPU_OP_API_LIB", str(lib))
    monkeypatch.setattr(native, "supports_fla", lambda: True)
    # Never import an actual optional runtime. Observe the import even if an exception is caught.
    get_ops = Mock(return_value=Mock(spec=["npu_" + op for op in _OPS]))
    module = type("Ops", (), {"ascendc": property(lambda self: get_ops())})()
    bindings = (
        "aclnnChunkBwdDvLocal",
        "aclnnChunkGatedDeltaRuleBwdDhu",
        "aclnnChunkBwdDqkwg",
        "aclnnPrepareWyReprBwdDa",
        "aclnnPrepareWyReprBwdFull",
    )
    api = Mock(spec=[k + suffix for k in bindings for suffix in ("", "GetWorkspaceSize")])
    wheel = SimpleNamespace(load_ascendc_opapi_libraries=lambda: [api])
    monkeypatch.setitem(sys.modules, "fla_npu", wheel)
    monkeypatch.setitem(sys.modules, "fla_npu.ops", module)
    assert native._ready(package)
    return SimpleNamespace(
        opp=opp, vendor=vendor, lib=lib, binary=binary, manifest=manifest, get_ops=get_ops, api=api
    )


@pytest.mark.parametrize(
    "missing",
    ["vendor", "opp", "lib", "conflict", "alias", "binary", "dtype", "config", "version", "cann"],
)
def test_reject_before_vendor_import(monkeypatch, wheel, missing):
    if missing in ("vendor", "opp"):
        other = wheel.opp if missing == "vendor" else wheel.vendor
        monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", f"{other}{os.pathsep}{wheel.lib.parent}")
    elif missing == "lib":
        monkeypatch.delenv("FLA_NPU_OP_API_LIB")
    elif missing == "conflict":
        monkeypatch.setenv("FLA_NPU_OP_API_LIB", str(wheel.opp / wheel.lib.name))
    elif missing == "alias":
        wheel.lib.with_name("libopapi.so").symlink_to("missing.so")
    elif missing == "binary":
        wheel.binary.unlink()
    elif missing == "dtype":
        content = wheel.manifest.read_text().replace("float32", "bfloat16")
        wheel.manifest.write_text(content)
    elif missing == "config":
        wheel.manifest.write_text("bad json")
    elif missing == "version":
        monkeypatch.setattr(native, "supports_fla", lambda: False)
    else:
        monkeypatch.delenv("ASCEND_HOME_PATH")
        monkeypatch.delenv("ASCEND_OPP_PATH", raising=False)
    before = dict(os.environ)
    assert native._kernels.__wrapped__() is None
    wheel.get_ops.assert_not_called()
    assert dict(os.environ) == before


@pytest.mark.parametrize("field", ["cu_seqlens", "chunk_indices", "g", "dg", "dk", "dbeta"])
def test_missing_packed_kernel_variant(wheel, field):
    data = json.loads(wheel.manifest.read_text())
    (entry,) = data["binList"]
    tensors = entry["inputs"] + entry["outputs"]
    (parameter,) = [x for x in tensors if x["name"] == field]
    parameter["dtype"] = "float16" if field not in ("cu_seqlens", "chunk_indices") else "int32"
    wheel.manifest.write_text(json.dumps(data))
    assert native._kernels.__wrapped__() is None
    wheel.get_ops.assert_not_called()


def test_packed_kernel_needs_real_output(wheel):
    data = json.loads(wheel.manifest.read_text())
    (entry,) = data["binList"]
    entry["inputs"].extend(entry.pop("outputs"))
    entry["outputs"] = []
    wheel.manifest.write_text(json.dumps(data))
    assert native._kernels.__wrapped__() is None
    wheel.get_ops.assert_not_called()


def test_complete_variant_after_incompatible_variant(wheel):
    data = json.loads(wheel.manifest.read_text())
    (entry,) = data["binList"]
    data["binList"].insert(0, dict(entry, outputs=[]))
    wheel.manifest.write_text(json.dumps(data))
    assert native._kernels.__wrapped__() is wheel.get_ops.return_value


@pytest.mark.parametrize("op", _OPS)
def test_bind_only_complete_api(wheel, op):
    before = dict(os.environ)
    assert native._kernels.__wrapped__() is wheel.get_ops.return_value
    setattr(wheel.get_ops.return_value, "npu_" + op, None)
    assert native._kernels.__wrapped__() is None
    assert dict(os.environ) == before


@pytest.mark.parametrize("suffix", ["", "GetWorkspaceSize"])
def test_missing_aclnn_symbol_declines_before_forward(wheel, suffix):
    setattr(wheel.api, "aclnnChunkBwdDqkwg" + suffix, None)
    assert native._kernels.__wrapped__() is None
    assert not wheel.api.mock_calls
    assert not wheel.get_ops.return_value.mock_calls


def test_only_optional_loader_errors_may_decline(wheel):
    error = RuntimeError("Unable to load the CANN op_api library libopapi.so")
    error.__cause__ = OSError("dlopen failed")
    wheel.get_ops.side_effect = error
    assert native._kernels.__wrapped__() is None
    wheel.get_ops.side_effect = RuntimeError("unexpected initialization error")
    wheel.get_ops.side_effect.__cause__ = OSError("unrelated failure")
    with pytest.raises(RuntimeError, match="unexpected initialization"):
        native._kernels.__wrapped__()


@pytest.fixture
def execution(monkeypatch, backend):
    """Stub tensor producers only. Run the override, plan and autograd function unchanged."""
    q, k, v, kw = _batch()
    inputs = tuple(t.requires_grad_() for t in (q, k, v, kw["g"], kw["beta"]))
    scan = Mock(side_effect=lambda g, cu, pairs, *, scale=1.0, reverse=False: g * scale)
    inverse = Mock(return_value=q.new_zeros((1, 132, 16, 64)))
    h = q.new_zeros((1, 3, 16, 128, 128))
    wy = Mock(return_value=(k, v))
    replay = Mock(return_value=None)
    output = Mock(side_effect=lambda **kwargs: kwargs["v"].clone())
    modules = {
        "fla.ops.utils.constant": dict(RCP_LN2=1.4426950216),
        "fla.ops.gated_delta_rule.wy_fast": dict(recompute_w_u_fwd=wy),
        "fla.ops.common.chunk_o": dict(chunk_fwd_o=output),
        "megatron.plugin.Ascend.tensor_parallel.recompute": dict(active_replay=replay),
        f"{native.__package__}.packed_intra": dict(packed_inverse=inverse, packed_gate_scan=scan),
        f"{native.__package__}.packed_h": dict(packed_state_forward=lambda **kw: (h, v + 1, None)),
    }
    for name, functions in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**functions))
    x = q.detach().transpose(1, 2).contiguous()
    gate = torch.zeros_like(kw["g"].transpose(1, 2).contiguous())
    backend.npu_chunk_bwd_dv_local.return_value = x + 1
    backend.npu_chunk_gated_delta_rule_bwd_dhu.return_value = (h.transpose(1, 2), None, x + 2)
    backend.npu_chunk_bwd_dqkwg.side_effect = lambda *a, **kw: (x + 3, x + 4, x + 5, gate + 6)
    backend.npu_prepare_wy_repr_bwd_da.return_value = inverse.return_value.transpose(1, 2)
    backend.npu_prepare_wy_repr_bwd_full.return_value = (x + 7, x + 8, gate + 9, gate + 10)
    monkeypatch.setattr(gdn, "chunk_gated_delta_rule", Mock(side_effect=AssertionError))

    def run():
        out, final = gdn.gated_delta_rule(_layer(), q, k, v, **kw)
        assert final is None
        return out

    return SimpleNamespace(
        run=run, kw=kw, inputs=inputs, do=(x + 1).transpose(1, 2), scan=scan,
        inverse=inverse, wy=wy, output=output, replay=replay,
    )


def test_checkpoint_replays_only_inverse_and_keeps_gradient_order(execution, backend):
    e = execution
    recording = Mock()
    recording.apply.side_effect = lambda kind, key, compute: compute()
    e.replay.return_value = recording
    with torch.no_grad():
        first = e.run()
    recording.apply.side_effect = None
    recording.apply.return_value = e.inverse.return_value
    out = e.run()
    assert not first.requires_grad and type(out.grad_fn).__name__ == "_NativePackedGDNBackward"
    assert recording.apply.call_args_list[0].args[:2] == recording.apply.call_args_list[1].args[:2]
    assert recording.apply.call_args.args[0] == "gdn"
    e.inverse.assert_called_once()
    assert e.inverse.call_args.kwargs == {"split_diagonal": True}
    assert e.wy.call_count == e.output.call_count == 2
    torch.testing.assert_close(out, e.inputs[2] + 1, atol=0, rtol=0)
    for retain in (True, False):
        grads = torch.autograd.grad(out, e.inputs, e.do, retain_graph=retain)
        for x, grad, value in zip(e.inputs, grads, (3, 11, 8, 16, 9), strict=True):
            torch.testing.assert_close(grad, torch.full_like(x, value), atol=0, rtol=0)
    assert [c[0] for c in backend.mock_calls] == ["npu_" + op for op in _OPS] * 2
    assert [c.kwargs for c in e.scan.call_args_list] == [
        {"scale": 1.4426950216}, {"scale": 1.4426950216}, {"reverse": True}, {"reverse": True}
    ]
    for call in e.scan.call_args_list:
        assert call.args[1] is e.kw["cu_seqlens"]
        assert call.args[2].tolist() == [[0, 0], [1, 0], [1, 1]]
    gdn.chunk_gated_delta_rule.assert_not_called()


@pytest.mark.parametrize("stage", ["scan", "inverse", "wy", "output", *_OPS, "reverse"])
def test_execution_failure_is_never_retried(execution, backend, stage):
    error = RuntimeError("injected execution failure")
    e = execution
    if stage == "reverse":
        op = e.scan
        op.side_effect = [e.kw["g"], error]
    else:
        op = getattr(backend, "npu_" + stage) if stage in _OPS else getattr(e, stage)
        op.side_effect = error
    with pytest.raises(RuntimeError) as exc:
        torch.autograd.grad(e.run(), e.inputs, e.do)
    assert exc.value is error and op.call_count == (2 if stage == "reverse" else 1)
    native._kernels.assert_called_once()
    gdn.chunk_gated_delta_rule.assert_not_called()


def test_new_offsets_keep_version_check(execution):
    e = execution
    cu = e.kw["cu_seqlens"]
    with torch.no_grad():
        e.run()
    cu[1] = 65
    out = e.run()
    _, current, indices = e.scan.call_args.args
    assert current is not cu and current.tolist() == [0, 65, 132]
    assert indices.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    cu[1] = 64
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(out, e.inputs, e.do)


@pytest.fixture
def npu(monkeypatch):
    if not hasattr(torch, "npu") or not os.getenv("FLA_NPU_OP_API_LIB"):
        pytest.skip("requires an Ascend runtime and a prebound FLA-NPU wheel")
    from megatron.plugin.platform import get_platform

    platform = get_platform()
    if platform.platform_name() != "npu" or not platform.is_available():
        pytest.skip("requires an available Ascend NPU")
    index = platform.current_device()
    if not platform.get_device_properties(index).name.startswith(("Ascend910_93", "Ascend910C")):
        pytest.skip("requires 910C")
    if not native._fla_grid_limit() or native._kernels() is None:
        if os.getenv("MG_ASCEND_GDN_NATIVE") == "1":
            pytest.fail("explicitly requested 910C GDN failed preflight")
        pytest.skip("requires matching Triton and AscendC kernels")
    monkeypatch.setenv("MG_ASCEND_GDN_NATIVE", "1")
    return platform.device(index)


def _inputs(device, heads=16, group_size=4, tokens=320):
    rng = torch.Generator(device="cpu").manual_seed(179)

    def randn(*shape):
        return torch.randn(*shape, dtype=torch.float32, device="cpu", generator=rng)

    def grouped():
        x = torch.nn.functional.normalize(randn(1, tokens, heads // group_size, 128), dim=-1)
        return x.bfloat16().repeat_interleave(group_size, dim=2)

    q, k = grouped(), grouped()
    v = (randn(1, tokens, heads, 128) * 0.08).bfloat16()
    g = -0.1 * randn(1, tokens, heads).abs()
    beta = randn(1, tokens, heads).sigmoid().bfloat16()
    # Normalized repeated keys and weak decay stress the 16-row triangular inverse.
    k[:, 128:193, :4] = 0
    k[:, 128:193, :4, 0] = 1
    g[:, 128:193, :4] = -0.005
    beta[:, 128:193, :4] = 0.75
    inputs = tuple(x.to(device).requires_grad_() for x in (q, k, v, g, beta))
    do = (randn(1, heads, tokens, 128) / 64).bfloat16().to(device).transpose(1, 2)
    assert not do.is_contiguous()
    return inputs, do


def _compare_gradient(name, actual, expected, bounds):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.device == expected.device
    x, y = (t.detach().cpu().float() for t in (actual, expected))
    assert torch.isfinite(x).all() and torch.isfinite(y).all(), name
    for start, end in zip(bounds, bounds[1:]):
        ref = y[:, start:end]
        diff = (x[:, start:end] - ref).norm()
        assert diff <= 0.03 * ref.norm() + 1e-7, (name, start, end, diff, ref.norm())


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "tp,keys,values",
    [(4, 16, 64), (8, 16, 64), (2, 16, 32), (4, 16, 48), (2, 16, 48), (2, 16, 64), (1, 3, 21)],
)
def test_mg_forward_vendor_gradients_and_document_isolation(npu, dtype, tp, keys, values):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as reference

    layer = _layer(tp, keys, values)
    bounds = (0, 1, 64, 128, 193, 320)  # 1, 63, 64, 65, 127 tokens.
    if tp == 1:
        # Tail heads, an unaligned token count and more than 64 documents in one launch.
        bounds += tuple(range(321, 384))
    inputs, do = _inputs(npu, values // tp, values // keys, bounds[-1])
    q, k, v, g, beta = inputs
    cu = torch.tensor(bounds, dtype=dtype, device=npu)
    kwargs = dict(g=g, beta=beta, cu_seqlens=cu, output_final_state=False)
    before = [t.detach().clone() for t in (*inputs, do, cu)]
    with torch.no_grad():
        first, state = gdn.gated_delta_rule(layer, q, k, v, **kwargs)
        assert state is None and not first.requires_grad
    out, state = gdn.gated_delta_rule(layer, q, k, v, **kwargs)
    assert state is None and type(out.grad_fn).__name__ == "_NativePackedGDNBackward"
    expected, _ = reference(q, k, v, **kwargs)
    for result in (first, out):
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
    grads = torch.autograd.grad(out, inputs, do, retain_graph=True)
    refs = torch.autograd.grad(expected, inputs, do)
    repeat = torch.autograd.grad(out, inputs, do, retain_graph=True)
    names = ("dq", "dk", "dv", "dg", "dbeta")
    for name, actual, ref, again in zip(names, grads, refs, repeat, strict=True):
        _compare_gradient(name, actual, ref, bounds)
        torch.testing.assert_close(again, actual, atol=0, rtol=0)

    # Only the fourth document contributes. It spans two chunks.
    masked = torch.zeros_like(do)
    masked[:, 128:193] = do[:, 128:193]
    isolated = torch.autograd.grad(out, inputs, masked)
    for grad, full in zip(isolated, grads, strict=True):
        torch.testing.assert_close(grad[:, 128:193], full[:, 128:193], atol=0, rtol=0)
        assert torch.count_nonzero(grad[:, :128]) == 0
        assert torch.count_nonzero(grad[:, 193:]) == 0
    for current, saved in zip((*inputs, do, cu), before, strict=True):
        torch.testing.assert_close(current, saved, atol=0, rtol=0)


def test_rebuild_offsets_and_protect_saved_boundaries(npu):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as reference

    inputs, do = _inputs(npu)
    q, k, v, g, beta = inputs
    cu = torch.tensor([0, 64, 320], dtype=torch.int32, device=npu)
    with torch.no_grad():
        gdn.gated_delta_rule(_layer(), q, k, v, g=g, beta=beta, cu_seqlens=cu)
    cu[1] = 65  # The second document starts at state slot 2 instead of 1.
    out, _ = gdn.gated_delta_rule(_layer(), q, k, v, g=g, beta=beta, cu_seqlens=cu)
    assert type(out.grad_fn).__name__ == "_NativePackedGDNBackward"
    ref, _ = reference(q, k, v, g=g, beta=beta, cu_seqlens=cu.clone())
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    cu[1] = 64
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(out, inputs, do)


def test_no_launch_for_invalid_inverse_dimensions(npu, monkeypatch):
    from megatron.plugin.Ascend.ssm import packed_intra

    monkeypatch.setattr(packed_intra, "ASCEND_MAX_GRID_DIM", 32)
    for heads, width, split in [(9, 128, True), (17, 128, False), (8, 96, True), (0, 128, True)]:
        k = torch.empty(1, 65, heads, width, dtype=torch.bfloat16, device=npu)
        with pytest.raises(ValueError, match="Packed GDN"):
            packed_intra.packed_inverse(k, None, None, None, [], split_diagonal=split)
    g = torch.empty(1, 65, 32 * packed_intra._GATE_TILE + 1, device=npu)
    with pytest.raises(ValueError, match="gate scan"):
        packed_intra.packed_gate_scan(g, None, [])
