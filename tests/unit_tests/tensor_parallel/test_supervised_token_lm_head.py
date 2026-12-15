"""Compare projected-token loss and gradients to the dense sequence-parallel head."""

from types import MethodType, SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state, tensor_parallel
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("empty", [False, True])
def test_supervised_tokens_match_dense_head(empty):
    Utils.initialize_model_parallel(2, 1)
    try:
        model_parallel_cuda_manual_seed(1234)
        group = parallel_state.get_tensor_model_parallel_group()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            gradient_accumulation_fusion=False,
            cross_entropy_loss_fusion=False,
        )
        head = tensor_parallel.ColumnParallelLinear(
            128,
            256,
            config=config,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            tp_group=group,
        ).cuda()
        model = SimpleNamespace(
            config=config,
            output_layer=head,
            pg_collection=SimpleNamespace(tp=group),
            _scale_logits=lambda logits: logits,
        )
        model.compute_language_model_loss = MethodType(
            LanguageModule.compute_language_model_loss, model
        )
        x = torch.randn(16, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        labels = torch.arange(64, device="cuda").reshape(2, 32)
        mask = labels < 0 if empty else labels % 5 < 2
        loss = model.compute_language_model_loss(labels, head(x)[0])
        expected = torch.autograd.grad((loss * mask).sum(), (x, head.weight))
        actual = GPTModel._supervised_token_loss(model, x, labels, mask, None)
        grads = torch.autograd.grad((actual * mask).sum(), (x, head.weight))
        torch.testing.assert_close(actual, loss * mask, atol=1e-5, rtol=1e-5)
        for grad, ref in zip(grads, expected):
            torch.testing.assert_close(grad, ref, rtol=0.025, atol=0.01)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("count", [0, 1, 7, 8, 9, 16, 17])
def test_npu_supervised_linear_cross_entropy(monkeypatch, count):
    """Compare selected rows before and after fusion, including a shared output weight."""
    from megatron.plugin.platform import get_platform

    if get_platform().device_name() != "npu" or Utils.world_size % 4:
        pytest.skip("Requires Ascend and a multiple of four ranks")
    from megatron.plugin.Ascend.fusions import linear_cross_entropy as ce

    Utils.initialize_model_parallel(4, 1)
    try:
        group = parallel_state.get_tensor_model_parallel_group()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            tensor_model_parallel_size=4,
            sequence_parallel=True,
            bf16=True,
            params_dtype=torch.bfloat16,
            perform_initialization=False,
            gradient_accumulation_fusion=False,
            cross_entropy_loss_fusion=True,
            cross_entropy_fusion_impl="native",
        )
        head = tensor_parallel.ColumnParallelLinear(
            128,
            1024,
            config=config,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            tp_group=group,
        )
        torch.manual_seed(1234 + group.rank())
        with torch.no_grad():
            head.weight.normal_(std=0.0625)
        weight = head.weight if count != 9 else torch.randn_like(head.weight).requires_grad_()
        model = SimpleNamespace(
            config=config, output_layer=head, pg_collection=SimpleNamespace(tp=group)
        )
        model._scale_logits = MethodType(LanguageModule._scale_logits, model)
        model.compute_language_model_loss = MethodType(
            LanguageModule.compute_language_model_loss, model
        )
        if count == 9:
            config.use_mup = True
            config.mup_output_mult = 0.5
        x = torch.randn(8, 2, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
        positions = torch.arange(64, device="npu").view(2, 32)
        labels = (positions * 257) % 1024
        if count == 16:
            # Include the first and last label of each TP shard at an aligned row count.
            labels = (positions // 2 % 4) * 256 + (positions % 2) * 255
        mask = (positions * 13) % 64 < count
        upstream = (positions.float() + 1) / 64
        projected, hooks = [], []
        project = ce._project

        def track(rows, *args):
            projected.append(rows.size(0))
            return project(rows, *args)

        def run():
            supplied = weight if weight is not head.weight else None
            loss = GPTModel._supervised_token_loss(model, x, labels, mask, supplied)
            return loss, torch.autograd.grad(loss, (x, weight), upstream)

        monkeypatch.setattr(ce, "_project", track)
        monkeypatch.setattr(ce, "_CHUNK_LOGITS_BYTES", 8 * 256 * 2)
        monkeypatch.setenv("MEGATRON_FUSE_CE_MM", "0")
        expected, refs = run()
        assert not projected
        monkeypatch.setenv("MEGATRON_FUSE_CE_MM", "1")
        hook = head.register_forward_pre_hook(lambda *_: hooks.append(True))
        try:
            actual, grads = run()
        finally:
            hook.remove()
        assert hooks == [True]
        chunks = [min(8, count - start) for start in range(0, count, 8)] or [1]
        assert projected == (chunks * 2 if count > 8 else chunks)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        for grad, ref in zip(grads, refs):
            if count == 0:
                assert torch.count_nonzero(grad).item() == 0
            else:
                error = (grad.float() - ref.float()).norm()
                assert error / ref.float().norm().clamp_min(1e-12) < 0.01
    finally:
        Utils.destroy_model_parallel()
