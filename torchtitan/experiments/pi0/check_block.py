# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compare one pretrained Pi0 block with LeRobot on a single CUDA device."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from lerobot.policies.common.vla_utils import prepare_attention_masks_4d
from lerobot.policies.pi0.modeling_pi0 import compute_layer_complete
from lerobot.policies.pi_gemma import PiGemmaModel
from safetensors import safe_open
from transformers import GemmaConfig

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.experiments.pi0.check_masks import check_mask
from torchtitan.experiments.pi0.flavors import make_block_config


class _ValidationCompile(LocalCompileConfig):
    """Use a fixed FlexAttention configuration for both prefix lengths."""

    @staticmethod
    def _compile(reference, **kwargs):
        if "options" in kwargs:
            kwargs["options"] = dict(
                kwargs["options"], max_autotune=False, coordinate_descent_tuning=False
            )
        return torch.compile(reference, **kwargs)


def _gemma(width, hidden):
    # Only the layer and rotary embedding are used. Skip the full vocabulary.
    return (
        PiGemmaModel(
            GemmaConfig(
                vocab_size=16,
                hidden_size=width,
                intermediate_size=hidden,
                num_hidden_layers=1,
                num_attention_heads=8,
                num_key_value_heads=1,
                head_dim=256,
                attention_dropout=0.0,
                hidden_activation="gelu_pytorch_tanh",
            )
        )
        .to("cuda")
        .eval()
    )


def _logical_tensors(block, *, gradients):
    """Expose the fused parameters or their gradients under LeRobot names."""

    def value(module):
        return module.weight.grad if gradients else module.weight

    result = {}
    for branch, expert in (
        ("paligemma.model.language_model", block.vlm),
        ("gemma_expert.model", block.action_expert),
    ):
        # A single KV head makes the fused layout [all Q heads, K, V].
        qkv = value(expert.qkv_linear.wqkv)
        q, k, v = (None,) * 3 if qkv is None else qkv.split([2048, 256, 256])
        gate_up = value(expert.feed_forward.w13)
        gate, up = (None, None) if gate_up is None else gate_up.unbind()
        for key, tensor in {
            "input_layernorm": value(expert.attention_norm),
            "self_attn.q_proj": q,
            "self_attn.k_proj": k,
            "self_attn.v_proj": v,
            "self_attn.o_proj": value(expert.wo),
            "post_attention_layernorm": value(expert.ffn_norm),
            "mlp.gate_proj": gate,
            "mlp.up_proj": up,
            "mlp.down_proj": value(expert.feed_forward.w2),
        }.items():
            result[f"{branch}.layers.0.{key}.weight"] = tensor
    return result


@torch.no_grad()
def _load_weights(path, block, layers):
    reference = {
        f"{branch}.layers.0.{name}": parameter
        for branch, layer in zip(
            ("paligemma.model.language_model", "gemma_expert.model"),
            layers,
            strict=True,
        )
        for name, parameter in layer.named_parameters()
    }
    target = _logical_tensors(block, gradients=False)
    assert reference.keys() == target.keys()
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        for name, parameter in reference.items():
            weight = checkpoint.get_tensor(f"paligemma_with_expert.{name}")
            if weight.shape != parameter.shape or weight.dtype != torch.float32:
                raise ValueError(f"Expected FP32 {tuple(parameter.shape)} for {name}")
            assert target[name].shape == parameter.shape
            parameter.copy_(weight)
            target[name].copy_(parameter)
    return reference


def _compare(label, actual, expected):
    assert actual.keys() == expected.keys()
    errors = {}
    for name, ref in expected.items():
        x = actual[name]
        assert (x is None) == (ref is None), name
        if ref is None:
            continue
        norm = ref.norm()
        if norm == 0:
            torch.testing.assert_close(x, ref, rtol=0, atol=0)
            errors[name] = 0.0
        else:
            errors[name] = ((x - ref).norm() / norm).item()
            assert errors[name] < 1e-5, (label, name, errors[name])
    print(
        f"{label}: {len(errors)}/{len(expected)} tensors, max relative L2 {max(errors.values()):.6g}"
    )


def _check_block(path, *, prefix_length, bf16):
    torch.manual_seed(42)
    config = make_block_config(max_context_length=512)
    config.attention.inner_attention.kernel_options.update(
        BLOCK_M=16,
        BLOCK_N=16,
        BLOCK_M1=16,
        BLOCK_N1=16,
        BLOCK_M2=16,
        BLOCK_N2=16,
        num_stages=1,
        num_warps=4,
    )
    block = config.build()
    block.init_states()
    block.to("cuda").eval()
    vlm, action = _gemma(2048, 16384), _gemma(1024, 4096)
    layers = [vlm.layers[0], action.layers[0]]
    params = _load_weights(path, block, layers)

    if prefix_length == 5:
        keep = torch.tensor(
            [[True, True, True, False, False], [False, True, False, True, True]],
            device="cuda",
        )
    else:
        # 256 image positions and 48 text positions. Sample 2 has no image.
        keep = torch.ones((2, 304), device="cuda", dtype=torch.bool)
        keep[0, 273:] = False
        keep[1, :256] = False
        keep[1, 289:] = False
    print(f"Prefix length {prefix_length}, valid counts {keep.sum(1).tolist()}")
    metadata, mask, positions = check_mask(config, keep, 50)
    attention_mask = prepare_attention_masks_4d(mask)
    inputs = [
        torch.randn(2, prefix_length, 2048, device="cuda"),
        torch.randn(2, 51, 1024, device="cuda"),
    ]
    probes = [torch.randn_like(x) for x in inputs]

    def reference(xs):
        return compute_layer_complete(
            xs, attention_mask, positions, [None, None], layers, vlm.rotary_emb
        )

    def candidate(xs):
        return block(*xs, attention_metadata=metadata)

    def valid(ys):
        return {
            "prefix": ys[0][keep].detach().float(),
            "suffix": ys[1].detach().float(),
        }

    def backward(forward, *, joint):
        xs = [x.clone().requires_grad_() for x in inputs]
        ys = forward(xs)
        if joint:
            torch.autograd.backward((ys[0][keep], ys[1]), (probes[0][keep], probes[1]))
        else:
            # Exclude the state from the objective, but keep it on the attention path.
            loss = F.mse_loss(ys[1][:, 1:], probes[1][:, 1:])
            loss.backward()
            print(f"{forward.__name__} action MSE: {loss.item():.12g}")
        return valid(ys), {"prefix": xs[0].grad, "suffix": xs[1].grad}

    with torch.no_grad():
        fp32 = valid(reference(inputs))
        _compare("FP32 forward", valid(candidate(inputs)), fp32)

    for joint in (True, False):
        label = "joint" if joint else "actions"
        expected, ref_grads = backward(reference, joint=joint)
        actual, grads = backward(candidate, joint=joint)
        _compare(f"{label} forward", actual, expected)
        ref_grads.update({name: p.grad for name, p in params.items()})
        grads.update(_logical_tensors(block, gradients=True))
        _compare(f"{label} gradients", grads, ref_grads)
        grad_norm = torch.stack(
            [p.grad.norm() for p in block.parameters() if p.grad is not None]
        ).norm()
        print(f"{label} parameter grad norm: {grad_norm.item():.12g}")
        if joint:
            assert all(g is not None for g in grads.values())
        else:
            assert grads["prefix"].norm() > 0
            prefix = "paligemma.model.language_model.layers.0.self_attn."
            assert grads[prefix + "q_proj.weight"].count_nonzero() == 0
            for projection in ("k_proj", "v_proj"):
                assert grads[prefix + projection + ".weight"].norm() > 0
        del grads, ref_grads
        for module in (block, vlm, action):
            module.zero_grad(set_to_none=True)

    if bf16:
        # Preserve FP32 normalization weights and RoPE caches.
        for model in (block, vlm, action):
            for module in model.modules():
                if isinstance(module, torch.nn.Linear):
                    module.bfloat16()
        with torch.no_grad():
            xs = [x.bfloat16() for x in inputs]
            for name, fn in (("LeRobot", reference), ("TorchTitan", candidate)):
                for key, x in valid(fn(xs)).items():
                    error = (x - fp32[key]).norm() / fp32[key].norm()
                    assert torch.isfinite(error)
                    print(
                        f"{name} BF16 {key} vs LeRobot FP32 relative L2: {error.item():.6g}"
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="lerobot/pi0_base model.safetensors"
    )
    parser.add_argument(
        "--bf16", action="store_true", help="Also report BF16 forward errors"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    _ValidationCompile().apply()
    for length in (5, 304):
        _check_block(args.checkpoint, prefix_length=length, bf16=args.bf16)
    print("Passed both FP32 block checks.")


if __name__ == "__main__":
    main()
