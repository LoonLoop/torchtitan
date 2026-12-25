# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Block configuration for the paired Gemma 2B and 300M experts in Pi0."""

from dataclasses import replace
from functools import partial

from torch import nn

from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.config_utils import make_ffn_config, make_gqa_config
from torchtitan.models.common.decoder_sharding import (
    inner_attention_local_spmd_sharding_config,
    norm_sharding_config,
    rope_cache_sharding_config,
)
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.qwen3_5.model import OffsetRMSNorm

from .attention import Pi0JointAttention
from .model import GeGLU, Pi0Expert, Pi0TransformerBlock

_LINEAR_INIT = {"weight": partial(nn.init.normal_, std=0.02)}
# Both experts need the same head dimension even though their residual widths differ.
_HEAD_DIM = 256


def _make_expert_config(
    dim: int, *, hidden_dim: int, inner_attention: FlexInnerAttention.Config
) -> Pi0Expert.Config:
    gqa = make_gqa_config(
        dim=dim,
        n_heads=8,
        n_kv_heads=1,
        head_dim=_HEAD_DIM,
        wqkv_param_init=_LINEAR_INIT,
        wo_param_init=_LINEAR_INIT,
        inner_attention=inner_attention,
        rope=None,
        enable_sp=False,
    )
    ffn = make_ffn_config(
        dim=dim,
        hidden_dim=hidden_dim,
        w13_param_init=_LINEAR_INIT,
        w2_param_init=_LINEAR_INIT,
        enable_sp=False,
    )
    # Gemma learns an offset from unit gain and keeps it in FP32.
    norm = OffsetRMSNorm.Config(
        dim=dim,
        param_init={"weight": nn.init.zeros_},
        preserve_dtype_params=("weight",),
        sharding_config=norm_sharding_config(enable_sp=False),
    )
    return Pi0Expert.Config(
        attention_norm=norm,
        qkv_linear=gqa.qkv_linear,
        wo=gqa.wo,
        ffn_norm=replace(norm),
        feed_forward=replace(ffn, activation_fn=GeGLU.Config()),
    )


def make_block_config(*, max_context_length: int) -> Pi0TransformerBlock.Config:
    """Configure one Pi0 block. The context includes the state and actions."""
    inner_attention = FlexInnerAttention.Config(
        sharding_config=inner_attention_local_spmd_sharding_config()
    )
    return Pi0TransformerBlock.Config(
        vlm=_make_expert_config(
            2048, hidden_dim=16384, inner_attention=inner_attention
        ),
        action_expert=_make_expert_config(
            1024, hidden_dim=4096, inner_attention=inner_attention
        ),
        attention=Pi0JointAttention.Config(
            rope=CosSinRoPE.Config(
                dim=_HEAD_DIM,
                max_context_length=max_context_length,
                sharding_config=rope_cache_sharding_config(),
            ),
            inner_attention=inner_attention,
        ),
    )
