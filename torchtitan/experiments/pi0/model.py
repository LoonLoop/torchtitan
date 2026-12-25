# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pi0 transformer block with joint attention across two Gemma experts."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import BinaryActivationFn
from torchtitan.models.common.attention import QKVLinear
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.norm import residual_sum_and_norm
from torchtitan.models.qwen3_5.model import OffsetRMSNorm

from .attention import Pi0AttentionMetadata, Pi0JointAttention

# Shape suffixes: B = batch, P = prefix length, S = state plus action length,
# D = expert width (VLM width in the block), E = action expert width,
# T = flattened tokens of one expert, H = query heads, V = value head dim,
# F = feed-forward hidden dimension.


class GeGLU(BinaryActivationFn):
    """Gemma uses the tanh approximation of GELU on the gate projection."""

    @dataclass(kw_only=True, slots=True)
    class Config(BinaryActivationFn.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    def _activation_fn(
        self, gate_TF: torch.Tensor, up_TF: torch.Tensor, /
    ) -> torch.Tensor:
        return F.gelu(gate_TF, approximate="tanh") * up_TF


class Pi0Expert(Module):
    """Expert parameters used before and after the block's joint attention."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        attention_norm: OffsetRMSNorm.Config
        qkv_linear: QKVLinear.Config
        wo: Linear.Config
        ffn_norm: OffsetRMSNorm.Config
        feed_forward: DenseFeedForward.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention_norm = config.attention_norm.build()
        self.qkv_linear = config.qkv_linear.build()
        self.wo = config.wo.build()
        self.ffn_norm = config.ffn_norm.build()
        self.feed_forward = config.feed_forward.build()

    def pre_attention(
        self, x_TD: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.qkv_linear(self.attention_norm(x_TD))

    def post_attention(
        self, x_TD: torch.Tensor, *, attention_THV: torch.Tensor
    ) -> torch.Tensor:
        """Apply the output projection, residual connections and feed-forward layer."""
        delta_TD = self.wo(attention_THV.flatten(1))
        remat.recompute_needs_tensor(delta_TD)
        x_TD, ffn_input_TD = residual_sum_and_norm(x_TD, delta_TD, self.ffn_norm)
        ffn_out_TD = self.feed_forward(ffn_input_TD)
        return remat.region(
            torch.add, self.remat_region_name("ffn_residual"), recompute=False
        )(x_TD, ffn_out_TD)


class Pi0TransformerBlock(Module):
    """Pair one VLM layer with one action layer at the same depth.

    The VLM handles image and text tokens. The action expert handles one
    state token followed by noisy actions. Only projected heads are joined,
    so the two residuals retain their independent widths.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        vlm: Pi0Expert.Config
        action_expert: Pi0Expert.Config
        attention: Pi0JointAttention.Config

        def __post_init__(self) -> None:
            vlm = self.vlm.qkv_linear
            action = self.action_expert.qkv_linear
            if (
                vlm.n_heads != action.n_heads
                or vlm.n_kv_heads != action.n_kv_heads
                or vlm.head_dim != action.head_dim
            ):
                raise ValueError(
                    "Pi0 experts must agree on Q/KV head counts and head_dim"
                )
            if self.attention.rope.dim != vlm.head_dim:
                raise ValueError("Pi0 RoPE must cover the full attention head")

    def __init__(self, config: Config):
        super().__init__()
        self.vlm = config.vlm.build()
        self.action_expert = config.action_expert.build()
        self.attention = config.attention.build()

    def forward(
        self,
        prefix_BPD: torch.Tensor,
        suffix_BSE: torch.Tensor,
        *,
        attention_metadata: Pi0AttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, prefix_length, _ = prefix_BPD.shape
        if (
            suffix_BSE.shape[0] != batch_size
            or attention_metadata.prefix_length != prefix_length
            or attention_metadata.positions_BL.shape
            != (batch_size, prefix_length + suffix_BSE.shape[1])
        ):
            raise ValueError("Pi0 attention metadata must match the prefix and suffix")

        prefix_TD = prefix_BPD.flatten(0, 1)
        suffix_TE = suffix_BSE.flatten(0, 1)
        prefix_THV, suffix_THV = self.attention(
            self.vlm.pre_attention(prefix_TD),
            self.action_expert.pre_attention(suffix_TE),
            attention_metadata=attention_metadata,
        )
        prefix_TD = self.vlm.post_attention(prefix_TD, attention_THV=prefix_THV)
        suffix_TE = self.action_expert.post_attention(
            suffix_TE, attention_THV=suffix_THV
        )
        return prefix_TD.view_as(prefix_BPD), suffix_TE.view_as(suffix_BSE)
