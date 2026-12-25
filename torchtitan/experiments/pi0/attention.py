# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Joint attention for the image/text prefix and the state/action suffix."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch_remat as remat

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import (
    create_attention_mask,
    FlexAttentionMetadata,
    FlexInnerAttention,
)
from torchtitan.models.common.rope import CosSinRoPE

# Shape suffixes: B = batch, P = prefix length, S = suffix length,
# L = P + S, T = B * L, H = query or KV heads, K = query/key head dim,
# V = value head dim, U = flattened tokens of one expert, D = head dim.


@dataclass(frozen=True, slots=True, kw_only=True)
class Pi0AttentionMetadata:
    """Positions and visibility in sample-major [prefix, state, actions] order."""

    positions_BL: torch.Tensor  # noqa: N815
    prefix_length: int
    block_mask: FlexAttentionMetadata


def _get_pi0_mask_mod(
    valid_BL: torch.Tensor, *, prefix_length: int
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Allow attention between valid tokens in the same sample.

    State and actions share an expert but form separate attention groups.

    Query / Key    Prefix   State   Actions
    Prefix           yes      no       no
    State            yes     yes       no
    Actions          yes     yes      yes
    """
    length = valid_BL.shape[1]
    valid_T = valid_BL.flatten()

    def pi0_mask(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        same_sample = q_idx // length == kv_idx // length
        is_prefix_key = kv_idx % length < prefix_length
        is_action_query = q_idx % length > prefix_length
        visible = is_prefix_key | (q_idx == kv_idx) | is_action_query
        return same_sample & valid_T[q_idx] & valid_T[kv_idx] & visible

    return pi0_mask


def _join_projections(
    prefix_UHD: torch.Tensor, suffix_UHD: torch.Tensor, *, batch_size: int
) -> torch.Tensor:
    # Restore the sample axis before concatenating. A flat cat would put
    # every sample's prefix before the first sample's state.
    return torch.cat(
        (
            prefix_UHD.unflatten(0, (batch_size, -1)),
            suffix_UHD.unflatten(0, (batch_size, -1)),
        ),
        dim=1,
    ).flatten(0, 1)


class Pi0JointAttention(Module):
    """Attend in a common head space before projecting back to each expert."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        rope: CosSinRoPE.Config
        inner_attention: FlexInnerAttention.Config

        def build_attention_metadata(
            self, prefix_mask_BP: torch.Tensor, *, num_actions: int
        ) -> Pi0AttentionMetadata:
            """Build once per microbatch. True marks a valid image or text token."""
            if prefix_mask_BP.ndim != 2 or prefix_mask_BP.dtype != torch.bool:
                raise ValueError(
                    "prefix_mask_BP must be a boolean [batch, prefix] mask"
                )
            if num_actions < 1:
                raise ValueError("Pi0 requires at least one action per sample")

            batch_size, prefix_length = prefix_mask_BP.shape
            # State and actions are always present. Padding in the prefix
            # consumes no RoPE positions, including for a missing camera.
            suffix_mask_BS = prefix_mask_BP.new_ones((batch_size, 1 + num_actions))
            valid_BL = torch.cat((prefix_mask_BP, suffix_mask_BS), dim=1)
            positions_BL = (valid_BL.long().cumsum(dim=1) - 1).clamp_min(0)
            num_tokens = valid_BL.numel()
            block_mask = create_attention_mask(
                _get_pi0_mask_mod(valid_BL, prefix_length=prefix_length),
                1,
                None,
                num_tokens,
                num_tokens,
                device=valid_BL.device,
                BLOCK_SIZE=self.inner_attention.block_size,
                separate_full_blocks=not is_in_batch_invariant_mode(),
                compute_dq_write_order=(
                    self.inner_attention.kernel_options.get("BACKEND") == "FLASH"
                    and torch.are_deterministic_algorithms_enabled()
                ),
            )
            return Pi0AttentionMetadata(
                positions_BL=positions_BL,
                prefix_length=prefix_length,
                block_mask=block_mask,
            )

    def __init__(self, config: Config):
        super().__init__()
        self.rope = config.rope.build()
        self.inner_attention = config.inner_attention.build()

    def forward(
        self,
        prefix_qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        suffix_qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        attention_metadata: Pi0AttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, length = attention_metadata.positions_BL.shape
        q_THK, k_THK, v_THV = (
            _join_projections(prefix_UHD, suffix_UHD, batch_size=batch_size)
            for prefix_UHD, suffix_UHD in zip(prefix_qkv, suffix_qkv, strict=True)
        )
        # RoPE positions continue across the prefix/state boundary.
        remat.recompute_needs_tensor(q_THK, k_THK)
        q_THK, k_THK = self.rope(
            q_THK, k_THK, attention_metadata.positions_BL.flatten()
        )
        out_THV = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            q_THK,
            k_THK,
            v_THV,
            attention_metadata=attention_metadata.block_mask,
            scale=q_THK.shape[-1] ** -0.5,
            enable_gqa=q_THK.shape[1] != k_THK.shape[1],
        )
        remat.recompute_needs_tensor(out_THV)
        out_BLHV = out_THV.unflatten(0, (batch_size, length))
        prefix_length = attention_metadata.prefix_length
        return (
            out_BLHV[:, :prefix_length].flatten(0, 1),
            out_BLHV[:, prefix_length:].flatten(0, 1),
        )
