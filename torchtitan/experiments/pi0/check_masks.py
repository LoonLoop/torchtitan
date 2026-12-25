# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check Pi0 token visibility and positions against LeRobot on CPU."""

import argparse
from itertools import product

import torch
from lerobot.policies.common.vla_utils import make_att_2d_masks
from torch.nn import functional as F

from torchtitan.experiments.pi0.flavors import make_block_config


def _check_bagel(valid, expected, prefix_length):
    # Optional reference from the BAGEL prototype in #6826 (see README).
    from bagel_attention_mask import (
        get_mot_mask_mod,
        SPLIT_MODE_CAUSAL,
        SPLIT_MODE_FULL,
        SPLIT_MODE_NOISE,
    )

    batch, length = valid.shape
    num_pads = int((~valid).sum())
    documents = torch.arange(batch)[:, None].expand_as(valid)[valid]
    groups = torch.zeros(length, dtype=torch.long)
    groups[prefix_length] = 1
    groups[prefix_length + 1 :] = 2
    groups = groups.expand_as(valid)[valid]
    modes = torch.tensor([SPLIT_MODE_FULL, SPLIT_MODE_CAUSAL, SPLIT_MODE_NOISE])
    # Compact each sample. BAGEL assigns each trailing pad its own document.
    pads = torch.arange(num_pads)
    mask = get_mot_mask_mod(
        torch.cat((documents, batch + pads)),
        torch.cat((3 * documents + groups, 3 * batch + pads)),
        torch.cat((modes[groups], torch.full_like(pads, SPLIT_MODE_CAUSAL))),
    )
    idx = torch.arange(valid.numel())
    packed = expected[valid.flatten()][:, valid.flatten()]
    torch.testing.assert_close(
        mask(0, 0, idx[:, None], idx[None, :]),
        torch.block_diag(packed, torch.eye(num_pads, dtype=torch.bool)),
    )


def check_mask(config, prefix_mask, num_actions, *, bagel=False):
    """Check sample isolation, state visibility and RoPE on valid positions."""
    prefix_length = prefix_mask.size(1)
    valid = F.pad(prefix_mask, (0, num_actions + 1), value=True)
    starts = torch.zeros_like(valid)
    # LeRobot starts a new attention group at the state and the first action.
    starts[:, prefix_length : prefix_length + 2] = True
    reference = make_att_2d_masks(valid, starts)
    positions = valid.long().cumsum(1) - 1
    metadata = config.attention.build_attention_metadata(
        prefix_mask, num_actions=num_actions
    )
    torch.testing.assert_close(metadata.positions_BL[valid], positions[valid])
    idx = torch.arange(valid.numel(), device=valid.device)
    actual = metadata.block_mask.mask_mod(0, 0, idx[:, None], idx[None, :])
    expected = torch.block_diag(*reference)
    torch.testing.assert_close(actual, expected)
    if bagel:
        _check_bagel(valid, expected, prefix_length)
    return metadata, reference, positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bagel", action="store_true", help="Also check the packed mask from #6826"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.compiler.set_stance("force_eager")
    config = make_block_config(max_context_length=64)
    count = 0
    for length, num_actions in product(range(1, 6), (1, 2, 4, 50)):
        for bits in product((False, True), repeat=length):
            for rows in ([bits], [bits, tuple(not bit for bit in bits)]):
                check_mask(config, torch.tensor(rows), num_actions, bagel=args.bagel)
                count += 1
    print(f"Passed {count} mask and position checks (BAGEL={args.bagel}).")


if __name__ == "__main__":
    main()
