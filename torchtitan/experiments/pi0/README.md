# π₀ transformer block prototype

This experiment implements one full-width [π₀](https://arxiv.org/abs/2410.24164)
block. It takes precomputed embeddings. The vision encoder, action head,
flow-matching objective, trainer and π₀.₅ are outside this prototype.

[Pi0TransformerBlock](model.py) keeps separate residual streams for the two
Gemma experts. Both project to 8 query heads and 1 KV head of width 256.
[Pi0JointAttention](attention.py) joins the projected heads in sample order,
applies RoPE and FlexAttention once, and splits the result before the two
output projections.

| Query | Expert | Width | Visible keys in the same sample |
| --- | --- | ---: | --- |
| Image or text | Vision-language | 2048 | Valid image and text tokens |
| State | Action | 1024 | Valid prefix and state |
| Noisy action | Action | 1024 | Valid prefix, state and all actions |

Padding consumes no positions, and samples cannot attend to each other.

## Run the checks

From the repository root, use a TorchTitan environment with the dependencies
in [requirements.txt](../../../requirements.txt). The checks also use
Transformers and [LeRobot at 83883ae60](https://github.com/huggingface/lerobot/tree/83883ae60a8e1682552b6853e4170c74d83a4525).
Only the validation scripts import LeRobot.

For the CPU checks, the following commands create a Python 3.12 environment.

```bash
uv venv --python 3.12 .venv-pi0
source .venv-pi0/bin/activate
uv pip install -r requirements.txt torch==2.15.0 transformers==5.22.2 \
  'lerobot[pi,dataset] @ git+https://github.com/huggingface/lerobot.git@83883ae60a8e1682552b6853e4170c74d83a4525'
```

### Mask and position checks (CPU)

```bash
python -m torchtitan.experiments.pi0.check_masks
```

[check_masks.py](check_masks.py) compares all query/key pairs against
LeRobot's `make_att_2d_masks` and checks position IDs for valid tokens.
It covers 496 cases across prefix lengths 1–5, every prefix validity pattern,
one or two samples, and action lengths 1, 2, 4 and 50. This check needs no
weights.

To also compare the [BAGEL split rules from #6826](https://github.com/pytorch/torchtitan/issues/6826),
place the [pinned attention_mask.py](https://github.com/Mxandre/torchtitan/blob/15fde989ff4d465e8daa7d160cf15ba299068250/torchtitan/experiments/mixture_of_transformers/attention_mask.py)
on the Python path as `bagel_attention_mask.py`:

```bash
mkdir -p outputs/pi0
curl -fsSL https://raw.githubusercontent.com/Mxandre/torchtitan/15fde989ff4d465e8daa7d160cf15ba299068250/torchtitan/experiments/mixture_of_transformers/attention_mask.py \
  -o outputs/pi0/bagel_attention_mask.py
echo '39547da11d543c07165ffe5f39bb8d820b1b32d1587cbe3ef2ad07f81e96891a  outputs/pi0/bagel_attention_mask.py' | shasum -a 256 -c - &&
PYTHONPATH="outputs/pi0:${PYTHONPATH}" python -m torchtitan.experiments.pi0.check_masks --bagel
```

The optional check packs valid tokens with one document per sample and
uses `full`, `causal` and `noise` for the three groups. Each trailing pad
gets its own document. Only the padding diagonal differs from LeRobot.

### Pretrained block comparison (one CUDA GPU)

[check_block.py](check_block.py) reads only the 18 FP32 tensors of layer 0
from [lerobot/pi0_base](https://huggingface.co/lerobot/pi0_base/tree/6e245399ad403ccf02b8112b73cfdc2633068f38).
Pass a local safetensors file with the original parameter names. To download
the full checkpoint (about 14 GB) and run both prefix lengths:

```bash
hf download lerobot/pi0_base model.safetensors \
  --revision 6e245399ad403ccf02b8112b73cfdc2633068f38 --local-dir outputs/pi0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m torchtitan.experiments.pi0.check_block outputs/pi0/model.safetensors --bf16
```

Both implementations use the same synthetic embeddings (seed 42), one
state and 50 actions per sample. The long case masks all 256 image positions
in one sample. The test compares valid outputs, both input gradients and
parameter gradients with LeRobot's [compute_layer_complete](https://github.com/huggingface/lerobot/blob/83883ae60a8e1682552b6853e4170c74d83a4525/src/lerobot/policies/pi0/modeling_pi0.py#L78).
A random linear combination of both outputs exercises all parameters.
A second backward pass uses MSE on action hidden states alone to verify
that gradients reach the prefix and its key and value projections.

The FP32 check requires per-tensor relative L2 error below 1e-5, exact zeros
for zero references and matching unused gradients. The optional `--bf16`
flag reports forward errors for both implementations against LeRobot FP32.

| Maximum relative L2 error (FP32) | 5 prefix positions | 304 prefix positions |
| --- | ---: | ---: |
| Outputs | 5.23e-7 | 1.94e-6 |
| Joint gradients | 4.18e-6 | 4.38e-6 |
| Action-only gradients | 1.04e-6 | 1.86e-6 |

These results used an RTX 3060, PyTorch 2.17.0.dev20261217+cu132 and
Transformers 5.27.1 with the pinned LeRobot source on the Python path.
That PyTorch nightly is newer than the version range in LeRobot's package
metadata. For that setup, use an existing CUDA environment with the LeRobot
dependencies and put the pinned checkout's `src` directory on `PYTHONPATH`.
The CUDA check uses compiled FlexAttention with fixed 16 × 16 tiles and
autotuning disabled. These are numerical checks only.
