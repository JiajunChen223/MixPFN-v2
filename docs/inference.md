# Inference

Built with PriorLabs-TabPFN.

## Installation and checkpoint setup

Use Python 3.11 and an environment with PyTorch that supports your CUDA installation. Install the pinned TabPFN runtime with `python -m pip install -r requirements.txt`. Use a CUDA device for the paper replay. CPU inference is available as a separate execution option and is not a bitwise replay guarantee.

Obtain `tabpfn-v2-regressor-v2_default.ckpt` from the [pinned Prior Labs checkpoint page](https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/4972a65a1b30806315c6f92499959ffbfc69a673/tabpfn-v2-regressor-v2_default.ckpt). SHA-256: `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736`. The CLI requires explicit local checkpoint paths and verifies the backbone hash. It does not download weights.

Download the paper adapters from the [checkpoint release](https://github.com/JiajunChen223/MixPFN-v2/releases/tag/v0.1.0). Select the dataset and seed from the asset manifest. Supply an adapter matching the exact spectral wavelength grid and target count. Independently obtained research checkpoints require the same input preprocessing and target ordering. Checkpoint bytes are loaded with PyTorch's weights-only path.

## Input packets

| File | Keys |
| --- | --- |
| Support NPZ | `X` (float32 standardized spectra, rows × wavelengths), `Y` (mineral abundance fractions, rows × targets), Unicode `row_ids`, `groups`, `target_names` |
| Query NPZ | Same fields except `Y`. Rows and groups must be disjoint from support. |
| Scalers NPZ | `outer_mean` and `outer_scale` per wavelength, with optional `wavelength_nm` for an exact grid check. Fit using the permitted support/fit partition. The implementation reconstructs ordered reflectance with `raw = X * outer_scale + outer_mean`. |

```sh
python run.py predict --support support.npz --query query.npz --scalers scalers.npz --adapter adapter.pt --backbone tabpfn-v2-regressor-v2_default.ckpt --device cuda:0 --seed 0 --output predictions.npz
```

For an included paper episode, replace the support, query and scaler arguments with `--episode model_inputs/china/inputs.npz`. Its feature order and targets are supplied by the archive. For individual packets, preserve the same target order used in training. Use `--limit N` for a small replay. Output keys are `raw_fraction`, `routes`, `row_ids`, `groups` and `target_names`. To obtain percentages, clip each fraction to [0,1] and multiply by 100. Presence uses inclusive thresholding; assemblage is the set of phases called present.

## Reproducibility boundary

The numerical scoring command recomputes metrics from archived outputs. The inference command executes the released architecture with supplied compatible inputs and weights. This release provides inference and result scoring. The original training harness is incomplete in the retained archive. Retraining the exact historical models or the external baselines is outside the verified workflow. The original paper used the native eight-member TabPFNv2 regression engine. Exact floating-point equality across operating systems and CUDA stacks is not guaranteed.
