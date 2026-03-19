# Code and Reproduction

All analysis in the [writeup](../WRITEUP.md) was produced by the scripts in this directory. The RSSM forward pass runs in pure numpy (no PyTorch required for analysis).

## Setup

```bash
pip install -r requirements.txt
```

You also need:
1. **Exported weights** in `checkpoints/exported/` (see [checkpoints/README.md](../checkpoints/README.md))
2. **Battery data** in `data/battery.npz` (pre-collected hidden states from 15 episodes)

## Directory Structure

```
code/
├── quick_ghe_binary.py        # RSSM forward pass + evaluation battery (shared module)
├── requirements.txt
├── analysis/                  # Scripts that produce each finding
│   ├── verify_dual_mode.py    # Table 2: FTLE, spectral radius, dual-mode verification
│   ├── delta_h_tracking.py    # Section 4: Δh decomposition, probe-null fraction
│   ├── decoder_lens.py        # What the RSSM "believes" during cascades
│   ├── probe_null_pca.py      # Section 4: 6-PC staging workspace characterization
│   ├── input_ablation_cascade.py      # Table 1: observation ablation, cascade completion
│   ├── ena_threshold_test.py          # Section 5: perturbation robustness, all-or-nothing
│   ├── ghost_point_detection.py       # Table 4: ghost points, speed profiles
│   ├── untrained_baseline_ftle.py     # Table 5: trained vs untrained comparison
│   └── priming_window_perturbation.py # Table 3: priming window sweep
├── environments/
│   └── binary_counting_env.py # The 4-bit binary counting environment (gym 0.26)
└── training/
    ├── train_binary.py        # DreamerV3 training launcher
    ├── dreamer_binary.py      # DreamerV3 environment shim
    └── configs.yaml           # Hyperparameter configs
```

## Reproducing Key Results

Each analysis script is self-contained. Run from the repo root:

```bash
# Table 2: Dual-mode dynamics (FTLE, spectral radius)
python code/analysis/verify_dual_mode.py

# Table 1: Observation ablation — cascade completion rates
python code/analysis/input_ablation_cascade.py

# Table 3: Priming window sweep
python code/analysis/priming_window_perturbation.py

# Table 4: Ghost point detection
python code/analysis/ghost_point_detection.py

# Table 5: Trained vs untrained RSSM comparison
python code/analysis/untrained_baseline_ftle.py

# Section 4: Staging workspace (probe-null PCA)
python code/analysis/probe_null_pca.py

# Section 4: Δh decomposition
python code/analysis/delta_h_tracking.py
```

Scripts write JSON results to `artifacts/` and figures to `figures/`.

## Training from Scratch

Training requires [DreamerV3-torch](https://github.com/NM512/dreamerv3-torch) and a GPU:

```bash
# Install DreamerV3
git clone https://github.com/NM512/dreamerv3-torch.git
pip install -r dreamerv3-torch/requirements.txt

# Train (default config, ~4 hours on a single GPU)
python code/training/train_binary.py
```

See `code/training/configs.yaml` for hyperparameter profiles.

## Notes

- All scripts use path constants at the top of each file. These default to relative paths from the repo root. If your directory layout differs, update the constants at the top of the relevant script.
- The RSSM implementation in `quick_ghe_binary.py` is a pure-numpy reimplementation of the DreamerV3 GRU dynamics. It loads exported weight matrices and runs the forward pass without PyTorch, making analysis lightweight and reproducible.
- Battery data (`battery.npz`) contains pre-collected hidden states `h_t`, observations, and environment state from 15 episodes. This avoids re-running the model for each analysis.
