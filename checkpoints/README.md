# Trained Checkpoint

The trained checkpoint (136 MB) is too large for this repository.

## Download

Download the checkpoint from HuggingFace and place it in this directory:

```
checkpoints/
└── exported/
    ├── dreamer_manifest.json
    └── dreamer_weights.bin
```

**HuggingFace link:** [major-scale/anim-binary-counting](https://huggingface.co/major-scale/anim-binary-counting)

## What's in the checkpoint

- `latest.pt` — Full DreamerV3 checkpoint (PyTorch, 136 MB, 500K training steps)
- `exported/` — Extracted weight matrices for the pure-numpy RSSM implementation used by the analysis scripts

The analysis scripts use the exported weights, not the full checkpoint. The exported directory contains:
- `dreamer_manifest.json` — Weight name mapping
- `dreamer_weights.bin` — Serialized weight matrices

## Battery data

You also need the battery data file (pre-collected hidden states from 15 episodes):

```
data/
└── battery.npz
```

Download from the same HuggingFace repo above.
