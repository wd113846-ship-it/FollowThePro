# Alignment-Gated Cross-View Learning for Reference-Guided Skill Assessment

This repository contains the feature-level code package for **Follow the Pro (FtP)**, the framework proposed in *Alignment-Gated Cross-View Learning for Reference-Guided Skill Assessment*.

![Motivation for reference-guided skill assessment](teaser.png)

FtP uses an exocentric expert demonstration as a reference for comparing egocentric learner executions. The paper couples procedural correspondence with cross-view invariant learning through two components:

- **Soft Stage Correspondence (SSC)** discovers latent demonstration stages and estimates soft stage-to-clip correspondences under a weak stage-order prior, providing stage-consistent representations.
- **Alignment-Gated View Invariance (AGVI)** uses correspondence confidence to gate cross-view contrastive learning at reliably matched procedural stages.

![Overview of the Follow the Pro (FtP) framework with SSC and AGVI](framework.png)

The paper evaluates FtP on **EgoExoLearn** and **EgoExo-Fitness**. The dataset loader and training entry point provided in this package target the EgoExoLearn pairwise ranking setting and operate on pre-extracted features.

## Code organization

| File | Component |
| --- | --- |
| `ftp.py` | `FtP` model and attention-based feature processing |
| `ssc_stage_discovery.py` | `StageDiscovery`: latent stage prototypes and soft clip assignments |
| `ssc_correspondence.py` | `SoftStageCorrespondence`: cross-view stage correspondence |
| `ssc_loss.py` | `StageCorrespondenceLoss`: stage alignment loss |
| `agvi_gating.py` | `build_alignment_gate`: confidence-based correspondence gating |
| `agvi_loss.py` | `agvi_contrast_loss`: gated contrastive loss |
| `losses.py` | Ranking attention loss |
| `dataset.py` | EgoExoLearn feature loading and pair annotations |
| `opts.py` | Model, data, and training options |
| `train.py` | Training and validation entry point |

The code uses the current paper terminology. This naming update preserves the supplied implementation, including its computations, loss definitions, hyperparameter defaults, and training flow; it does not add or revise algorithms to match the paper equations. Renamed model attributes also change their corresponding `state_dict` key prefixes, so checkpoints created with the previous names require matching key renaming before loading.

## Requirements

- torch==2.0.1
- torchvision==0.15.2
- tqdm
- numpy
- scipy
- tensorboardX
- ptflops

## Preparing datasets

Download EgoExoLearn using the dataset reference supplied with the paper and prepare precomputed `.npz` features. Set `--root_path` to the egocentric feature directory and `--exo_root_path` to the exocentric feature directory. The loader reads `arr_0[0]` from each feature archive.

Provide pair annotations through `--train_list` and `--val_list` (defaults: `annotations/skill_train.txt` and `annotations/skill_val.txt`). Each row contains the better and worse video identifiers, separated by a space. Exocentric features are grouped in action subdirectories `06`, `18`, `20`, and `131415` under `exo_root_path`.

## Training and validation

```bash
python train.py
```

Configure paths and experiment options in `opts.py` or through its command-line arguments. The supplied default `--evaluate` setting is enabled and loads `--resume_ckpt`; select the intended training/evaluation settings in `opts.py` before running.

## Acknowledgements

This code builds on prior work on skill assessment and cross-view learning, including RAAN and EgoExoLearn. We thank their maintainers for releasing datasets and code.
