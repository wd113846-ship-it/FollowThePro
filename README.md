<div align="center">
  <div>
    <h1>
        Follow the Pro: Coach-Guided Stage Alignment for View-Invariant Egocentric-Exocentric Skill Assessment
    </h1>
  </div>
  <br/>
</div>

This repository contains the implementation of **Follow the Pro (FtP)**, a novel feature-level framework for **Cross-View Referenced Skill Assessment (CVRSA)** in egocentric–exocentric settings.

![](teaser.png)

FtP compares two egocentric executions by anchoring them to a fixed exocentric demonstration and determining which execution is better. It consists of two key modules:

- **Monotonic Stage Alignment (MoSA)**: learns latent stages in the demonstration and performs label-free stage-to-clip alignment via dynamic programming, producing calibrated posteriors and aligned features.
- **Stage-Informed View Invariance (SIVI)**: enforces invariance only at MoSA-verified correspondences with alignment-weighted contrastive learning, suppressing camera cue leakage and preventing cross-phase mixing.

Our method operates directly on pre-extracted features with **linear time complexity** in the product of the number of stages and clips, making it suitable for **resource-constrained augmented reality** deployment.

![](framework.png)

## Requirement

- torch==2.0.1
- torchvision==0.15.2
- tqdm
- numpy
- scipy
- tensorboardX
- ptflops

## Preparing datasets

We evaluate FtP on the **EgoExoLearn** dataset.
 You can download EgoExoLearn from [EgoExoLearn](https://github.com/OpenGVLab/EgoExoLearn) and extract **precomputed features** in `.npz` format to the `root_path` directory.

## Training and Validation Code

```
python train.py
```

## Acknowledgements

This code builds on prior works on skill assessment and cross-view learning. We thank the maintainers of [RAAN](https://github.com/aimagelab/RAAN) and [EgoExoLearn](https://github.com/google/egoexo) for open-sourcing their datasets and code.