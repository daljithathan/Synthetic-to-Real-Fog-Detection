# Synthetic-to-Real-Fog-Detection

Research artifact for **Does Progress on Synthetic Fog Transfer to Real Fog? A Controlled Study of Domain-Adaptive Object Detection**.

Daljit Singh, Ajay Pal Singh Chauhan, Alka Singla.

This repository documents a controlled comparison of supervised synthetic-fog training and Foggy-Aware Teacher (FAT) adaptation across synthetic and real fog datasets. It provides experimental configurations, analysis code, corrected numerical results, image-overlap records, and figure sources.

## Contents

- `configs/`: 24 supervised and 12 final FAT training argument snapshots.
- `environments/`: three captured package lists (supervised training, FAT training, evaluation).
- `reproduction/`: experiment and figure scripts; `fat_overlay/`: local additions to the FAT upstream implementation.
- `results/`: corrected validator and bootstrap tables, DCP results, and overlap records.
- `literature_audit/`: release versions of the 836-record screening register and 42-record core evidence table, version crosswalk and counts. Extracted third-party text and internal working notes are not redistributed. This is a focused audit, not a completed systematic review.
- `figures/`: editable main-figure sources; supplementary images are generated locally from licensed datasets.

## Start here

Run `python verify_release.py` to check the released numerical tables (standard library only). See [DATASETS.md](DATASETS.md) and [REPRODUCE.md](REPRODUCE.md) for the experiment workflow and limitations.

`val_all.csv` contains the primary validator mAP@0.5 values. `point_map.csv`, `ci_conditions.csv` and `pairs.csv` contain corrected rescoring and image-bootstrap results. The intervals are conditional on the trained checkpoints and target subsets; they do not include training uncertainty. Earlier bootstrap outputs and early-stopped runs are not included.

## Upstream code and licensing

FAT is based on [qinhongda8/FA_Teather](https://github.com/qinhongda8/FA_Teather), commit `3fa69365311b131262a239b4ddb89c2933599cba`. The upstream license is GNU AGPL version 3. Only the local training entry points, target configurations and no-stop configuration additions are supplied in `fat_overlay/`. No upstream repository clone or pretrained weights are bundled. Retain upstream notices and comply with the licenses of FAT, Ultralytics and the datasets. The project license applies to the authors' released code, not to third-party datasets or weights.

## Scope of reproducibility

The released tables and recorded configurations are archival research outputs. The staged scripts preserve the original experiment logic with a guard on replacement of existing cleaned URHI output. A clean-machine, full GPU reproduction has not been performed for this release. Dataset acquisition/conversion prerequisites and checkpoint availability are documented separately; no claim of bitwise reproducibility is made.
