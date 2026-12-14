# Dataset preparation

Obtain datasets through their original distribution pages, subject to their respective terms. Images, annotations and model weights are not redistributed here.

- Cityscapes: https://www.cityscapes-dataset.com/ (2,975 training, 500 validation images).
- Foggy Cityscapes-DBF and Foggy Driving: https://people.ee.ethz.ch/~csakarid/SFSU_synthetic/ (FCS: each density 2,975 train / 500 validation; Foggy Driving: 33 fine-annotation test images, 101 total).
- RESIDE RTTS and URHI: https://sites.google.com/view/reside-dehaze-datasets (4,322 raw RTTS images; 4,321 converted/evaluated; 4,809 local URHI files).

The original scripts expect a workspace with `datasets/`, `runs_paper/`, `FA_Teather/`, `step4/`, `final/`. Staging instructions are in REPRODUCE.md. The paths below are relative to the workspace.

| Dataset | Expected path / YAML |
|---|---|
| Cityscapes converted | `datasets/cityscapes_yolo/cityscapes_yolo/dataset.yaml` |
| FCS raw DBF images | `datasets/fcs_raw/` |
| FCS converted labels | `datasets/foggy_cs_yolo/foggy_cs_yolo/labels/` |
| FCS original dense seed-0 training YAML | `datasets/foggy_cs_yolo/foggy_cs_yolo/foggy_cs_fixed.yaml` |
| FCS three density splits | `datasets/fcs_b0.005/data.yaml`, `fcs_b0.01/data.yaml`, `fcs_b0.02/data.yaml` |
| Foggy Driving raw | `datasets/Foggy_Driving/` |
| Foggy Driving converted | `datasets/fd_yolo/fd_test.yaml`, `fd_all.yaml` |
| RTTS raw | `datasets/rtts_raw/rtts/JPEGImages/` |
| RTTS converted | `datasets/rtts_yolo/rtts.yaml` |
| URHI raw | `datasets/urhi_raw/UnannotatedHazyImages/` |

The conversion scripts supplied cover Foggy Driving and construction of FCS density splits from already converted labels. Original Cityscapes/RTTS annotation conversion scripts and the original dense-fog seed-0 YAML are not in the recovered source archive; use independently prepared equivalents and verify counts, class IDs, scene IDs and annotation coordinates. The RTTS conversion omitted `CQ_Google_521` according to the experimental handover; check the exact original converted list using `results/tables/per_image_RTTS.csv`.

Supervised class order: person, rider, car, truck, bus, train, motorcycle, bicycle. RTTS contains five shared evaluation categories (person, car, bus, motorcycle, bicycle); preserve the Cityscapes ID mapping rather than renumbering the five classes independently. FAT uses a background ID and a different category order; see `make_fat_eval_sets.py` and the four target YAML files.

URHI filtered pool: 3,508 images after 1,295 permissively flagged cross-dataset images and six additional internal near-duplicate removals. The exact filenames and match records are released. Each real target subset uses 2,975 images sampled independently from its sorted pool with Python `random.Random(0)`. No detected overlap under the stated rule does not prove absence of all duplicates.
