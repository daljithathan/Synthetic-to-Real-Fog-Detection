# Reproduction guide

## 1. Environments and workspace

The three files in `environments/` are original `pip freeze` snapshots, not universal installation recipes. Use compatible Python, CUDA and PyTorch versions; the shared evaluation used Ultralytics 8.4.174. FAT training uses the bundled upstream Ultralytics fork in a separate environment. Avoid mixing these environments. The original runs used an NVIDIA H100 NVL.

From the repository root, use `python stage_sources.py ~/fog_reproduction` to create an isolated workspace. The helper replaces the historical `/home/daljit` prefix only in staged copies; training snapshots remain unchanged. Do not run scripts against existing raw datasets or original experiment folders without checking their paths. Scripts create or overwrite derived labels and outputs. The overlap scripts require explicit consent before deleting an existing generated clean directory; never use that option on irreplaceable data. Use trusted locally generated geometry caches only.

The following example assumes `W=~/fog_reproduction`, with original training/evaluation environments activated as appropriate. For scripts that use `Path.home()` or `~`, use `HOME="$W"` with the correct environment's Python executable; install dependencies before changing HOME. Stage all datasets as described in DATASETS.md. Exact training and evaluation output paths are retained in the argument snapshots.

## 2. Dataset preparation and overlap

Use `convert_fd.py` and `make_fcs_betas.py` in the workspace after preparing the input data. `make_fcs_betas.py` expects fresh output folders and converted labels. `remap_labels.py` prepares the FAT source/validation class mapping; construct the expected image links and label folders first, matching the original FAT data layout. Build clear target links to the same 2,975 Cityscapes source training images without target labels. For FAT synthetic target, link the 2,975 dense FCS training images into `FA_Teather/datasets/Cityscapes/images/Foggy_train` and use paired dense validation images in `Foggy_val`.

`step4/overlap_decide.py` is the final cross-dataset and internal deduplication decision script. It imports `overlap_check.py` and `overlap_final.py`; run the final decision directly on the original raw pools, not on the output of the earlier experimental filtering scripts. Candidate retrieval uses ResNet-50 embeddings (top 5), perceptual hashes, same-name matches and SIFT/RANSAC. Use the released list to verify the filtered output. `make_urhi_2975.py` creates the two fixed-size target subsets and `make_fat_eval_sets.py` prepares the seven FAT evaluation configurations. Run them only after preparing all necessary raw/converted data and the FAT workspace.

## 3. Training

Supervised training: see all 24 `configs/supervised/*/args.yaml` snapshots for exact parameters, model and dataset paths. `train_run.py` is the common training entry point (run name, initial model, data YAML, batch, seed). Use COCO-pretrained YOLOv8s and RT-DETR-L, batch sizes 32 and 16 respectively, image size 640, 100 epochs, seeds 0–2. Seed-0 YOLOv8s source and dense-fog directories were named `source_only` and `oracle`; the dense-fog seed-0 data YAML differs in path from the later seed runs. Preserve the original data contents and use `last.pt`, not validation-selected weights.

For FAT, clone the upstream repository separately and check out `3fa69365311b131262a239b4ddb89c2933599cba`. Copy the staged `fat_overlay/` additions into that checkout. Obtain the released source checkpoint at `pretrained_weights/train_source_only_cityscapes/weights/best.pt` from the authors' authorized distribution. From the FAT directory, activate the FAT environment and run:

```bash
# Two original seed-0 runs used patience 50 and finished 100 epochs.
python fat_train.py data_syn.yaml fat_syn_s0 0
python fat_train.py data_urhi_clean.yaml fat_urhi_clean_s0 0
# Other ten final runs used patience 1000.
for c in clear syn urhi_clean urhi_full; do
  for s in 0 1 2; do
    if [ "$s" = 0 ] && { [ "$c" = syn ] || [ "$c" = urhi_clean ]; }; then continue; fi
    python fat_train_nostop.py data_${c}.yaml fat_${c}_s${s} "$s"
  done
done
```

Verify each `results.csv` has 100 epoch rows and use final `weights/last.pt`. FAT source uses the released single checkpoint. The two patience-50 runs were confirmed to have 101 CSV lines including the header, and final zero-based epoch index 99. Validation logging does not determine checkpoint selection in the reported experiments. See the 12 saved argument snapshots. No early-stopped runs are included.

## 4. Corrected evaluation pipeline

After all 37 checkpoints and seven evaluation datasets exist, activate the bench environment and run the following from `W/final` (set HOME to the isolated workspace as described above):

```bash
python dump_preds.py all          # supplies ground-truth arrays
python dump_val_preds.py          # validator predictions and primary mAP
python bootstrap.py 1000           # rescore validator predictions, not old predict arrays
python haze_stats.py
```

These commands write new tables into the workspace; do not overwrite the released results. Check logs for errors and confirm 259 model–dataset combinations before interpreting the results. The bootstrap uses common image-resampling weights per dataset and conditional seed-mean intervals. The original validator JSON predictions are regenerated from checkpoints; raw prediction archives were not supplied for this release.

For DCP, `dcp_build.py` prepares restored evaluation images. It uses a 15×15 dark-channel window, omega 0.95, minimum transmission 0.1, guided-filter **60×60 window** and epsilon 0.001. Use `eval_all.py NAME WEIGHTS dcp` with each of the six source-only checkpoints; the historical script writes a derived CSV to `uda-adverse-weather-survey/results/eval_table.csv` inside the workspace. The released DCP table contains 42 original evaluations. Do not combine the DCP estimates with the FAT bootstrap contrasts.

## 5. Figures

Main figures are editable Draw.io files in `figures/`. Open them in diagrams.net and export as vector graphics. Supplementary figures are produced from licensed images/checkpoints by `final/generate_fig_s1.py` through `generate_fig_s4.py`. Run in the bench environment after dataset preparation. S1 requires the exact matching record and images; S2 requires the correct historical seed-0 paths, for example:

```bash
python generate_fig_s2.py --seed 0 \
  --yolo-source "$W/runs_paper/source_only/weights/last.pt" \
  --yolo-fog "$W/runs_paper/oracle/weights/last.pt" \
  --rtdetr-source "$W/runs_paper/rtdetr_source/weights/last.pt" \
  --rtdetr-fog "$W/runs_paper/rtdetr_fog_b002/weights/last.pt"
```

Use `--help` for other explicit path overrides. Figure exports are not bundled because their source images have separate redistribution terms. Keep the final figure-generation CSV/JSON records with the manuscript's local submission archive.

## 6. Verification limits

Run `verify_release.py` in the release root for the table consistency check. This check does not independently reproduce the bootstrap confidence intervals, model training or image matching. Exact upstream source checkpoint files, original converted data, full GPU prediction archives and some original dataset-conversion code are not included. The captured environments and historical configs document the original runs; reproducibility depends on obtaining those prerequisites. No new experiments were run to prepare this release.
