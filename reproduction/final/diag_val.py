import csv, json
from pathlib import Path
import numpy as np
from common import OUT, FA, fat_models, our_models
from bootstrap import Scorer

H = Path.home()
OUR_YAML = {
    "CS_clear": f"{H}/datasets/cityscapes_yolo/cityscapes_yolo/dataset.yaml",
    "FCS_0.005": f"{H}/datasets/fcs_b0.005/data.yaml",
    "FCS_0.01": f"{H}/datasets/fcs_b0.01/data.yaml",
    "FCS_0.02": f"{H}/datasets/fcs_b0.02/data.yaml",
    "FD_test": f"{H}/datasets/fd_yolo/fd_test.yaml",
    "FD_all": f"{H}/datasets/fd_yolo/fd_all.yaml",
    "RTTS": f"{H}/datasets/rtts_yolo/rtts.yaml"}
CASES = [("yolov8s_source_s0", "CS_clear"), ("yolov8s_source_s0", "FCS_0.02"), ("yolov8s_source_s0", "RTTS"),
         ("yolov8s_source_s1", "FCS_0.02"), ("fat_src", "RTTS"), ("fat_src", "FD_all"),
         ("fat_syn_s0", "RTTS"), ("rtdetr_source_s0", "FCS_0.02")]

def val_one(tag, cond, w, s):
    from ultralytics import YOLO, RTDETR
    M = RTDETR if cond.startswith("rtdetr") else YOLO
    data = str(FA / f"datasets/eval/{s}.yaml") if cond.startswith("fat") else OUR_YAML[s]
    r = M(str(w)).val(data=data, imgsz=640, batch=32, split="val", plots=False, verbose=False,
                      save_json=True, project=str(OUT / "diag_runs"), name=f"{tag}_{s}", exist_ok=True)
    return r.box.map50 * 100, Path(r.save_dir) / "predictions.json"

def scorer_on_json(tag, s, jpath):
    z = np.load(OUT / "preds" / f"{tag}__{s}.npz")
    idx, dup = {}, 0
    for i, f in enumerate(z["files"]):
        st = Path(str(f)).stem
        dup += st in idx
        idx[st] = i
    J = json.load(open(jpath))
    rows, miss = [], 0
    for d in J:
        i = idx.get(str(d["image_id"]))
        if i is None:
            miss += 1
            continue
        x, y, w, h = d["bbox"]
        rows.append((i, x, y, x + w, y + h, d["score"], d["category_id"] - 1))
    A = np.array(rows, dtype=np.float64)
    A = A[np.argsort(A[:, 0], kind="stable")]
    zz = dict(pred=A[:, 1:7].astype(np.float32), pred_img=A[:, 0].astype(np.int32),
              gt=z["gt"], gt_img=z["gt_img"], n_img=z["n_img"])
    m = Scorer(zz).score(np.ones(int(z["n_img"])))[0]
    return m, len(J), miss, dup, int(z["n_img"]), len(set(A[:, 0])), int(A[:, 6].min()), int(A[:, 6].max())

def main():
    models = {**fat_models(), **our_models()}
    old = {(r[0], r[3]): float(r[5]) for r in csv.reader(open(OUT / "tables/point_map.csv")) if r[0] != "tag"}
    print("tag, set | validator | scorer-on-validator-json | existing bootstrap point")
    for tag, s in CASES:
        cond, seed, w = models[tag]
        v, jp = val_one(tag, cond, w, s)
        m, nj, miss, dup, n, nimg, c0, c1 = scorer_on_json(tag, s, jp)
        print(f"RESULT {tag:20s} {s:10s} val {v:6.2f} | json-scorer {m:6.2f} | old-boot {old.get((tag, s), float('nan')):6.2f}"
              f" | json_dets {nj} unmatched {miss} dup_stems {dup} n_img {n} imgs_in_json {nimg} cls {c0}-{c1}", flush=True)

if __name__ == "__main__":
    main()
