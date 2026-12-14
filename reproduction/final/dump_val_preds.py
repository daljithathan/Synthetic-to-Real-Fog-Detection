import json, csv
from pathlib import Path
import numpy as np
from common import OUT, FA, SETS, fat_models, our_models
from diag_val import OUR_YAML

def dedupe_gt(gt, gi):
    if len(gt) == 0:
        return gt, gi
    key = np.concatenate([gi[:, None].astype(np.float64), gt.astype(np.float64)], 1)
    _, first = np.unique(key, axis=0, return_index=True)
    keep = np.sort(first)
    return gt[keep], gi[keep]

def main():
    from ultralytics import YOLO, RTDETR
    models = {**fat_models(), **our_models()}
    outd = OUT / "preds_val"
    outd.mkdir(exist_ok=True)
    csvp = OUT / "tables/val_all.csv"
    done = set()
    if csvp.exists():
        done = {(r[0], r[3]) for r in csv.reader(open(csvp)) if r and r[0] != "tag"}
    fresh = not csvp.exists()
    fh = open(csvp, "a", newline="")
    wr = csv.writer(fh)
    if fresh:
        wr.writerow(["tag", "cond", "seed", "set", "map50"])
    for tag, (cond, seed, w) in models.items():
        M = RTDETR if cond.startswith("rtdetr") else YOLO
        for s in SETS:
            out = outd / f"{tag}__{s}.npz"
            if out.exists() and (tag, s) in done:
                continue
            try:
                with np.load(OUT / "preds" / f"{tag}__{s}.npz") as old:
                    files, names = old["files"], str(old["names"])
                    gt, gi = dedupe_gt(old["gt"], old["gt_img"])
                    n_img = int(old["n_img"])
                idx = {}
                for i, fn in enumerate(files):
                    st = Path(str(fn)).stem
                    if st in idx:
                        raise RuntimeError("duplicate image stems")
                    idx[st] = i
                data = str(FA / f"datasets/eval/{s}.yaml") if cond.startswith("fat") else OUR_YAML[s]
                r = M(str(w)).val(data=data, imgsz=640, batch=32, split="val", plots=False, verbose=False,
                                  save_json=True, project=str(OUT / "val_runs2"), name=f"{tag}_{s}", exist_ok=True)
                jp = Path(r.save_dir) / "predictions.json"
                J = json.load(open(jp))
                A = np.zeros((len(J), 7))
                for k, d in enumerate(J):
                    x, y, bw, bh = d["bbox"]
                    A[k] = (idx[str(d["image_id"])], x, y, x + bw, y + bh, d["score"], d["category_id"] - 1)
                A = A[np.argsort(A[:, 0], kind="stable")]
                np.savez_compressed(out, pred=A[:, 1:7].astype(np.float32), pred_img=A[:, 0].astype(np.int32),
                                    gt=gt.astype(np.float32), gt_img=gi.astype(np.int32), n_img=n_img,
                                    files=files, names=names)
                wr.writerow([tag, cond, seed, s, f"{r.box.map50 * 100:.2f}"])
                fh.flush()
                jp.unlink()
                print(f"DUMPED {tag} {s} dets {len(J)} val {r.box.map50 * 100:.2f}", flush=True)
            except Exception as e:
                print(f"DUMP_ERROR {tag} {s} {type(e).__name__}: {str(e)[:150]}", flush=True)
    print("DUMP DONE", flush=True)

if __name__ == "__main__":
    main()
