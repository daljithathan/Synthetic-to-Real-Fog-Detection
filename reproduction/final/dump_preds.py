import os, sys, json
import numpy as np
from common import OUT, SETS, fat_models, our_models, list_images, set_dirs, load

def gt_for(img, h, w):
    i = img.rfind("/images/")
    lab = os.path.splitext(img[:i] + "/labels/" + img[i + 8:])[0] + ".txt"
    out = []
    if os.path.exists(lab):
        for ln in open(lab).read().splitlines():
            p = ln.split()
            if len(p) == 5:
                c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
                out.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out

def cat(L, shape):
    return np.concatenate(L) if L else np.zeros(shape)

def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    models = fat_models() if which == "fat" else {**fat_models(), **our_models()}
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    for tag, (cond, seed, w) in models.items():
        model = None
        for s in SETS:
            f = OUT / "preds" / f"{tag}__{s}.npz"
            if f.exists():
                continue
            try:
                files = list_images(set_dirs(cond, s))
                if model is None:
                    model = load(cond, w)
                P, PI, G, GI = [], [], [], []
                for k in range(0, len(files), 32):
                    res = model.predict(files[k:k + 32], imgsz=640, conf=0.001, iou=0.7, max_det=300, verbose=False)
                    for j, r in enumerate(res):
                        i = k + j
                        b = r.boxes
                        if len(b):
                            P.append(np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                                     b.cls.cpu().numpy()[:, None]], 1))
                            PI.append(np.full(len(b), i))
                        h, ww = r.orig_shape
                        g = gt_for(files[i], h, ww)
                        if g:
                            G.append(np.array(g)); GI.append(np.full(len(g), i))
                np.savez_compressed(f, pred=cat(P, (0, 6)).astype(np.float32), pred_img=cat(PI, (0,)).astype(np.int32),
                                    gt=cat(G, (0, 5)).astype(np.float32), gt_img=cat(GI, (0,)).astype(np.int32),
                                    n_img=len(files), files=np.array(files),
                                    names=json.dumps({int(k): v for k, v in model.names.items()}))
                print(f"PRED {tag} {s} images {len(files)}", flush=True)
            except Exception as e:
                print(f"PRED_ERROR {tag} {s} {type(e).__name__}: {str(e)[:150]}", flush=True)
    print("PREDS DONE")

if __name__ == "__main__":
    main()
