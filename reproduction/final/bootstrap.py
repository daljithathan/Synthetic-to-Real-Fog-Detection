import sys, csv, json, zlib
from pathlib import Path
import numpy as np
from common import OUT, SETS, fat_models, our_models

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
X = np.linspace(0, 1, 101)
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
BINS = [("small", 0, 32), ("medium", 32, 96), ("large", 96, 1e9)]
PAIRS = [("fat_syn", "fat_src"), ("fat_urhi_clean", "fat_src"), ("fat_urhi_full", "fat_src"),
         ("fat_clear", "fat_src"), ("fat_syn", "fat_clear"), ("fat_urhi_clean", "fat_syn"),
         ("fat_urhi_full", "fat_urhi_clean")]
for d in ["yolov8s", "rtdetr"]:
    for c in ["fog_b002", "fog_all", "mix_all"]:
        PAIRS.append((f"{d}_{c}", f"{d}_source"))

def box_iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    aa = (a[:, 2:] - a[:, :2]).prod(1)
    bb = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)

def match(pred, gt, thr=0.5):
    tp = np.zeros(len(pred), bool)
    gm = np.zeros(len(gt), bool)
    if len(pred) and len(gt):
        iou = box_iou(gt[:, 1:5], pred[:, :4]) * (gt[:, 0:1] == pred[None, :, 5])
        i, j = np.nonzero(iou >= thr)
        if len(i):
            mt = np.stack([i, j, iou[i, j]], 1)
            mt = mt[mt[:, 2].argsort()[::-1]]
            mt = mt[np.unique(mt[:, 1], return_index=True)[1]]
            mt = mt[np.unique(mt[:, 0], return_index=True)[1]]
            tp[mt[:, 1].astype(int)] = True
            gm[mt[:, 0].astype(int)] = True
    return tp, gm

def ap(rec, prec):
    # same as ultralytics.utils.metrics.compute_ap (current): precision at first detection
    # reaching each of 101 recall thresholds, zero past max recall
    mpre = np.concatenate(([1.0], prec, [0.0], [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    return float(mpre[1 + np.searchsorted(rec, X)].mean())

class Scorer:
    def __init__(self, z):
        pred, pimg, gt, gimg = z["pred"], z["pred_img"], z["gt"], z["gt_img"]
        self.n = int(z["n_img"])
        ps = np.searchsorted(pimg, np.arange(self.n + 1))
        gs = np.searchsorted(gimg, np.arange(self.n + 1))
        tp = np.zeros(len(pred), bool)
        self.g25 = np.zeros(len(gt), bool)
        self.img_ngt = np.diff(gs)
        self.img_hit = np.zeros(self.n, int)
        self.img_npred = np.zeros(self.n, int)
        for i in range(self.n):
            p, g = pred[ps[i]:ps[i + 1]], gt[gs[i]:gs[i + 1]]
            tp[ps[i]:ps[i + 1]], _ = match(p, g)
            keep = p[:, 4] >= 0.25
            _, gm = match(p[keep], g)
            self.g25[gs[i]:gs[i + 1]] = gm
            self.img_hit[i], self.img_npred[i] = gm.sum(), keep.sum()
        o = np.argsort(-pred[:, 4], kind="stable")
        self.pimg, self.pcls, self.ptp = pimg[o], pred[o, 5].astype(int), tp[o]
        self.gimg, self.gcls = gimg, gt[:, 0].astype(int)
        self.classes = np.unique(self.gcls)
        self.cidx = {c: np.nonzero(self.pcls == c)[0] for c in self.classes}
        self.gsize = np.sqrt(np.clip((gt[:, 3] - gt[:, 1]) * (gt[:, 4] - gt[:, 2]), 0, None))
        self.mc = int(max(self.gcls.max(initial=0), self.pcls.max(initial=0))) + 1

    def score(self, w):
        pw = w[self.pimg]
        nl = np.bincount(self.gcls, weights=w[self.gimg], minlength=self.mc)
        aps = []
        for c in self.classes:
            if nl[c] <= 0:
                aps.append(np.nan); continue
            idx = self.cidx[c]
            if len(idx) == 0:
                aps.append(0.0); continue
            t, ww = self.ptp[idx], pw[idx]
            tpc, fpc = np.cumsum(ww * t), np.cumsum(ww * ~t)
            aps.append(ap(tpc / (nl[c] + 1e-16), tpc / (tpc + fpc + 1e-16)))
        return float(np.nanmean(aps)) * 100, aps

def weights(s, n):
    rng = np.random.default_rng(zlib.crc32(f"{s}_{n}".encode()))
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float64)

def wcsv(name, head, rows):
    with open(OUT / "tables" / name, "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)

def main():
    models = {**fat_models(), **our_models()}
    (OUT / "boot").mkdir(exist_ok=True)
    Wc, boots, pts = {}, {}, {}
    r_pt, r_cls, r_size = [], [], []
    per_img = {"RTTS": [], "FD_all": []}
    for f in sorted((OUT / "preds_val").glob("*.npz")):
        tag, s = f.stem.split("__")
        if tag not in models:
            continue
        cond, seed, _ = models[tag]
        try:
            z = np.load(f)
            sc = Scorer(z)
            names = {int(k): v for k, v in json.loads(str(z["names"])).items()}
            pt, aps = sc.score(np.ones(sc.n))
            if (s, sc.n) not in Wc:
                Wc[(s, sc.n)] = weights(s, sc.n)
            bs = np.array([sc.score(w)[0] for w in Wc[(s, sc.n)]])
        except Exception as e:
            print(f"BOOT_ERROR {tag} {s} {type(e).__name__}: {str(e)[:150]}", flush=True)
            continue
        np.save(OUT / "boot" / f"{tag}__{s}.npy", bs)
        boots[(tag, s)], pts[(tag, s)] = bs, pt
        r_pt.append([tag, cond, seed, s, sc.n, f"{pt:.2f}"])
        for c, a in zip(sc.classes, aps):
            r_cls.append([tag, cond, seed, s, names.get(int(c), str(c)), f"{a * 100:.2f}"])
        for b, lo, hi in BINS:
            m = (sc.gsize >= lo) & (sc.gsize < hi)
            r_size.append([tag, cond, seed, s, b, int(m.sum()), f"{100 * sc.g25[m].mean():.2f}" if m.any() else ""])
        if s in per_img:
            for i in range(sc.n):
                per_img[s].append([tag, Path(str(z["files"][i])).name, sc.img_ngt[i], sc.img_hit[i], sc.img_npred[i]])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{tag:26s} {s:10s} mAP50 {pt:5.1f}  CI {lo:5.1f}-{hi:5.1f}", flush=True)
    wcsv("point_map.csv", ["tag", "cond", "seed", "set", "n_img", "map50"], r_pt)
    wcsv("per_class.csv", ["tag", "cond", "seed", "set", "class", "ap50"], r_cls)
    wcsv("size_recall.csv", ["tag", "cond", "seed", "set", "size", "n_gt", "recall_conf025"], r_size)
    for s, rows in per_img.items():
        wcsv(f"per_image_{s}.csv", ["tag", "file", "n_gt", "n_found_conf025", "n_pred_conf025"], rows)
    groups = {}
    for (tag, s), bs in boots.items():
        groups.setdefault((models[tag][0], s), []).append((models[tag][1], tag, bs))
    cm, r_ci = {}, []
    for (cond, s), lst in sorted(groups.items()):
        p = [pts[(t, s)] for _, t, _ in lst]
        mb = np.mean([b for _, _, b in lst], 0)
        cm[(cond, s)] = (float(np.mean(p)), mb)
        lo, hi = np.percentile(mb, [2.5, 97.5])
        sd = f"{np.std(p, ddof=1):.2f}" if len(p) > 1 else ""
        r_ci.append([cond, s, len(p), f"{np.mean(p):.2f}", sd, f"{lo:.2f}", f"{hi:.2f}"])
    wcsv("ci_conditions.csv", ["cond", "set", "n_seeds", "map50_mean", "seed_sd", "ci_lo", "ci_hi"], r_ci)
    r_pair = []
    for a, b in PAIRS:
        for s in SETS:
            if (a, s) in cm and (b, s) in cm and cm[(a, s)][1].shape == cm[(b, s)][1].shape:
                d = cm[(a, s)][1] - cm[(b, s)][1]
                lo, hi = np.percentile(d, [2.5, 97.5])
                r_pair.append([a, b, s, f"{cm[(a, s)][0] - cm[(b, s)][0]:.2f}", f"{lo:.2f}", f"{hi:.2f}", lo > 0 or hi < 0])
    wcsv("pairs.csv", ["A", "B", "set", "diff", "ci_lo", "ci_hi", "excludes_0"], r_pair)
    print("BOOT DONE")

if __name__ == "__main__":
    main()
