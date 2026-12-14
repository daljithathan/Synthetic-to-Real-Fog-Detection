import csv
import numpy as np, cv2
from multiprocessing import Pool
from pathlib import Path
from common import OUT, D, OUR_SETS, list_images

SRC = {k: OUR_SETS[k] for k in ["CS_clear", "FCS_0.005", "FCS_0.01", "FCS_0.02", "FD_all", "RTTS"]}
SRC["URHI_full"] = [D / "urhi_raw/UnannotatedHazyImages"]
SRC["URHI_clean"] = [D / "urhi_clean/images/train"]
COLS = ["t_mean", "t_p10", "t_median", "A_mean", "A_spread", "A_red_minus_blue",
        "lum_mean", "rms_contrast", "saturation", "laplacian_var", "dark_mean"]
K = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))

def stats(p):
    cv2.setNumThreads(1)
    im = cv2.imread(p)
    if im is None:
        return None
    h, w = im.shape[:2]
    s = 640 / max(h, w)
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    I = im.astype(np.float32) / 255.0
    dark = cv2.erode(I.min(2), K)
    n = max(1, int(dark.size * 0.001))
    top = np.argpartition(dark.ravel(), -n)[-n:]
    A = I.reshape(-1, 3)[top].mean(0)
    t = np.clip(1 - 0.95 * cv2.erode((I / np.maximum(A, 1e-3)).min(2), K), 0, 1)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    sat = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32) / 255.0
    return [Path(p).name, w, h, t.mean(), np.percentile(t, 10), np.median(t), A.mean(),
            A.max() - A.min(), A[2] - A[0], g.mean(), g.std(), sat.mean(),
            cv2.Laplacian(g, cv2.CV_32F).var(), dark.mean()]

def main():
    rows = []
    with Pool(32) as pool:
        for name, dirs in SRC.items():
            files = list_images(dirs)
            for r in pool.map(stats, files, chunksize=16):
                if r:
                    rows.append([name] + r)
            print(f"{name}: {len(files)} images", flush=True)
    with open(OUT / "tables/haze_per_image.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["dataset", "file", "width", "height"] + COLS)
        for r in rows:
            wr.writerow(r[:4] + [f"{float(v):.4f}" for v in r[4:]])
    with open(OUT / "tables/haze_summary.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["dataset", "stat", "median", "p25", "p75"])
        for name in SRC:
            X = np.array([[float(v) for v in r[4:]] for r in rows if r[0] == name])
            if not len(X):
                continue
            for j, c in enumerate(COLS):
                wr.writerow([name, c] + [f"{v:.3f}" for v in np.percentile(X[:, j], [50, 25, 75])])
    print("HAZE DONE")

if __name__ == "__main__":
    main()
