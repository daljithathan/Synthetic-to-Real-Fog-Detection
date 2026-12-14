import os, csv, zipfile
from pathlib import Path
from multiprocessing import Pool
import numpy as np, cv2

D = Path.home() / "datasets"
ZIP = D / "urhi_raw/UnannotatedHazyImages.zip"
URHI = D / "urhi_raw/UnannotatedHazyImages"
RTTS = D / "rtts_raw/rtts/JPEGImages"
OUT = D / "urhi_clean/images/train"
REP = Path.home() / "step4"
EXT = (".jpg", ".jpeg", ".png")

def hashes(p):
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return str(p), 0, 0, 0, 0, False
    h, w = im.shape
    a = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(a)[:8, :8].flatten()
    ph = int(np.packbits(d > np.median(d)).view(">u8")[0])
    b = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    dh = int(np.packbits((b[:, 1:] > b[:, :-1]).flatten()).view(">u8")[0])
    return str(p), ph, dh, w, h, True

def popcount(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)

def fit(im, h=200):
    return cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))

def main():
    if not URHI.exists():
        zipfile.ZipFile(ZIP).extractall(D / "urhi_raw")
    u_files = sorted(p for p in URHI.iterdir() if p.suffix.lower() in EXT)
    r_files = sorted(p for p in RTTS.iterdir() if p.suffix.lower() in EXT)
    with Pool(16) as pool:
        U = pool.map(hashes, u_files, chunksize=32)
        R = pool.map(hashes, r_files, chunksize=32)

    print(f"URHI files: {len(U)}  unreadable: {[Path(x[0]).name for x in U if not x[5]]}")
    print(f"RTTS files: {len(R)}  unreadable: {[Path(x[0]).name for x in R if not x[5]]}")
    U = [x for x in U if x[5]]
    R = [x for x in R if x[5]]
    print(f"median size  URHI {np.median([x[3] for x in U]):.0f}x{np.median([x[4] for x in U]):.0f}"
          f"   RTTS {np.median([x[3] for x in R]):.0f}x{np.median([x[4] for x in R]):.0f}")

    us = {Path(x[0]).stem for x in U}
    rs = {Path(x[0]).stem for x in R}
    common = sorted(us & rs)
    print(f"same file names in URHI and RTTS: {len(common)}  e.g. {common[:8]}")

    uph = np.array([x[1] for x in U], dtype=np.uint64); udh = np.array([x[2] for x in U], dtype=np.uint64)
    rph = np.array([x[1] for x in R], dtype=np.uint64); rdh = np.array([x[2] for x in R], dtype=np.uint64)
    P = popcount(uph[:, None] ^ rph[None, :]); Q = popcount(udh[:, None] ^ rdh[None, :])
    pmin, pj, qmin = P.min(1), P.argmin(1), Q.min(1)

    print("URHI images by smallest pHash distance to any RTTS image (0 = identical):")
    for lo, hi in [(0, 0), (1, 4), (5, 8), (9, 12), (13, 16), (17, 64)]:
        print(f"   {lo:2d}-{hi:2d}: {int(((pmin >= lo) & (pmin <= hi)).sum())}")
    flag = (pmin <= 8) | (qmin <= 4)
    print(f"flagged as possible RTTS duplicates (pHash<=8 or dHash<=4): {int(flag.sum())}")

    W = popcount(uph[:, None] ^ uph[None, :]); np.fill_diagonal(W, 64)
    drop = set()
    for i in range(len(U)):
        if i in drop:
            continue
        for j in np.where(W[i] <= 4)[0]:
            if j > i:
                drop.add(int(j))
    print(f"URHI near-duplicates of other URHI images (dropped): {len(drop)}")

    with open(REP / "urhi_rtts_flagged.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["urhi", "closest_rtts", "pHash_dist", "dHash_min"])
        for i in np.where(flag)[0]:
            w.writerow([Path(U[i][0]).name, Path(R[pj[i]][0]).name, int(pmin[i]), int(qmin[i])])

    tiles = []
    for i in np.argsort(pmin, kind="stable")[:24]:
        a, b = fit(cv2.imread(U[i][0])), fit(cv2.imread(R[pj[i]][0]))
        t = np.hstack([a, np.full((200, 10, 3), 255, np.uint8), b])
        t = cv2.copyMakeBorder(t, 30, 10, 5, 5, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, f"URHI {Path(U[i][0]).stem} | RTTS {Path(R[pj[i]][0]).stem} | dist {int(pmin[i])}",
                    (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        tiles.append(t)
    wmax = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, wmax - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    cv2.imwrite(str(REP / "overlap_pairs.jpg"), np.vstack(tiles))

    OUT.mkdir(parents=True, exist_ok=True)
    kept = 0
    for i, x in enumerate(U):
        if flag[i] or i in drop:
            continue
        dst = OUT / Path(x[0]).name
        if not dst.exists():
            os.link(x[0], dst)
        kept += 1
    print(f"clean URHI images written to {OUT}: {kept}")

if __name__ == "__main__":
    main()
