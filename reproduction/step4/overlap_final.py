import os, sys, csv, shutil
from pathlib import Path
from multiprocessing import Pool
import numpy as np, cv2, torch, torchvision
import torchvision.transforms as T
from overlap_check import hashes, popcount, fit, URHI, RTTS, REP, OUT, EXT

MIN_IN = int(sys.argv[1]) if len(sys.argv) > 1 else 25      # min RANSAC inliers
MIN_SP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25  # min image area covered by inliers
TOPK = 5
LABELLED = {  # visual labels from geometry_new_finds.jpg, 5 Dec (1 = same photo, 0 = different)
    ("SJZ_Baidu_289", "SJZ_Baidu_011"): 1, ("XR_Baidu_389", "HEB_Baidu_885"): 1,
    ("BJ_Bing_723", "BJ_Bing_145"): 1, ("TJ_Baidu_341", "TJ_Baidu_232"): 1,
    ("BD_Google_019", "NY_Baidu_1051"): 1,
    ("QD_Bing_761", "SGP_Bing_072"): 0, ("SGP_Google_238", "HEB_Bing_217"): 0,
    ("YT_Bing_346", "GSGL_Baidu_335"): 0, ("LZ_Bing_166", "HazeDr_Google_838"): 0,
    ("SH_Google_277", "XR_Baidu_015"): 0, ("YT_Bing_274", "YSM_Google_146"): 0,
}

def embed(paths, model, dev):
    tf = T.Compose([T.ToPILImage(), T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    for i in range(0, len(paths), 64):
        x = torch.stack([tf(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)) for p in paths[i:i + 64]]).to(dev)
        with torch.no_grad():
            out.append(torch.nn.functional.normalize(model(x), dim=1).cpu())
    return torch.cat(out)

def small(p, side=640):
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    s = side / max(im.shape)
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im

def geometry(pair):
    cv2.setNumThreads(1)
    A, B = small(pair[0]), small(pair[1])
    sift = cv2.SIFT_create(nfeatures=1500)
    ka, da = sift.detectAndCompute(A, None)
    kb, db = sift.detectAndCompute(B, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0, 0.0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8:
        return 0, 0.0
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    M, mask = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if mask is None:
        return 0, 0.0
    k = mask.ravel().astype(bool)
    n = int(k.sum())
    if n < 3:
        return n, 0.0
    frac = lambda pts, im: cv2.contourArea(cv2.convexHull(pts[k].reshape(-1, 1, 2))) / (im.shape[0] * im.shape[1])
    return n, round(float(max(frac(pa, A), frac(pb, B))), 3)

def sheet(rows, path):
    tiles = []
    for a, b, label in rows:
        t = np.hstack([fit(cv2.imread(a)), np.full((200, 10, 3), 255, np.uint8), fit(cv2.imread(b))])
        t = cv2.copyMakeBorder(t, 30, 10, 5, 5, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        tiles.append(t)
    if tiles:
        w = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        cv2.imwrite(str(path), np.vstack(tiles))

def main():
    u_files = sorted(p for p in URHI.iterdir() if p.suffix.lower() in EXT)
    r_files = sorted(p for p in RTTS.iterdir() if p.suffix.lower() in EXT)
    with Pool(16) as pool:
        U = [x for x in pool.map(hashes, u_files, chunksize=32) if x[5]]
        R = [x for x in pool.map(hashes, r_files, chunksize=32) if x[5]]
    u, r = [x[0] for x in U], [x[0] for x in R]
    uph = np.array([x[1] for x in U], dtype=np.uint64)
    rph = np.array([x[1] for x in R], dtype=np.uint64)
    P = popcount(uph[:, None] ^ rph[None, :])
    pmin, pj = P.min(1), P.argmin(1)
    ustem, rstem = [Path(x).stem for x in u], [Path(x).stem for x in r]
    uidx = {s: i for i, s in enumerate(ustem)}
    rname = {s: k for k, s in enumerate(rstem)}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
    model.fc = torch.nn.Identity()
    model = model.eval().to(dev)
    print("embedding images ...", flush=True)
    top = (embed(u, model, dev) @ embed(r, model, dev).T).topk(TOPK, dim=1).indices.numpy()

    cand = [(i, int(j)) for i in range(len(u)) for j in top[i]]
    pos = [(i, rname[s]) for i, s in enumerate(ustem) if s in rname and P[i, rname[s]] > 8]
    rng = np.random.default_rng(0)
    neg = [(int(i), int(j)) for i, j in zip(rng.integers(0, len(u), 300), rng.integers(0, len(r), 300))]
    lab = [((uidx[a], rname[b]), y) for (a, b), y in LABELLED.items() if a in uidx and b in rname]
    pairs = sorted(set(cand) | set(pos) | set(neg) | {p for p, _ in lab})
    print(f"geometric check on {len(pairs)} pairs ...", flush=True)
    with Pool(16) as pool:
        G = dict(zip(pairs, pool.map(geometry, [(u[i], r[j]) for i, j in pairs], chunksize=16)))
    ok = lambda p: G[p][0] >= MIN_IN and G[p][1] >= MIN_SP

    q = [0, 5, 25, 50, 75, 95, 100]
    print(f"\nCALIBRATION  (rule: inliers >= {MIN_IN} AND coverage >= {MIN_SP})")
    for name, S in [("known crop duplicates", pos), ("random different pairs", neg)]:
        inl = np.array([G[p][0] for p in S]); cov = np.array([G[p][1] for p in S])
        print(f"  {name} (n={len(S)}): inliers {np.percentile(inl, q).astype(int).tolist()}")
        print(f"  {' ' * len(name)}          coverage {np.round(np.percentile(cov, q), 2).tolist()}")
        print(f"  {' ' * len(name)}          passing the rule: {sum(ok(p) for p in S)}/{len(S)}")
    print("  your visually labelled pairs:")
    for p, y in lab:
        print(f"     {'SAME' if y else 'DIFF'}  {ustem[p[0]]:16s} {rstem[p[1]]:20s} inliers {G[p][0]:4d}  "
              f"coverage {G[p][1]:.2f}  -> rule says {'SAME' if ok(p) else 'DIFF'}")

    geo_f = np.zeros(len(u), bool); gbest = {}
    for i in range(len(u)):
        js = [int(j) for j in top[i]]
        passing = [j for j in js if ok((i, j))]
        geo_f[i] = bool(passing)
        gbest[i] = max(passing or js, key=lambda j: G[(i, j)][0])
    hash_f = pmin <= 8
    name_f = np.array([s in rname for s in ustem])
    dup = hash_f | name_f | geo_f

    W = popcount(uph[:, None] ^ uph[None, :]); np.fill_diagonal(W, 64)
    drop = set()
    for i in range(len(u)):
        if i not in drop:
            drop |= {int(j) for j in np.where(W[i] <= 4)[0] if j > i}

    matched = set()
    for i in range(len(u)):
        if hash_f[i]: matched.add(int(pj[i]))
        if name_f[i]: matched.add(rname[ustem[i]])
        if geo_f[i]: matched.add(gbest[i])

    print(f"\nRESULTS (URHI = {len(u)} images, RTTS = {len(r)} images)")
    print(f"  fingerprint (pHash <= 8):  {int(hash_f.sum())}")
    print(f"  same file name:            {int(name_f.sum())}")
    print(f"  geometry rule:             {int(geo_f.sum())}")
    print(f"  geometry only (missed by fingerprint and name): {int((geo_f & ~hash_f & ~name_f).sum())}")
    print(f"  URHI images duplicating RTTS (any rule): {int(dup.sum())} ({100 * dup.mean():.1f}%)")
    print(f"  RTTS test images that also appear in URHI: {len(matched)} of {len(r)} ({100 * len(matched) / len(r):.1f}%)")
    print(f"  URHI internal duplicates dropped: {len(drop)}")

    with open(REP / "urhi_duplicates_final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["urhi", "pHash_min", "pHash_rtts", "same_name", "geo_rtts", "inliers", "coverage", "duplicate"])
        for i in range(len(u)):
            g = G[(i, gbest[i])]
            w.writerow([Path(u[i]).name, int(pmin[i]), Path(r[pj[i]]).name, bool(name_f[i]),
                        Path(r[gbest[i]]).name, g[0], g[1], bool(dup[i])])

    only = list(np.where(geo_f & ~hash_f & ~name_f)[0])
    pick = rng.choice(only, size=min(12, len(only)), replace=False) if only else []
    sheet([(u[i], r[gbest[i]], f"NEW {ustem[i]} | {rstem[gbest[i]]} | in {G[(i, gbest[i])][0]} cov {G[(i, gbest[i])][1]:.2f}")
           for i in pick], REP / "final_new_finds.jpg")
    rej = [p for p in cand if G[p][0] >= MIN_IN and G[p][1] < MIN_SP]
    pick = rng.choice(len(rej), size=min(8, len(rej)), replace=False) if rej else []
    sheet([(u[rej[k][0]], r[rej[k][1]], f"REJECTED {ustem[rej[k][0]]} | {rstem[rej[k][1]]} | in {G[rej[k]][0]} cov {G[rej[k]][1]:.2f}")
           for k in pick], REP / "final_rejected_low_coverage.jpg")
    print(f"  pairs rejected only because of low coverage: {len(rej)}")

    if OUT.exists():
        if os.environ.get("FOG_ALLOW_REPLACE_CLEAN") != "1":
            raise RuntimeError(f"Refusing to replace {OUT}; use a fresh workspace or explicitly set FOG_ALLOW_REPLACE_CLEAN=1 for generated output only.")
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    kept = 0
    for i in range(len(u)):
        if not dup[i] and i not in drop:
            os.link(u[i], OUT / Path(u[i]).name)
            kept += 1
    print(f"\nclean URHI images written to {OUT}: {kept}")

if __name__ == "__main__":
    main()
