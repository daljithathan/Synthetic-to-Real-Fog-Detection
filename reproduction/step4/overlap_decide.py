import os, csv, shutil, pickle
from pathlib import Path
from multiprocessing import Pool
import numpy as np, torch, torchvision
from overlap_check import hashes, popcount, URHI, RTTS, REP, OUT, EXT
from overlap_final import embed, geometry, sheet, LABELLED, TOPK

STRICT_IN, LOOSE_IN = 150, 25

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
    pos = [(i, rname[s]) for i, s in enumerate(ustem) if s in rname and P[i, rname[s]] > 8]
    lab = [((uidx[a], rname[b]), y) for (a, b), y in LABELLED.items() if a in uidx and b in rname]

    cache = REP / "geometry_cache.pkl"
    if cache.exists():
        top, G = pickle.load(open(cache, "rb"))
        print("loaded cached geometry results")
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        model.fc = torch.nn.Identity()
        model = model.eval().to(dev)
        print("embedding images ...", flush=True)
        top = (embed(u, model, dev) @ embed(r, model, dev).T).topk(TOPK, dim=1).indices.numpy()
        pairs = sorted({(i, int(j)) for i in range(len(u)) for j in top[i]} | set(pos) | {p for p, _ in lab})
        print(f"geometric check on {len(pairs)} pairs ...", flush=True)
        with Pool(16) as pool:
            G = dict(zip(pairs, pool.map(geometry, [(u[i], r[j]) for i, j in pairs], chunksize=16)))
        pickle.dump((top, G), open(cache, "wb"))

    gj = [max((int(j) for j in top[i]), key=lambda j: G[(i, j)][0]) for i in range(len(u))]
    inl = np.array([G[(i, gj[i])][0] for i in range(len(u))])
    name_f = np.array([s in rname for s in ustem])
    strict = (pmin <= 4) | name_f | (inl >= STRICT_IN)
    loose = (pmin <= 8) | name_f | (inl >= LOOSE_IN)

    pv = np.array([G[p][0] for p in pos])
    print(f"\nknown crop duplicates (same name, fingerprint > 8): {len(pos)}; "
          f"with >= {STRICT_IN} matches: {int((pv >= STRICT_IN).sum())}, with >= {LOOSE_IN}: {int((pv >= LOOSE_IN).sum())}")
    print("your visually labelled pairs:")
    for p, y in lab:
        print(f"   {'SAME' if y else 'DIFF'}  {ustem[p[0]]:16s} {rstem[p[1]]:20s} matches {G[p][0]:4d}"
              f"  -> strict {'SAME' if G[p][0] >= STRICT_IN else 'DIFF'}")

    matched = set()
    for i in range(len(u)):
        if pmin[i] <= 4: matched.add(int(pj[i]))
        if name_f[i]: matched.add(rname[ustem[i]])
        if inl[i] >= STRICT_IN: matched.add(gj[i])

    print(f"\nSTRICT RULE (for the paper; lower bound)")
    print(f"  fingerprint <= 4: {int((pmin <= 4).sum())} | same name: {int(name_f.sum())} | >= {STRICT_IN} matches: {int((inl >= STRICT_IN).sum())}")
    print(f"  URHI images that duplicate an RTTS test image: {int(strict.sum())} of {len(u)} ({100 * strict.mean():.1f}%)")
    print(f"  RTTS test images that also appear in URHI:     {len(matched)} of {len(r)} ({100 * len(matched) / len(r):.1f}%)")

    W = popcount(uph[:, None] ^ uph[None, :]); np.fill_diagonal(W, 64)
    drop = set()
    for i in range(len(u)):
        if i not in drop:
            drop |= {int(j) for j in np.where(W[i] <= 4)[0] if j > i}
    print(f"\nLOOSE RULE (for cleaning)")
    print(f"  URHI images removed as possible RTTS duplicates: {int(loose.sum())}")
    print(f"  URHI internal duplicates removed: {len(drop)}")

    with open(REP / "urhi_duplicates_final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["urhi", "pHash_min", "pHash_rtts", "same_name", "geo_rtts", "matches", "strict_dup", "loose_dup"])
        for i in range(len(u)):
            w.writerow([Path(u[i]).name, int(pmin[i]), Path(r[pj[i]]).name, bool(name_f[i]),
                        Path(r[gj[i]]).name, int(inl[i]), bool(strict[i]), bool(loose[i])])

    rng = np.random.default_rng(1)
    margin = [i for i in range(len(u)) if STRICT_IN <= inl[i] < 150 and pmin[i] > 4 and not name_f[i]]
    pick = rng.choice(margin, size=min(12, len(margin)), replace=False) if margin else []
    sheet([(u[i], r[gj[i]], f"STRICT {ustem[i]} | {rstem[gj[i]]} | matches {inl[i]}") for i in pick],
          REP / "strict_margin_check.jpg")
    print(f"  strict geometry-only finds with 75-149 matches: {len(margin)} (12 shown in strict_margin_check.jpg)")

    if OUT.exists():
        if os.environ.get("FOG_ALLOW_REPLACE_CLEAN") != "1":
            raise RuntimeError(f"Refusing to replace {OUT}; use a fresh workspace or explicitly set FOG_ALLOW_REPLACE_CLEAN=1 for generated output only.")
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    kept = 0
    for i in range(len(u)):
        if not loose[i] and i not in drop:
            os.link(u[i], OUT / Path(u[i]).name)
            kept += 1
    print(f"\nclean URHI images written to {OUT}: {kept}")

if __name__ == "__main__":
    main()
