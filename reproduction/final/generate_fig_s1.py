#!/usr/bin/env python3
"""Generate supplementary Fig. S1 from original URHI/RTTS photographs.
Read-only with respect to datasets; no training, GPU, or network required.
"""
from pathlib import Path
import argparse
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HOME = Path.home()
PAIRS = [
    ('(a) Hash-based match', 'BD_Bing_023.jpeg', 'BD_Baidu_078.png'),
    ('(b) Geometric match', 'SJZ_Baidu_289.jpeg', 'SJZ_Baidu_011.png'),
    ('(c) Similar but distinct scene', 'QD_Bing_761.jpeg', 'SGP_Bing_072.png'),
]

def read_gray(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise RuntimeError(f'Cannot read image: {path}')
    return im

def phash(path):
    # Same calculation as overlap_check.py, including the DC coefficient.
    a = cv2.resize(read_gray(path), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(a)[:8, :8].flatten()
    return int(np.packbits(d > np.median(d)).view('>u8')[0])

def small(path):
    im = read_gray(path)
    s = 640 / max(im.shape)
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im

def geometry(a, b):
    # Same geometric inlier calculation as overlap_final.py.
    A, B = small(a), small(b)
    sift = cv2.SIFT_create(nfeatures=1500)
    ka, da = sift.detectAndCompute(A, None)
    kb, db = sift.detectAndCompute(B, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75*x[1].distance]
    if len(good) < 8:
        return 0
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    _, mask = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return int(mask.ravel().astype(bool).sum()) if mask is not None else 0

def read_rgb(path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f'Cannot read image: {path}')
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--urhi', type=Path, default=HOME/'datasets/urhi_raw/UnannotatedHazyImages')
    p.add_argument('--rtts', type=Path, default=HOME/'datasets/rtts_raw/rtts/JPEGImages')
    p.add_argument('--records', type=Path, default=HOME/'step4/urhi_duplicates_final.csv')
    p.add_argument('--out', type=Path, default=HOME/'step4/figures')
    args = p.parse_args()
    cv2.setNumThreads(1)
    with args.records.open(newline='') as f:
        records = {r['urhi']: r for r in csv.DictReader(f)}
    results = []
    pictures = []
    warnings = []
    for label, u, r in PAIRS:
        a, b = args.urhi/u, args.rtts/r
        if not a.is_file() or not b.is_file():
            raise FileNotFoundError(f'Expected image pair: {a} and {b}')
        row = records[u]
        # The CSV's pHash_min and geometric count may refer to different RTTS images.
        if row['geo_rtts'] != r:
            raise ValueError(f'Geometric counterpart differs from recorded pair: {u}, {r}')
        h = bin(phash(a) ^ phash(b)).count('1')
        g = geometry(a,b)
        recorded = int(row['matches'])
        if g != recorded:
            warnings.append(f'{u}: recomputed inliers {g} != recorded {recorded}')
        if h < int(row['pHash_min']) or (row['pHash_rtts'] == r and h != int(row['pHash_min'])):
            warnings.append(f'{u}: pairwise pHash {h} inconsistent with recorded minimum {row["pHash_min"]}')
        results.append(dict(panel=label, urhi=u, rtts=r, pairwise_hamming=h,
                            recorded_inliers=recorded, recomputed_inliers=g,
                            csv_min_hamming=int(row['pHash_min']), csv_hash_counterpart=row['pHash_rtts'],
                            strict_flag=row['strict_dup'], loose_flag=row['loose_dup']))
        pictures.append((read_rgb(a), read_rgb(b)))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'FigS1_pair_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    for row in results:
        print(f"{row['panel']}: {row['urhi']} | {row['rtts']} | Hamming={row['pairwise_hamming']} | inliers={row['recomputed_inliers']} (recorded={row['recorded_inliers']})")
    if warnings:
        for msg in warnings:
            print('WARNING:', msg)
        raise SystemExit('Metrics disagree with the original records. Inspect FigS1_pair_metrics.csv before exporting. No new figure written.')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','svg.image_inline':True})
    fig = plt.figure(figsize=(7.2,7.9), facecolor='white')
    # Fixed image slots, original aspect ratios preserved; no cropping or stretching.
    lefts = [0.035,0.515]; width=0.45; height=0.213
    fig.text(lefts[0]+width/2,0.973,'URHI',ha='center',va='center',fontsize=11,fontweight='bold')
    fig.text(lefts[1]+width/2,0.973,'RTTS',ha='center',va='center',fontsize=11,fontweight='bold')
    for i,(row,ims) in enumerate(zip(results,pictures)):
        top=0.936-i*0.311
        fig.text(0.035,top,row['panel'],ha='left',va='top',fontsize=10,fontweight='bold')
        bottom=top-0.028-height
        for j,im in enumerate(ims):
            ax=fig.add_axes([lefts[j],bottom,width,height]); ax.imshow(im,interpolation='antialiased'); ax.set_axis_off()
            fig.text(lefts[j]+width/2,bottom-0.009,row[['urhi','rtts'][j]],ha='center',va='top',fontsize=8)
        fig.text(0.5,bottom-0.035,f"pHash Hamming distance = {row['pairwise_hamming']}; RANSAC inliers = {row['recorded_inliers']}",ha='center',va='top',fontsize=9)
    for ext in ['png','svg']:
        dest=args.out/f'FigS1_URHI_RTTS_matching.{ext}'
        fig.savefig(dest,dpi=600,facecolor='white',bbox_inches=None)
        print('Saved:',dest)
    plt.close(fig)
    print('Inspect all three pairs visually before publication; the scene labels are from the original matching investigation.')

if __name__=='__main__':
    main()
