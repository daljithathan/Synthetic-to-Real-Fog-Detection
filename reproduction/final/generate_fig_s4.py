#!/usr/bin/env python3
"""Generate Fig. S4 using the 101-image Foggy Driving evaluation split.
Prediction-only; no training or changes to datasets/checkpoints. Three examples
are selected explicitly for diagnostic outcomes, not for estimating performance.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

HOME = Path.home()
SHARED = ('person','rider','car','truck','bus','train','motorcycle','bicycle')
COLORS = dict(zip(SHARED, ('#e69f00','#cc79a7','#56b4e9','#009e73','#f0e442','#d55e00','#b4a7e6','#ffffff')))
EXTS = {'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'}

def absolute(p):
    # Do not resolve symlinks: the lexical images/ directory determines the label path.
    return Path(p).expanduser().absolute()


def class_map(names, origin):
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict):
        raise ValueError(f'Missing class names in {origin}')
    names = {int(k): str(v).strip().lower() for k, v in names.items()}
    for c in SHARED:
        if list(names.values()).count(c) != 1:
            raise ValueError(f'Expected exactly one {c!r} in {origin}: {names}')
    return names


def read_images(yaml_path, override):
    import yaml
    from ultralytics.utils import SETTINGS as ULTRA_SETTINGS
    yaml_path = absolute(yaml_path)
    data = yaml.safe_load(yaml_path.read_text())
    names = class_map(data.get('names'), yaml_path)
    if override:
        sources = [absolute(override)]
    else:
        raw = Path(data.get('path') or yaml_path.parent).expanduser()
        base = raw if raw.is_absolute() else Path(ULTRA_SETTINGS['datasets_dir']) / raw
        values = data.get('val')
        if not values:
            raise ValueError(f'No validation split in {yaml_path}')
        values = values if isinstance(values, list) else [values]
        sources = []
        for val in values:
            q = Path(val).expanduser()
            if not q.is_absolute():
                q = base / q
                if not q.exists() and str(val).startswith('../'):
                    q = base / str(val)[3:]
            sources.append(absolute(q))
    images = []
    for source in sources:
        if source.is_dir():
            images += [p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in EXTS]
        elif source.is_file() and source.suffix.lower() == '.txt':
            for line in source.read_text().splitlines():
                if not line.strip():
                    continue
                p = Path(line.strip()).expanduser()
                if not p.is_absolute():
                    p = source.parent / p
                if not p.is_file() or p.suffix.lower() not in EXTS:
                    raise FileNotFoundError(f'Invalid image in {source}: {p}')
                images.append(absolute(p))
        else:
            raise FileNotFoundError(f'Foggy Driving validation source not found: {source}. Use --images to override.')
    index = {}
    for p in sorted(set(images)):
        if p.name in index:
            raise ValueError(f'Duplicate image filename: {p.name}')
        index[p.name] = p
    if len(index) != 101:
        raise ValueError(f'Expected the 101-image Foggy Driving evaluation set, found {len(index)}. Check --fd-yaml / --images.')
    return index, names


def label_path(image, override):
    if override:
        # Fail on ambiguities rather than select a different scene's annotation.
        p = absolute(override) / (image.stem + '.txt')
        if not p.is_file():
            matches = list(absolute(override).rglob(image.stem + '.txt'))
            if len(matches) != 1:
                raise FileNotFoundError(f'Expected one label for {image.name}: {matches}')
            p = matches[0]
        return p
    parts = list(image.parts)
    positions = [i for i, name in enumerate(parts) if name == 'images']
    if not positions:
        raise ValueError(f'Cannot infer labels from {image}; specify --labels.')
    parts[positions[-1]] = 'labels'
    p = Path(*parts).with_suffix('.txt')
    if not p.is_file():
        raise FileNotFoundError(f'Label file not found: {p}. Specify --labels if required.')
    return p


def ground_truth(path, names, width, height):
    import math
    boxes = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        v = line.split()
        if len(v) != 5:
            raise ValueError(f'Expected five YOLO detection fields at {path}:{i}')
        k, cx, cy, bw, bh = map(float, v)
        if (not all(math.isfinite(x) for x in (k,cx,cy,bw,bh)) or k != int(k)
                or int(k) not in names or not 0 <= cx <= 1 or not 0 <= cy <= 1
                or not 0 < bw <= 1.01 or not 0 < bh <= 1.01):
            raise ValueError(f'Invalid label at {path}:{i}: {line}')
        name = names[int(k)]
        if name not in SHARED:
            raise ValueError(f'Unexpected non-Foggy-Driving label {name!r} at {path}:{i}')
        coords = [max(0., (cx-bw/2)*width), max(0., (cy-bh/2)*height),
                  min(float(width), (cx+bw/2)*width), min(float(height), (cy+bh/2)*height)]
        boxes.append(dict(class_name=name, label_class_id=int(k), xyxy=coords))
    return boxes


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def iou(a, b):
    x1,y1,x2,y2 = a
    u1,v1,u2,v2 = b
    inter = max(0,min(x2,u2)-max(x1,u1))*max(0,min(y2,v2)-max(y1,v1))
    union = max(0,x2-x1)*max(0,y2-y1)+max(0,u2-u1)*max(0,v2-v1)-inter
    return inter/union if union else 0.


def is_small(box):
    x1,y1,x2,y2 = box['xyxy']
    return (x2-x1)*(y2-y1) < 32**2


def match(gt, pred):
    # Class-aware, confidence-ordered, one-to-one matching at IoU >= 0.5.
    # This diagnostic is NOT the Ultralytics AP evaluator.
    used = set(); matches = []; unmatched = []
    for p in sorted(range(len(pred)),key=lambda j: -pred[j]['confidence']):
        choices = [(iou(pred[p]['xyxy'],g['xyxy']),j) for j,g in enumerate(gt)
                   if j not in used and g['class_name']==pred[p]['class_name']]
        if choices:
            overlap,j = max(choices,key=lambda v: (v[0],-v[1]))
            if overlap >= .5:
                used.add(j); matches.append(dict(pred=p,gt=j,iou=overlap)); continue
        unmatched.append(p)
    missed = [j for j in range(len(gt)) if j not in used]
    return dict(matches=matches,unmatched=unmatched,missed=missed,
                missed_small=[j for j in missed if is_small(gt[j])])


def draw(ax,rgb,gt,pred=None,stats=None):
    from matplotlib.patches import Rectangle
    from matplotlib import patheffects
    ax.imshow(rgb); ax.set_axis_off()
    def box(b,color,style='-',lw=1.35):
        x1,y1,x2,y2=b['xyxy']
        patch=Rectangle((x1,y1),x2-x1,y2-y1,fill=False,linewidth=lw,
                        edgecolor=color,linestyle=style,clip_on=True)
        patch.set_path_effects([patheffects.Stroke(linewidth=lw+.8,foreground='#222222'),patheffects.Normal()])
        ax.add_patch(patch)
    if pred is None:
        for b in gt: box(b,COLORS[b['class_name']])
    else:
        for j in stats['missed_small']:
            box(gt[j],'#ffffff',':',1.2)
        for j,b in enumerate(pred):
            box(b,COLORS[b['class_name']], '--' if j in stats['unmatched'] else '-')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fd-yaml',type=Path,default=HOME/'datasets/fd_yolo/fd_all.yaml')
    p.add_argument('--images',type=Path,help='Override image directory/list')
    p.add_argument('--labels',type=Path,help='Override label directory')
    p.add_argument('--fat-source',type=Path,default=HOME/'FA_Teather/pretrained_weights/train_source_only_cityscapes/weights/best.pt')
    p.add_argument('--fat-clean',type=Path,default=HOME/'FA_Teather/runs_fat/fat_urhi_clean_s0/weights/last.pt')
    p.add_argument('--out',type=Path,default=HOME/'final/figures')
    p.add_argument('--device',default='0')
    p.add_argument('--scene-seed',type=int,default=0)
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    import ultralytics
    if ultralytics.__version__!='8.4.174':
        raise RuntimeError(f'Expected Ultralytics 8.4.174; found {ultralytics.__version__}. Use bench_env.')
    import cv2
    import numpy as np
    index,label_names=read_images(a.fd_yaml,a.images)
    models=[('source','FAT-source',absolute(a.fat_source)),('clean','FAT-URHI-clean',absolute(a.fat_clean))]
    for (tag,title,w),expected in zip(models,['best.pt','last.pt']):
        if not w.is_file() or w.name!=expected: raise FileNotFoundError(f'{title}: {w}')
        print(f'{title}: {w}')
    if models[0][2].resolve()==models[1][2].resolve(): raise ValueError('Expected distinct checkpoints')
    gts={}; label_paths={}; skipped=[]
    for name,path in index.items():
        try: lp=label_path(path,a.labels)
        except FileNotFoundError:
            # Empty/missing label files may represent background images. Do not
            # use such images as diagnostic false-positive examples.
            skipped.append(name); continue
        img=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if img is None: raise ValueError(f'Cannot decode {path}')
        h,w=img.shape[:2]
        gt=ground_truth(lp,label_names,w,h)
        if gt: gts[name]=gt; label_paths[name]=lp
        else: skipped.append(name)
    print(f'FD_all: {len(index)} images; {len(gts)} with nonempty labels; {len(skipped)} excluded from example selection')
    total=sum(map(len,gts.values()))
    if total!=799: raise ValueError(f'Expected 799 annotated objects from corrected size-recall report, got {total}. Check label paths.')
    if a.check_only: print('Dataset count, annotation count and checkpoints verified.'); return
    from ultralytics import YOLO
    predictions={}; stats={}; model_maps={}; hashes={}
    for tag,title,w in models:
        model=YOLO(str(w)); names=class_map(model.names,w); model_maps[tag]=names
        allowed=[k for k,v in names.items() if v in SHARED]; hashes[tag]=digest(w)
        for s in sorted(gts):
            img=cv2.imread(str(index[s]),cv2.IMREAD_COLOR)
            r=model.predict(source=img,imgsz=640,conf=.25,iou=.7,max_det=300,device=a.device,
                            half=False,augment=False,verbose=False,save=False,classes=allowed)[0]
            if tuple(r.orig_shape)!=img.shape[:2] or not np.array_equal(r.orig_img,img):
                raise ValueError(f'Inference image mismatch: {s}')
            boxes=[]
            if r.boxes is not None:
                for xy,k,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.cls.cpu().numpy(),r.boxes.conf.cpu().numpy()):
                    name=names[int(k)]
                    if name in SHARED and float(c)>=.25:
                        boxes.append(dict(class_name=name,confidence=float(c),xyxy=xy.astype(float).tolist()))
            predictions[(s,tag)]=boxes; stats[(s,tag)]=match(gts[s],boxes)
        del model
        print(f'{title}: inference complete on {len(gts)} annotated images')
    order=sorted(gts); random.Random(a.scene_seed).shuffle(order)
    def recovered(s):
        return set(stats[(s,'source')]['missed']) & {m['gt'] for m in stats[(s,'clean')]['matches']}
    criteria=[('Recovered detection',lambda s: bool(recovered(s))),
              ('Missed small object',lambda s: bool(stats[(s,'clean')]['missed_small'])),
              ('Unmatched prediction',lambda s: bool(stats[(s,'clean')]['unmatched']))]
    # Choose distinct examples, first valid triple in fixed seeded order. No ranking by AP or number of gains.
    pools=[[s for s in order if criterion(s)] for _,criterion in criteria]
    triple=next(((x,y,z) for x in pools[0] for y in pools[1] if y!=x for z in pools[2] if z not in (x,y)),None)
    if triple is None: raise RuntimeError(f'Cannot find three distinct examples: candidate counts {[len(x) for x in pools]}')
    selected=list(zip([c[0] for c in criteria],triple))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(3,3,figsize=(12,8.8),facecolor='white')
    fig.subplots_adjust(left=.025,right=.975,top=.91,bottom=.13,wspace=.04,hspace=.40)
    records=[]; used=set()
    for i,(case,s) in enumerate(selected):
        rgb=cv2.cvtColor(cv2.imread(str(index[s]),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        gt=gts[s]
        for j,(tag,title) in enumerate([('gt','Ground truth'),('source','FAT-source'),('clean','FAT-URHI-clean')]):
            ax=axes[i,j]; pr=predictions.get((s,tag)); st=stats.get((s,tag))
            draw(ax,rgb,gt,pr,st)
            label=title if i==0 else ''
            if label: ax.set_title(label,fontsize=11,pad=8,fontweight='bold' if j==0 else 'normal')
            if st is not None:
                ax.text(.5,-.045,f"Matched: {len(st['matches'])} | Unmatched: {len(st['unmatched'])} | Small missed: {len(st['missed_small'])}",
                        transform=ax.transAxes,ha='center',va='top',fontsize=8)
            else:
                ax.text(.5,-.045,f'Annotated objects: {len(gt)}',transform=ax.transAxes,ha='center',va='top',fontsize=8)
            used.update(b['class_name'] for b in (gt if pr is None else pr))
            records.append(dict(case=case,scene=s,panel=title,image=str(index[s]),annotation=str(label_paths[s]),
                                checkpoint=None if tag=='gt' else str(dict((t,w) for t,_,w in models)[tag]),
                                boxes=gt if pr is None else pr,matching=st))
        # Place diagnostic row labels above each row, separated from panel titles.
        y=max(ax.get_position().y1 for ax in axes[i])
        fig.text(.5,y+(.065 if i==0 else .018),f'({chr(97+i)}) {case}',ha='center',va='bottom',fontsize=11,fontweight='bold')
        print(f'{case}: {s} | recovered GT indices {sorted(recovered(s))} | {stats[(s,"clean")]}')
    handles=[Line2D([0],[0],marker='s',linestyle='none',markersize=6,markerfacecolor='none',
                    markeredgecolor=COLORS[c] if c!='bicycle' else '#555555',markeredgewidth=1.5,label=c)
             for c in SHARED if c in used]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=max(1,len(handles)),frameon=False,fontsize=9)
    styles=[Line2D([0],[0],color='#444444',lw=1.6,ls='-',label='Matched prediction / ground truth'),
            Line2D([0],[0],color='#444444',lw=1.6,ls='--',label='Unmatched prediction'),
            Line2D([0],[0],color='#444444',lw=1.6,ls=':',label='Missed small ground truth')]
    fig.legend(handles=styles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,frameon=False,fontsize=9)
    out=absolute(a.out);out.mkdir(parents=True,exist_ok=True);stem=out/'FigS4_Foggy_Driving_success_failure'
    for ext in ('.png','.pdf','.svg'):
        fig.savefig(stem.with_suffix(ext),dpi=600,facecolor='white',bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    with stem.with_suffix('.csv').open('w',newline='') as f:
        cols=['case','scene','panel','n_gt','n_pred','matched','unmatched','missed_small']
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
        for r in records:
            st=r['matching'];writer.writerow(dict(case=r['case'],scene=r['scene'],panel=r['panel'],n_gt=len(gts[r['scene']]),
                n_pred=len(r['boxes']) if st is not None else '',matched=len(st['matches']) if st is not None else '',
                unmatched=len(st['unmatched']) if st is not None else '',missed_small=len(st['missed_small']) if st is not None else ''))
    stem.with_suffix('.json').write_text(json.dumps(dict(dataset=str(absolute(a.fd_yaml)),dataset_count=len(index),
        annotated_candidate_count=len(gts),excluded_no_labels=skipped,gt_count=total,scene_seed=a.scene_seed,
        selection='Purposive diagnostic categories; first distinct valid triple in seeded order; not representative of frequency',
        candidate_counts=[len(x) for x in pools],selected=selected,checkpoint_sha256=hashes,label_class_mapping=label_names,
        model_class_mappings=model_maps,ultralytics=ultralytics.__version__,imgsz=640,confidence=.25,nms_iou=.7,max_det=300,
        matching='Confidence-ordered class-aware one-to-one IoU >= 0.5; unmatched predictions may reflect incomplete annotations',
        small='sqrt(clipped ground-truth box area) < 32 original-image pixels',panels=records),indent=2))
    print(f'Saved {stem}.[png,pdf,svg,csv,json]')

if __name__=='__main__': main()
