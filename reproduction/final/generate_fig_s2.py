#!/usr/bin/env python3
"""Create Fig. S2 using paired Cityscapes validation scenes and final supervised models.
Run in yolo_env (Ultralytics 8.4.174), outside FA_Teather. No training or dataset writes.
"""
import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

HOME = Path.home()
CLASSES = ('person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle')
COLORS = ('#e69f00', '#cc79a7', '#56b4e9', '#009e73', '#f0e442', '#d55e00', '#b4a7e6', '#ffffff')
EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}
SCENE = re.compile(r'^(.+?_\d{6}_\d{6})(?:_|$)')


def scene_id(path):
    m = SCENE.match(path.stem)
    return m.group(1) if m else None


def images_from_yaml(yaml_path, override=None):
    import yaml
    if override is not None:
        sources = [override.expanduser().resolve()]
        base = sources[0]
    else:
        from ultralytics.utils import SETTINGS
        yaml_path = yaml_path.expanduser().resolve()
        data = yaml.safe_load(yaml_path.read_text())
        if not data.get('val'):
            raise ValueError(f'No validation split in {yaml_path}')
        raw = Path(data.get('path') or yaml_path.parent).expanduser()
        base = raw if raw.is_absolute() else Path(SETTINGS['datasets_dir']) / raw
        values = data['val'] if isinstance(data['val'], list) else [data['val']]
        sources = []
        for value in values:
            q = Path(value).expanduser()
            if not q.is_absolute():
                q = base / q
                if not q.exists() and str(value).startswith('../'):
                    q = base / str(value)[3:]
            sources.append(q.resolve())
    paths = []
    for source in sources:
        if source.is_dir():
            paths.extend(p.resolve() for p in source.rglob('*') if p.suffix.lower() in EXTS and p.is_file())
        elif source.is_file() and source.suffix.lower() == '.txt':
            for line in source.read_text().splitlines():
                if not line.strip():
                    continue
                p = Path(line.strip()).expanduser()
                if not p.is_absolute():
                    p = source.parent / p
                if not p.is_file():
                    raise FileNotFoundError(p)
                if p.suffix.lower() in EXTS:
                    paths.append(p.resolve())
        else:
            raise FileNotFoundError(f'Validation image source not found: {source}. Supply --clear-val or --fog-val explicitly.')
    return sorted(set(paths))


def index_scenes(paths):
    index = {}
    for p in paths:
        key = scene_id(p)
        if key is None:
            raise ValueError(f'Cannot recover Cityscapes scene ID from {p.name}')
        if key in index:
            raise ValueError(f'Ambiguous validation scene: {key}: {index[key]} and {p}')
        index[key] = p
    return index


def checkpoint(root, tag, explicit=None):
    if explicit:
        p = explicit.expanduser().resolve()
        if p.name != 'last.pt' or not p.is_file():
            raise ValueError(f'Expected existing final-epoch last.pt: {p}')
        return p
    candidates = sorted({p.resolve() for p in root.rglob('last.pt') if p.parent.name == 'weights' and p.parent.parent.name == tag})
    if len(candidates) != 1:
        raise RuntimeError(f'Expected exactly one {tag}/weights/last.pt under {root}; found {candidates}. Supply explicit checkpoint argument.')
    return candidates[0]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def draw(ax, result, threshold):
    import matplotlib.patches as patches
    import numpy as np
    ax.imshow(result.orig_img[:, :, ::-1])  # Ultralytics orig_img is BGR
    ax.axis('off')
    boxes = result.boxes
    rows = []
    if boxes is None:
        return rows
    xyxy = boxes.xyxy.detach().cpu().numpy()
    conf = boxes.conf.detach().cpu().numpy()
    cls = boxes.cls.detach().cpu().numpy().astype(int)
    # Draw low-confidence boxes first; all panels share class colors and threshold.
    for i in np.argsort(conf):
        if conf[i] < threshold:
            continue
        k = int(cls[i]); x1,y1,x2,y2 = map(float, xyxy[i]); color = COLORS[k]
        ax.add_patch(patches.Rectangle((x1,y1), x2-x1, y2-y1, fill=False, edgecolor=color, linewidth=0.85))
        ax.text(x1, max(0,y1-2), CLASSES[k], fontsize=4.5, color='black', ha='left', va='bottom',
                bbox=dict(facecolor=color, edgecolor='none', pad=0.7, alpha=.95), clip_on=True)
        rows.append(dict(class_id=k, class_name=CLASSES[k], confidence=float(conf[i]), xyxy=[x1,y1,x2,y2]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clear-yaml', type=Path, default=HOME/'datasets/cityscapes_yolo/cityscapes_yolo/dataset.yaml')
    p.add_argument('--fog-yaml', type=Path, default=HOME/'datasets/fcs_b0.02/data.yaml')
    p.add_argument('--clear-val', type=Path, help='Override with the actual clear validation images directory or image-list file')
    p.add_argument('--fog-val', type=Path, help='Override with the actual beta=0.02 validation images directory or image-list file')
    p.add_argument('--runs', type=Path, default=HOME/'runs_paper')
    p.add_argument('--out', type=Path, default=HOME/'final/figures')
    p.add_argument('--device', default='0')
    p.add_argument('--seed', type=int, choices=[0,1,2], default=0, help='Existing training seed')
    p.add_argument('--scene-seed', type=int, default=0, help='Independent deterministic random selection of validation scenes')
    p.add_argument('--n-scenes', type=int, default=2, choices=[1,2,3])
    p.add_argument('--scene', action='append', help='Optional exact Cityscapes scene ID; repeat for multiple scenes (document manual selection)')
    p.add_argument('--conf', type=float, default=.25, help='Display threshold; not the mAP evaluation threshold')
    for name in ('yolo-source','yolo-fog','rtdetr-source','rtdetr-fog'):
        p.add_argument('--'+name, type=Path, help='Explicit path to final last.pt if run-directory lookup fails')
    p.add_argument('--check-only', action='store_true', help='Check paths and selected scenes without loading models or running inference')
    a = p.parse_args()
    if not 0 < a.conf <= 1:
        p.error('--conf must be in (0, 1]')
    import ultralytics
    if ultralytics.__version__ != '8.4.174':
        raise RuntimeError(f'Expected Ultralytics 8.4.174; found {ultralytics.__version__}. Activate yolo_env.')
    clear = index_scenes(images_from_yaml(a.clear_yaml,a.clear_val))
    fog = index_scenes(images_from_yaml(a.fog_yaml,a.fog_val))
    if len(clear) != 500 or len(fog) != 500 or clear.keys() != fog.keys():
        raise ValueError(f'Expected identical 500-scene validation sets; clear={len(clear)}, fog={len(fog)}, shared={len(clear.keys() & fog.keys())}. Check dataset paths and pairing.')
    keys = sorted(clear)
    selected = a.scene if a.scene else sorted(random.Random(a.scene_seed).sample(keys,a.n_scenes))
    if len(set(selected)) != len(selected) or not all(k in clear for k in selected):
        raise ValueError(f'Invalid or repeated scene IDs: {selected}')
    models = [
        ('YOLOv8s','Source-only',checkpoint(a.runs,f'yolov8s_source_s{a.seed}',a.yolo_source)),
        ('YOLOv8s','Dense-fog training',checkpoint(a.runs,f'yolov8s_fog_b002_s{a.seed}',a.yolo_fog)),
        ('RT-DETR-L','Source-only',checkpoint(a.runs,f'rtdetr_source_s{a.seed}',a.rtdetr_source)),
        ('RT-DETR-L','Dense-fog training',checkpoint(a.runs,f'rtdetr_fog_b002_s{a.seed}',a.rtdetr_fog)),
    ]
    if len({m[2] for m in models}) != 4:
        raise ValueError('Expected four distinct checkpoints')
    for k in selected:
        print(f'{k}: {clear[k]} | {fog[k]}')
    for family,setting,w in models:
        print(f'{family} | {setting}: {w}')
    if a.check_only:
        print('Validation pairing and checkpoint paths checked. No inference performed.')
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from ultralytics import YOLO, RTDETR
    for k in selected:
        with Image.open(clear[k]) as im1, Image.open(fog[k]) as im2:
            if im1.size != im2.size:
                raise ValueError(f'Scene dimensions differ for {k}: {im1.size}, {im2.size}')
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42})
    nr = 2*len(selected)
    fig, axs = plt.subplots(nr,4,figsize=(13, 1.95*nr+1.0), squeeze=False)
    fig.subplots_adjust(left=.105,right=.99,top=.88 if nr==2 else .92,bottom=.10 if nr==2 else .065,wspace=.025,hspace=.12)
    titles = ['Clear image','Dense fog (β = 0.02)','Clear image','Dense fog (β = 0.02)']
    for j,t in enumerate(titles):
        axs[0,j].set_title(t,fontsize=9,pad=5)
    # Column headers use axes positions so they remain aligned on export.
    for start,end,text in [(0,1,'Source-only training'),(2,3,'Dense-fog training (β = 0.02)')]:
        l=axs[0,start].get_position().x0; r=axs[0,end].get_position().x1
        fig.text((l+r)/2,.975,text,ha='center',va='top',fontsize=11,fontweight='bold')
    records=[]; detections=[]
    for family,setting,w in models:
        model = (YOLO if family=='YOLOv8s' else RTDETR)(str(w))
        names = model.names
        actual = tuple(names[i] for i in range(len(names)))
        if actual != CLASSES:
            raise ValueError(f'Unexpected checkpoint class mapping {actual} in {w}; expected {CLASSES}')
        family_index=0 if family=='YOLOv8s' else 1
        col0=0 if setting=='Source-only' else 2
        digest=sha256(w)
        for i,k in enumerate(selected):
            for j,(weather,path) in enumerate([('clear',clear[k]),('dense_fog',fog[k])]):
                kw=dict(source=str(path),imgsz=640,conf=a.conf,max_det=300,device=a.device,half=False,augment=False,verbose=False,save=False)
                if family=='YOLOv8s': kw['iou']=.7
                result=model.predict(**kw)[0]
                row=2*i+family_index; col=col0+j
                boxes=draw(axs[row,col],result,a.conf)
                rec=dict(scene=k,family=family,training=setting,training_seed=a.seed,weather=weather,image=str(path),checkpoint=str(w),checkpoint_sha256=digest,display_conf=a.conf,imgsz=640,detections=len(boxes))
                records.append(rec); detections.append(dict(**rec,boxes=boxes))
        del model
    for i,k in enumerate(selected):
        for j,family in enumerate(('YOLOv8s','RT-DETR-L')):
            ax=axs[2*i+j,0]; ax.annotate(f'Scene {i+1}\n{family}',xy=(-.035,.5),xycoords='axes fraction',ha='right',va='center',fontsize=9,fontweight='bold')
    handles=[plt.Line2D([0],[0],color=c,lw=3,label=n) for n,c in zip(CLASSES,COLORS)]
    # White class swatch requires a dark border for legibility.
    handles[-1]=plt.Line2D([0],[0],marker='s',markersize=6,markerfacecolor='white',markeredgecolor='#333333',linestyle='None',label=CLASSES[-1])
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.55,.01),ncol=8,frameon=False,fontsize=8)
    a.out.mkdir(parents=True,exist_ok=True)
    stem=a.out/'FigS2_supervised_paired_scenes'
    for ext in ('.png','.pdf','.svg'):
        fig.savefig(stem.with_suffix(ext),dpi=600,facecolor='white',bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    with stem.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    stem.with_suffix('.json').write_text(json.dumps(dict(ultralytics=ultralytics.__version__,scene_selection='manual' if a.scene else 'random from sorted paired validation IDs',scene_seed=a.scene_seed,selected=selected,panels=detections),indent=2))
    print(f'Saved figure and audit files: {stem}.*')

if __name__ == '__main__':
    main()
