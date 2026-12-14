#!/usr/bin/env python3
"""Generate Fig. S3 from the actual RTTS evaluation images and five FAT checkpoints.
Run from ~/final in bench_env (Ultralytics 8.4.174), not inside FA_Teather.
No training, checkpoint modification or dataset writes. Prediction-only visualization.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

HOME = Path.home()
SHARED = ('person', 'car', 'bus', 'motorcycle', 'bicycle')
COLORS = dict(zip(SHARED, ('#e69f00', '#56b4e9', '#f0e442', '#b4a7e6', '#ffffff')))
EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}
SETTINGS = (('fat_src', 'FAT-source'), ('fat_clear', 'FAT-clear'),
            ('fat_syn', 'FAT-synthetic'), ('fat_urhi_clean', 'FAT-URHI-clean'),
            ('fat_urhi_full', 'FAT-URHI-full'))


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
            raise FileNotFoundError(f'RTTS validation source not found: {source}. Use --images to override.')
    index = {}
    for p in sorted(set(images)):
        if p.name in index:
            raise ValueError(f'Duplicate image filename: {p.name}')
        index[p.name] = p
    if len(index) != 4321:
        raise ValueError(f'Expected the 4,321-image RTTS evaluation set, found {len(index)}. Check --rtts-yaml / --images.')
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
            raise ValueError(f'Unexpected non-RTTS label {name!r} at {path}:{i}')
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


def draw(ax, rgb, boxes):
    from matplotlib.patches import Rectangle
    from matplotlib import patheffects
    ax.imshow(rgb)
    ax.set_axis_off()
    for b in boxes:
        x1,y1,x2,y2 = b['xyxy']
        patch = Rectangle((x1,y1), x2-x1, y2-y1, fill=False,
                          linewidth=1.05, edgecolor=COLORS[b['class_name']], clip_on=True)
        patch.set_path_effects([patheffects.Stroke(linewidth=1.9, foreground='#202020'), patheffects.Normal()])
        ax.add_patch(patch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rtts-yaml', type=Path, default=HOME/'datasets/rtts_yolo/rtts.yaml')
    p.add_argument('--images', type=Path, help='Override RTTS validation image directory/list')
    p.add_argument('--labels', type=Path, help='Override RTTS validation label directory')
    p.add_argument('--fat-root', type=Path, default=HOME/'FA_Teather')
    p.add_argument('--out', type=Path, default=HOME/'final/figures')
    p.add_argument('--device', default='0')
    p.add_argument('--seed', type=int, choices=[0,1,2], default=0, help='Training seed for adapted FAT models only')
    p.add_argument('--scene-seed', type=int, default=0, help='Random scene selection seed, independent of training')
    p.add_argument('--n-scenes', type=int, choices=[1,2,3], default=2)
    p.add_argument('--scene', action='append', help='Exact RTTS filename; repeat to choose multiple scenes (recorded as manual selection)')
    p.add_argument('--conf', type=float, default=.25)
    for arg in ('source','clear','synthetic','urhi-clean','urhi-full'):
        p.add_argument('--fat-'+arg, type=Path, help='Override exact checkpoint path')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if not 0 < a.conf <= 1:
        p.error('--conf must be in (0, 1]')
    import ultralytics
    if ultralytics.__version__ != '8.4.174':
        raise RuntimeError(f'Expected Ultralytics 8.4.174, found {ultralytics.__version__}. Use bench_env from ~/final.')
    index, label_names = read_images(a.rtts_yaml, a.images)
    selected = a.scene or sorted(random.Random(a.scene_seed).sample(sorted(index), a.n_scenes))
    if not 1 <= len(selected) <= 3 or len(set(selected)) != len(selected) or any(s not in index for s in selected):
        raise ValueError(f'Expected 1–3 unique RTTS filenames, got {selected}')
    overrides = [a.fat_source,a.fat_clear,a.fat_synthetic,a.fat_urhi_clean,a.fat_urhi_full]
    models = []
    for (tag,title), override in zip(SETTINGS, overrides):
        if tag == 'fat_src':
            default = a.fat_root/'pretrained_weights/train_source_only_cityscapes/weights/best.pt'
            expected = 'best.pt'
        else:
            default = a.fat_root/'runs_fat'/f'{tag}_s{a.seed}'/'weights/last.pt'
            expected = 'last.pt'
        w = absolute(override or default)
        if w.name != expected or not w.is_file():
            raise FileNotFoundError(f'{title}: expected existing {expected}: {w}')
        models.append((tag,title,w))
    if len({w.resolve() for _,_,w in models}) != 5:
        raise ValueError('Expected five distinct checkpoints')
    import cv2
    import numpy as np
    images, gts, label_paths = {},{},{}
    print('RTTS evaluation image count:', len(index))
    print('Dataset class mapping:', label_names)
    for s in selected:
        path = index[s]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f'Cannot decode image: {path}')
        images[s] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h,w = images[s].shape[:2]
        label_paths[s] = label_path(path,a.labels)
        gts[s] = ground_truth(label_paths[s],label_names,w,h)
        print(f'Scene: {s} | {len(gts[s])} ground-truth boxes | {label_paths[s]}')
    for tag,title,w in models:
        print(f'{title}: {w}')
    if a.check_only:
        print('Paths, dataset size, selected labels and checkpoint filenames checked. No inference performed.')
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from ultralytics import YOLO
    records = []
    predictions = {}
    for s in selected:
        records.append(dict(scene=s, panel='Ground truth', training_seed=None, image=str(index[s]),
                            annotation=str(label_paths[s]), checkpoint=None, checkpoint_sha256=None,
                            display_conf=None, boxes=gts[s]))
    model_mappings = {}
    for tag,title,w in models:
        model = YOLO(str(w))
        names = class_map(model.names,w)
        model_mappings[tag] = names
        print(f'{title} class mapping: {names}')
        allowed = [k for k,v in names.items() if v in SHARED]
        sha = digest(w)
        for s in selected:
            r = model.predict(source=np.ascontiguousarray(images[s][:,:,::-1]), imgsz=640, conf=a.conf, iou=.7, max_det=300,
                              device=a.device, half=False, augment=False, verbose=False, save=False,
                              classes=allowed)[0]
            if tuple(r.orig_shape) != images[s].shape[:2]:
                raise ValueError(f'Image orientation/dimension mismatch in {s}')
            # Use the same unmodified RGB image for GT and every prediction panel.
            if not np.array_equal(r.orig_img[:,:,::-1], images[s]):
                raise ValueError(f'Image pixels differ between the figure and inference input for {s}; check EXIF/color handling.')
            boxes=[]
            if r.boxes is not None:
                xy=r.boxes.xyxy.detach().cpu().numpy()
                cc=r.boxes.cls.detach().cpu().numpy().astype(int)
                cf=r.boxes.conf.detach().cpu().numpy()
                for i in np.argsort(cf):
                    name=names[int(cc[i])]
                    if name not in SHARED or float(cf[i]) < a.conf:
                        continue
                    boxes.append(dict(class_name=name,model_class_id=int(cc[i]),confidence=float(cf[i]),xyxy=xy[i].astype(float).tolist()))
            predictions[(s,tag)] = boxes
            records.append(dict(scene=s,panel=title,training_seed=None if tag=='fat_src' else a.seed,
                                image=str(index[s]),annotation=None,checkpoint=str(w),checkpoint_sha256=sha,
                                display_conf=a.conf,boxes=boxes))
            print(f'  {s}: {len(boxes)} displayed predictions')
        del model

    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42})
    n = len(selected)
    # Three columns preserve readability at journal text width; each scene has two rows.
    fig = plt.figure(figsize=(12, 5.0*n+.55), facecolor='white')
    outer=fig.add_gridspec(n,1,left=.025,right=.975,top=.98,bottom=.055 if n>1 else .10,hspace=.16)
    for i,s in enumerate(selected):
        inner=outer[i].subgridspec(3,3,height_ratios=[.16,1,1],hspace=.07,wspace=.045)
        heading=fig.add_subplot(inner[0,:]); heading.axis('off')
        heading.text(.5,.5,f'({chr(97+i)})  Scene {i+1}: {s}',ha='center',va='center',fontsize=10,fontweight='bold')
        panels=[('Ground truth',gts[s])]+[(title,predictions[(s,tag)]) for tag,title in SETTINGS]
        for j,(title,boxes) in enumerate(panels):
            ax=fig.add_subplot(inner[1+j//3,j%3])
            draw(ax,images[s],boxes)
            ax.set_title(title,fontsize=10,pad=3,fontweight='bold' if j==0 else 'normal')
    used={b['class_name'] for r in records for b in r['boxes']}
    handles=[Line2D([0],[0],marker='s',linestyle='none',markersize=7,markerfacecolor='none',
                    markeredgecolor=COLORS[c] if c!='bicycle' else '#555555',markeredgewidth=1.6,label=c)
             for c in SHARED if c in used]
    if handles:
        # Bicycle uses a white box with dark outline on the images; dark border in the legend.
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.008),ncol=len(handles),frameon=False,fontsize=9)
    out=absolute(a.out); out.mkdir(parents=True,exist_ok=True)
    stem=out/'FigS3_FAT_RTTS_comparison'
    for ext in ('.png','.pdf','.svg'):
        fig.savefig(stem.with_suffix(ext),dpi=600,facecolor='white',bbox_inches='tight',pad_inches=.07)
    plt.close(fig)
    fields=['scene','panel','training_seed','image','annotation','checkpoint','checkpoint_sha256','display_conf','count']
    with stem.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in records:
            writer.writerow({**{k:r.get(k) for k in fields if k!='count'},'count':len(r['boxes'])})
    stem.with_suffix('.json').write_text(json.dumps(dict(
        ultralytics=ultralytics.__version__, dataset=str(absolute(a.rtts_yaml)),dataset_image_count=len(index),
        selection='manual' if a.scene else 'seeded random sample from all sorted RTTS evaluation filenames (not conditioned on detections)',
        scene_seed=a.scene_seed, selected=selected, label_class_mapping=label_names,model_class_mappings=model_mappings,
        shared_classes=SHARED,imgsz=640,nms_iou=.7,max_det=300,display_conf=a.conf,
        notes='FAT-source is the single released checkpoint; adapted models use the specified seed. Fog engine not used. Test overlap status with URHI-full is not established for these selected scenes. Predictions are illustrative, not AP evaluation.',panels=records),indent=2))
    print(f'Saved: {stem}.[png,pdf,svg,csv,json]')

if __name__ == '__main__':
    main()
