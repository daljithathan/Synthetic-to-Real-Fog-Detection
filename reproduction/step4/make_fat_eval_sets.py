import os
from pathlib import Path

H = Path.home()
OUT = H / "FA_Teather/datasets/eval"
MAP = {0: 5, 1: 6, 2: 3, 3: 8, 4: 1, 5: 7, 6: 4, 7: 2}   # our id -> FAT id (same as remap_labels.py)
SETS = {
    "CS_clear":  [H / "datasets/cityscapes_yolo/cityscapes_yolo/images/val"],
    "FCS_0.005": [H / "datasets/fcs_b0.005/images/val"],
    "FCS_0.01":  [H / "datasets/fcs_b0.01/images/val"],
    "FCS_0.02":  [H / "datasets/fcs_b0.02/images/val"],
    "FD_test":   [H / "datasets/fd_yolo/images/test"],
    "FD_all":    [H / "datasets/fd_yolo/images/test", H / "datasets/fd_yolo/images/test_extra"],
    "RTTS":      [H / "datasets/rtts_yolo/images/val"],
}
NAMES = ("names:\n  0: __background__\n  1: bus\n  2: bicycle\n  3: car\n  4: motorcycle\n"
         "  5: person\n  6: rider\n  7: train\n  8: truck\n")

for name, dirs in SETS.items():
    parts = []
    n_img = n_box = 0
    for k, d in enumerate(dirs):
        sub = f"part{k}"
        (OUT / name / "images" / sub).mkdir(parents=True, exist_ok=True)
        (OUT / name / "labels" / sub).mkdir(parents=True, exist_ok=True)
        lab_dir = Path(str(d).replace("/images/", "/labels/"))
        for img in sorted(p for p in d.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")):
            dst = OUT / name / "images" / sub / img.name
            if not dst.exists():
                os.symlink(img.resolve(), dst)
            lines = []
            src = lab_dir / (img.stem + ".txt")
            if src.exists():
                for ln in src.read_text().splitlines():
                    p = ln.split()
                    if len(p) == 5:
                        lines.append(" ".join([str(MAP[int(p[0])])] + p[1:]))
            (OUT / name / "labels" / sub / (img.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1; n_box += len(lines)
        parts.append(f"images/{sub}")
    (OUT / f"{name}.yaml").write_text(
        f"path: {OUT / name}\ntrain: {parts[0]}\ntrain_t: {parts[0]}\nval: [{', '.join(parts)}]\n" + NAMES)
    print(f"{name:10s} images {n_img:5d}  boxes {n_box:6d}")
