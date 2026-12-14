import os, csv
from pathlib import Path
import yaml

H = Path.home()
D = H / "datasets"
FA = H / "FA_Teather"
OUT = H / "final"
SETS = ["CS_clear", "FCS_0.005", "FCS_0.01", "FCS_0.02", "FD_test", "FD_all", "RTTS"]
OUR_SETS = {
    "CS_clear": [D / "cityscapes_yolo/cityscapes_yolo/images/val"],
    "FCS_0.005": [D / "fcs_b0.005/images/val"],
    "FCS_0.01": [D / "fcs_b0.01/images/val"],
    "FCS_0.02": [D / "fcs_b0.02/images/val"],
    "FD_test": [D / "fd_yolo/images/test"],
    "FD_all": [D / "fd_yolo/images/test", D / "fd_yolo/images/test_extra"],
    "RTTS": [D / "rtts_yolo/images/val"],
}
EXT = (".png", ".jpg", ".jpeg")

def nrows(p):
    try:
        with open(p) as f:
            return sum(1 for _ in f) - 1
    except OSError:
        return 0

def list_images(dirs):
    return [str(p) for d in dirs for p in sorted(Path(d).iterdir()) if p.suffix.lower() in EXT]

def set_dirs(cond, s):
    if cond.startswith("fat"):
        return sorted((FA / "datasets/eval" / s / "images").glob("part*"))
    return OUR_SETS[s]

def load(cond, w):
    from ultralytics import YOLO, RTDETR
    return RTDETR(str(w)) if cond.startswith("rtdetr") else YOLO(str(w))

def fat_models():
    m = {}
    src = FA / "pretrained_weights/train_source_only_cityscapes/weights/best.pt"
    if src.exists():
        m["fat_src"] = ("fat_src", 0, src)
    for c in ["syn", "urhi_full", "urhi_clean", "clear"]:
        for s in (0, 1, 2):
            d = FA / f"runs_fat/fat_{c}_s{s}"
            if (d / "weights/last.pt").exists() and nrows(d / "results.csv") >= 100:
                m[f"fat_{c}_s{s}"] = (f"fat_{c}", s, d / "weights/last.pt")
    return m

def our_models():
    found = {}
    for a in sorted((H / "runs_paper").glob("*/args.yaml")):
        d = a.parent
        w = d / "weights/last.pt"
        if not w.exists() or nrows(d / "results.csv") < 100:
            continue
        try:
            args = yaml.safe_load(a.read_text())
        except Exception:
            continue
        model, data = str(args.get("model", "")), str(args.get("data", ""))
        det = "rtdetr" if "rtdetr" in model else ("yolov8s" if "yolov8s" in model else None)
        if "mix_clear_fogall" in data: cfg = "mix_all"
        elif "fcs_all" in data: cfg = "fog_all"
        elif "fcs_b0.02" in data or "foggy_cs" in data: cfg = "fog_b002"
        elif "cityscapes_yolo" in data: cfg = "source"
        else: cfg = None
        if det is None or cfg is None or args.get("epochs") != 100 or args.get("imgsz") != 640:
            continue
        if args.get("batch") != (16 if det == "rtdetr" else 32):
            continue
        key = (f"{det}_{cfg}", int(args.get("seed") or 0))
        if key in found and found[key].stat().st_mtime > w.stat().st_mtime:
            continue
        found[key] = w
    return {f"{c}_s{s}": (c, s, w) for (c, s), w in sorted(found.items())}
