"""Copy reproduction sources into an isolated workspace without overwriting files."""
from pathlib import Path
import argparse
p = argparse.ArgumentParser()
p.add_argument("workspace", type=Path)
a = p.parse_args()
root = a.workspace.expanduser().resolve()
if root == Path.home().resolve():
    p.error("Use an isolated workspace, not your existing home directory.")
if root.exists() and any(root.iterdir()):
    p.error("Workspace must be empty.")
repo = Path(__file__).resolve().parent
for src in sorted((repo / "reproduction").rglob("*")):
    if src.is_file():
        dest = root / src.relative_to(repo / "reproduction")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(src.read_text().replace("/home/daljit", str(root)))
for src in sorted((repo / "fat_overlay").rglob("*")):
    if src.is_file():
        dest = root / "fat_overlay" / src.relative_to(repo / "fat_overlay")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(src.read_text().replace("/home/daljit", str(root)))
(root / "final/tables").mkdir(parents=True, exist_ok=True)
(root / "step4").mkdir(parents=True, exist_ok=True)
# Historical eval_all.py uses the old project directory as a write destination.
(root / "uda-adverse-weather-survey/results").mkdir(parents=True, exist_ok=True)
print("Sources staged in", root)
print("Read DATASETS.md and REPRODUCE.md before executing experiments.")
