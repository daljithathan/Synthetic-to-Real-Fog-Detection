import csv, os, random
from pathlib import Path

H = Path.home()
N = 2975
rows = {r["urhi"]: r for r in csv.DictReader(open(H / "step4/urhi_duplicates_final.csv"))}
for name, src in [("urhi_full2975", H / "datasets/urhi_raw/UnannotatedHazyImages"),
                  ("urhi_clean2975", H / "datasets/urhi_clean/images/train")]:
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    pick = random.Random(0).sample(files, N)
    out = H / f"datasets/{name}/images/train"
    out.mkdir(parents=True, exist_ok=True)
    for p in pick:
        d = out / p.name
        if not d.exists():
            os.link(p.resolve(), d)
    strict = sum(rows.get(p.name, {}).get("strict_dup") == "True" for p in pick)
    loose = sum(rows.get(p.name, {}).get("loose_dup") == "True" for p in pick)
    print(f"{name}: {len(list(out.iterdir()))} images | RTTS duplicates: strict {strict}, loose {loose}")
