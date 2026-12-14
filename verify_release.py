"""Validate released numerical tables without GPUs or datasets."""
import csv, statistics
from pathlib import Path
P=Path(__file__).resolve().parent

def rows(p):
    with (P/p).open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def table(n): return rows("results/tables/"+n+".csv")
v=table("val_all"); b=table("point_map")
k=lambda r:(r["tag"],r["set"])
V={k(r):float(r["map50"]) for r in v}; B={k(r):float(r["map50"]) for r in b}
assert len(v)==len(b)==len(V)==len(B)==259 and V.keys()==B.keys()
assert len({r["tag"] for r in v})==37 and len({r["set"] for r in v})==7
err=[abs(V[x]-B[x]) for x in V]
assert len(table("ci_conditions"))==91 and len(table("pairs"))==91
assert len(table("dcp_eval_original"))==42
for r in table("ci_conditions"):
    vals=[float(x["map50"]) for x in b if (x["cond"],x["set"])==(r["cond"],r["set"])]
    assert len(vals)==int(r["n_seeds"])
    assert abs(statistics.mean(vals)-float(r["map50_mean"]))<=0.011
    if len(vals)>1: assert abs(statistics.stdev(vals)-float(r["seed_sd"]))<=0.011
u=rows("results/overlap/urhi_duplicates_final.csv")
clean={x.strip() for x in (P/"results/overlap/urhi_clean_3508_filelist.txt").read_text().splitlines() if x.strip()}
assert len(u)==4809 and len(clean)==3508
strict={r["urhi"] for r in u if r["strict_dup"]=="True"}; loose={r["urhi"] for r in u if r["loose_dup"]=="True"}
assert len(strict)==1091 and len(loose)==1295 and not clean & loose
assert len({r["urhi"] for r in u}-clean-loose)==6
assert len(rows("literature_audit/screening_register.csv"))==836
assert len(rows("literature_audit/core_evidence.csv"))==42
print(f"37 checkpoints × 7 datasets: {len(v)} results")
print(f"Validator–rescored mean absolute difference: {statistics.mean(err):.4f} pp; maximum: {max(err):.2f} pp")
print("91 condition intervals; 91 contrasts; 42 DCP results; 3,508 filtered URHI images")
print("Released table checks passed (not a rerun of training or bootstrap).")
