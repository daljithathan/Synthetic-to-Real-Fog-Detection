#!/usr/bin/env python3
"""Read-only dataset audit. Creates a self-contained HTML review with CSV export."""
import argparse, base64, csv, html, io, json, random
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageOps


def main():
    home = Path.home()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records', type=Path, default=home/'step4/urhi_duplicates_final.csv')
    p.add_argument('--urhi', type=Path, default=home/'datasets/urhi_raw/UnannotatedHazyImages')
    p.add_argument('--rtts', type=Path, default=home/'datasets/rtts_raw/rtts/JPEGImages')
    p.add_argument('--out', type=Path, default=home/'step4/overlap_precision_audit.html')
    a = p.parse_args()
    with a.records.open(newline='') as f:
        rows = list(csv.DictReader(f))
    stems = defaultdict(list)
    for f in sorted(a.rtts.iterdir()):
        if f.suffix.lower() in {'.jpg','.jpeg','.png'}:
            stems[f.stem].append(f.name)
    strict = defaultdict(lambda: defaultdict(set))
    loose_only = {}
    for r in rows:
        u = r['urhi']; h = int(r['pHash_min']); g = int(r['matches']); same = r['same_name'].lower() == 'true'
        links = defaultdict(set)
        if same:
            candidates = stems[Path(u).stem]
            if len(candidates) != 1:
                raise ValueError(f'Expected unique filename counterpart: {u}: {candidates}')
            links[candidates[0]].add('filename')
        if h <= 4: links[r['pHash_rtts']].add(f'hash={h}')
        if g >= 150: links[r['geo_rtts']].add(f'geometry={g}')
        if bool(links) != (r['strict_dup'].lower() == 'true'):
            raise ValueError(f'Strict flag mismatch: {u}')
        for t, rules in links.items(): strict[t][u].update(rules)
        if not links and r['loose_dup'].lower() == 'true':
            candidates = defaultdict(set)
            if h <= 8: candidates[r['pHash_rtts']].add(f'hash={h}')
            if g >= 25: candidates[r['geo_rtts']].add(f'geometry={g}')
            if not candidates: raise ValueError(f'Permissive flag mismatch: {u}')
            loose_only[u] = candidates
    if len(strict) != 1083 or len(loose_only) != 204:
        raise ValueError(f'Unexpected populations: {len(strict)}, {len(loose_only)}')
    rng = random.Random(20261214)
    selected = []
    for t in sorted(rng.sample(sorted(strict), 50)):
        selected.append(('strict_rtts', t, [(u,t,sorted(rules)) for u,rules in sorted(strict[t].items())]))
    for u in sorted(rng.sample(sorted(loose_only), 20)):
        selected.append(('permissive_only_urhi', u, [(u,t,sorted(rules)) for t,rules in sorted(loose_only[u].items())]))
    def img(path):
        with Image.open(path) as src:
            im = ImageOps.exif_transpose(src).convert('RGB')
            im.thumbnail((1000,1000))
            buf = io.BytesIO(); im.save(buf, format='JPEG', quality=88)
        return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
    esc = html.escape
    records=[]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('w', encoding='utf-8') as f:
        f.write('''<!doctype html><html><meta charset="utf-8"><title>Overlap precision audit</title><style>body{font:16px system-ui;max-width:1200px;margin:20px auto;padding:0 16px}article{border-top:1px solid #999;padding:15px 0}.pair{display:flex;gap:16px;margin:15px 0}.pair div{width:49%;overflow-wrap:anywhere}.pair img{width:100%;max-height:600px;object-fit:contain;background:#eee}select,button{font:inherit;padding:8px}header{position:sticky;top:0;background:white;padding:10px;border-bottom:1px solid #ccc}</style><header><b>Overlap precision audit</b> · <span id="progress">0/70 reviewed</span> · <button onclick="save()">Download CSV</button></header><p>For each numbered unit inspect ALL displayed pairs. Select SAME PHOTO if at least one pair depicts the same underlying photograph (including crops, resizing, or edits). Select ALL DISTINCT only if every pair is clearly a different photograph. Select UNCERTAIN otherwise. Similar roads or scenes alone are not sufficient. The first 50 units are randomly sampled flagged RTTS images; the final 20 are randomly sampled permissive-only URHI images. Save partial or final CSV using the button. Keep the page open until saved.</p>''')
        for i,(group,key,pairs) in enumerate(selected,1):
            records.append([i,group,key,json.dumps(pairs,ensure_ascii=False)])
            f.write(f'<article><h3>{i}. {esc(group)} — {esc(key)}</h3>')
            for u,t,rules in pairs:
                f.write(f'<div class="pair"><div>URHI: {esc(u)}<br><img loading="lazy" src="{img(a.urhi/u)}"></div><div>RTTS: {esc(t)}<br><img loading="lazy" src="{img(a.rtts/t)}"></div></div><p>{esc(", ".join(rules))}</p>')
            f.write(f'<label>Decision: <select id="d{i}" onchange="progress()"><option value="">Unreviewed</option><option value="same_photo">Same photo (at least one pair)</option><option value="all_distinct">All pairs distinct</option><option value="uncertain">Uncertain</option></select></label></article>')
        f.write('<script>const rows='+json.dumps(records,ensure_ascii=True).replace('<','\\u003c')+';'+'''function progress(){document.getElementById('progress').textContent=rows.filter(r=>document.getElementById('d'+r[0]).value).length+'/'+rows.length+' reviewed'}function save(){const q=x=>'"'+String(x).replaceAll('"','""')+'"';const csv=[['id','group','sampled_image','candidate_pairs','decision'],...rows.map(r=>[...r,document.getElementById('d'+r[0]).value])].map(r=>r.map(q).join(',')).join('\\r\\n');const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));link.download='overlap_precision_labels.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)}</script></html>''')
    print(f'Created {a.out} ({len(selected)} audit units). Open in a browser and export decisions.')
if __name__=='__main__': main()
