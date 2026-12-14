"""
Scan open-access full texts for fog benchmark names (item 9c).

Input : frame_candidates.csv (id, doi, title, year, venue, oa_url, ...)
Output: scan_out/fulltext_scan.csv  one row per paper: status, term counts, short context snippets
        (resumable: rerun the same command and finished papers are skipped)

Run:    python3 fulltext_scan.py frame_candidates.csv you@example.com
Test on one local PDF:  python3 fulltext_scan.py --local paper.pdf
Needs:  pdftotext (poppler) OR the pypdf package (pip install pypdf). Nothing else.
"""
import csv, io, os, re, shutil, subprocess, sys, tempfile, time, urllib.parse, urllib.request

TERMS = {
    "RTTS": r"\bRTTS\b",
    "FoggyDriving": r"Foggy[\s_\-]*Driving",
    "FoggyCityscapes": r"Foggy[\s_\-]*Cityscapes|Cityscapes\s*(?:to|→|->|2)\s*Foggy|Cityscapes-Foggy",
    "VOCFoggy": r"VOC[\s_\-]*Foggy|Foggy[\s_\-]*VOC",
    "URHI_RESIDE": r"\bURHI\b|\bRESIDE\b|unannotated\s+(?:real\s+)?haz",
    "RealFog": r"real[\s\-]*(?:world)?[\s\-]*(?:fog|foggy|haz)",
    "OtherRealFog": r"Foggy\s*Zurich|Foggy\s*Zürich|Seeing\s*Through\s*Fog|SeeingThroughFog|REVIDE|O-?HAZE|I-?HAZE|NH-?HAZE|Fog\s*Wild",
    "OtherWeather": r"\bBDD\s*100K\b|\bACDC\b|Diverse\s+Weather|\bDWD\b|Rain\s*Cityscapes|Rainy\s*Cityscapes|Foggy\s*Cityscapes",
}
SNIP = ["RTTS", "FoggyDriving", "URHI_RESIDE", "RealFog", "OtherRealFog"]
RX = {k: re.compile(v, re.I if k not in ("RTTS", "URHI_RESIDE") else 0) for k, v in TERMS.items()}
MAILTO = "you@example.com"
OUTDIR = "scan_out"


def pdf_to_text(path):
    if shutil.which("pdftotext"):
        try:
            return subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True, timeout=120).stdout.decode("utf-8", "ignore")
        except Exception:
            pass
    try:
        import pypdf
        rd = pypdf.PdfReader(path)
        return "\n".join((p.extract_text() or "") for p in rd.pages)
    except Exception:
        return ""


def strip_references(text):
    ms = list(re.finditer(r"\n\s*(?:references|bibliography|literature cited)\s*\n", text, re.I))
    for m in reversed(ms):
        if m.start() > 0.45 * len(text):
            return text[:m.start()], True
    return text, False


def scan_text(text):
    body, cut = strip_references(re.sub(r"[ \t]+", " ", text))
    counts, snips = {}, {}
    for k, rx in RX.items():
        found = list(rx.finditer(body))
        counts[k] = len(found)
        if k in SNIP and found:
            snips[k] = " || ".join(body[max(0, m.start() - 110):m.end() + 110].replace("\n", " ") for m in found[:3])
    return counts, snips, len(body), cut


def resolve_pdf_url(url):
    u = url.strip()
    m = re.match(r"https?://arxiv\.org/(?:abs|pdf)/([^?#]+?)(?:\.pdf)?$", u)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}.pdf"
    if "openaccess.thecvf.com" in u and u.endswith(".html"):
        return u.replace("/html/", "/papers/").replace(".html", ".pdf")
    return u


def fetch(url, tries=2):
    last = "error"
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"fulltext-scan ({MAILTO})", "Accept": "application/pdf,text/html"})
            with urllib.request.urlopen(req, timeout=45) as r:
                data = r.read(40_000_000)
                return data, r.headers.get("Content-Type", ""), "ok"
        except Exception as e:
            last = f"{type(e).__name__}:{str(e)[:60]}"
            time.sleep(2 * (k + 1))
    return None, "", last


def get_pdf_bytes(url):
    url = resolve_pdf_url(url)
    data, ctype, st = fetch(url)
    if data is None:
        return None, st
    if data[:5] == b"%PDF-" or "pdf" in ctype.lower():
        return data, "ok"
    html = data.decode("utf-8", "ignore")
    m = re.search(r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)', html, re.I)
    if m:
        data2, ctype2, st2 = fetch(urllib.parse.urljoin(url, m.group(1)))
        if data2 and data2[:5] == b"%PDF-":
            return data2, "ok"
    return None, "html_no_pdf"


def process(row):
    data, st = get_pdf_bytes(row["oa_url"])
    if data is None:
        return dict(status=st)
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(data)
        p = f.name
    try:
        text = pdf_to_text(p)
    finally:
        os.unlink(p)
    if len(text) < 2000:
        return dict(status="no_text")
    counts, snips, n, cut = scan_text(text)
    out = dict(status="ok", chars=n, refs_cut=cut)
    out.update({f"n_{k}": v for k, v in counts.items()})
    out.update({f"ctx_{k}": v for k, v in snips.items()})
    return out


def main():
    if sys.argv[1] == "--local":
        text = pdf_to_text(sys.argv[2])
        counts, snips, n, cut = scan_text(text)
        print("chars", n, "refs_cut", cut)
        for k, v in counts.items():
            print(f"{k:16s}{v}")
        for k, v in snips.items():
            print(f"[{k}] {v[:300]}")
        return
    global MAILTO
    MAILTO = sys.argv[2] if len(sys.argv) > 2 else MAILTO
    os.makedirs(OUTDIR, exist_ok=True)
    out_path = f"{OUTDIR}/fulltext_scan.csv"
    rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
    cols = ["id", "doi", "title", "year", "venue", "oa_url", "status", "chars", "refs_cut"] + \
           [f"n_{k}" for k in TERMS] + [f"ctx_{k}" for k in SNIP]
    done = set()
    if os.path.exists(out_path):
        done = {r["id"] for r in csv.DictReader(open(out_path, encoding="utf-8"))}
    new = not os.path.exists(out_path)
    fh = open(out_path, "a", newline="", encoding="utf-8")
    wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    if new:
        wr.writeheader()
    todo = [r for r in rows if r["oa_url"] and r["id"] not in done]
    print(f"{len(rows)} rows, {len(todo)} to scan, {len(done)} already done", flush=True)
    for i, r in enumerate(todo, 1):
        try:
            res = process(r)
        except Exception as e:
            res = dict(status=f"error:{type(e).__name__}")
        wr.writerow({**r, **res})
        fh.flush()
        print(f"{i}/{len(todo)} {res.get('status'):14s} {r['title'][:70]}", flush=True)
        time.sleep(3 if "arxiv.org" in r["oa_url"] else 1)
    print("SCAN DONE", flush=True)


if __name__ == "__main__":
    main()
