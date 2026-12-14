"""
Open-source literature search for the fog/adverse-weather UDA detection study (item 9c).

Sources (all free, no institutional access needed):
  - OpenAlex   https://api.openalex.org   (broad coverage, abstracts, citation links)
  - arXiv API  http://export.arxiv.org/api
  - Forward citations of seed papers via OpenAlex (filter=cites:)

Run:    python lit_search_v2.py you@example.com      (SOURCES=arxiv,s2 python ... to skip OpenAlex)
Output: lit_out/records_all.csv   one row per (record, query), de-duplication done later
        lit_out/records_unique.csv  de-duplicated records with keyword flag
        lit_out/search_log.json   date, query strings and counts (needed for the flow description)

Optional: set OPENALEX_API_KEY in the environment if OpenAlex asks for a key.
Only the Python standard library is used.
"""
import csv, json, os, re, sys, time, datetime, urllib.parse, urllib.request, urllib.error
import xml.etree.ElementTree as ET

MAILTO = sys.argv[1] if len(sys.argv) > 1 else "your_email@example.com"
API_KEY = os.environ.get("OPENALEX_API_KEY", "")
FROM_DATE, TO_DATE = "2018-01-01", datetime.date.today().isoformat()
OUT = "lit_out"
PER_QUERY = 400          # top results kept per OpenAlex query (relevance order)

OA_QUERIES = [
    "domain adaptive object detection fog",
    "unsupervised domain adaptation object detection foggy weather",
    "object detection haze domain adaptation",
    "domain adaptive object detection adverse weather",
    "cross-domain object detection foggy scenes",
    "mean teacher object detection foggy weather",
    "source-free object detection adverse weather",
    "test-time adaptation object detection fog",
    "transformer domain adaptive object detection weather",
    "real-world foggy object detection RTTS",
    "Foggy Cityscapes domain adaptation detection",
    "YOLO domain adaptation fog haze",
    "object detection real fog unlabeled hazy images adaptation",
]
ARXIV_QUERIES = [
    '(abs:"object detection" OR abs:detector) AND (abs:fog OR abs:foggy OR abs:haze OR abs:"adverse weather") AND (abs:"domain adaptation" OR abs:"domain adaptive" OR abs:"source-free" OR abs:"test-time")',
    '(ti:detection OR ti:detector) AND (ti:fog OR ti:foggy OR ti:haze OR ti:weather) AND (ti:adaptation OR ti:adaptive OR ti:domain)',
    '(abs:"object detection") AND (abs:RTTS OR abs:"Foggy Cityscapes" OR abs:"Foggy Driving")',
]
SEED_TITLES = [
    "Unsupervised domain adaptation of object detectors: a survey",
    "Foggy-Aware Teacher: An Unsupervised Domain Adaptive Learning Framework for Object Detection in Foggy Scenes",
    "Revisiting Domain-Adaptive Object Detection in Adverse Weather by the Generation and Composition of High-Quality Pseudo-Labels",
    "Prior-based Domain Adaptive Object Detection for Hazy and Rainy Conditions",
    "Image-Adaptive YOLO for Object Detection in Adverse Weather Conditions",
]

DET = re.compile(r"object detect|detector|detection", re.I)
WX = re.compile(r"\bfog|haze|hazy|adverse weather|bad weather|weather", re.I)
ADAPT = re.compile(r"adapt|domain|transfer|teacher|self-training|pseudo|generaliz|robust|source-free|test-time", re.I)


def get(url, tries=3, headers=None):
    for k in range(tries):
        try:
            h = {"User-Agent": f"lit-search ({MAILTO})"}
            h.update(headers or {})
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            wait = 10 * (k + 1) if e.code == 429 else 2 ** (k + 1)
            print(f"  retry {k + 1}/{tries}: HTTP {e.code}", flush=True)
            time.sleep(wait)
        except Exception as e:
            print(f"  retry {k + 1}/{tries}: {type(e).__name__}: {str(e)[:100]}", flush=True)
            time.sleep(2 ** (k + 1))
    return None


def abstract_from_index(inv):
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def oa_url(params):
    params = dict(params, mailto=MAILTO)
    if API_KEY:
        params["api_key"] = API_KEY
    return "https://api.openalex.org/works?" + urllib.parse.urlencode(params)


SELECT = "id,doi,title,publication_year,primary_location,type,cited_by_count,abstract_inverted_index,open_access"


def oa_rows(items, source, query):
    rows = []
    for w in items:
        loc = w.get("primary_location") or {}
        src = (loc.get("source") or {}).get("display_name", "")
        rows.append(dict(source=source, query=query, id=w.get("id", ""),
                         doi=(w.get("doi") or "").replace("https://doi.org/", "").lower(),
                         title=w.get("title") or "", year=w.get("publication_year") or "",
                         venue=src, type=w.get("type") or "", cited_by=w.get("cited_by_count") or 0,
                         oa_url=(w.get("open_access") or {}).get("oa_url") or "",
                         abstract=abstract_from_index(w.get("abstract_inverted_index"))))
    return rows


def openalex_search(query):
    rows, cursor = [], "*"
    while len(rows) < PER_QUERY and cursor:
        url = oa_url({"search": query, "filter": f"from_publication_date:{FROM_DATE},to_publication_date:{TO_DATE}",
                      "per-page": 200, "cursor": cursor, "select": SELECT})
        raw = get(url)
        if raw is None:
            return None if not rows else rows[:PER_QUERY]
        d = json.loads(raw)
        rows += oa_rows(d.get("results", []), "openalex", query)
        cursor = (d.get("meta") or {}).get("next_cursor")
        time.sleep(0.2)
    return rows[:PER_QUERY]


def resolve_seed(title):
    raw = get(oa_url({"search": title, "per-page": 1, "select": "id,title,publication_year"}))
    if raw:
        res = json.loads(raw).get("results", [])
        if res:
            return res[0]["id"], res[0].get("title"), res[0].get("publication_year")
    return None, None, None


def forward_citations(seed_id, label):
    rows, cursor = [], "*"
    short = seed_id.rsplit("/", 1)[-1]
    while cursor:
        url = oa_url({"filter": f"cites:{short},from_publication_date:{FROM_DATE}", "per-page": 200,
                      "cursor": cursor, "select": SELECT})
        raw = get(url)
        if raw is None:
            break
        d = json.loads(raw)
        rows += oa_rows(d.get("results", []), "openalex-cites", f"cites: {label[:60]}")
        cursor = (d.get("meta") or {}).get("next_cursor")
        time.sleep(0.2)
    return rows


def arxiv_search(q, max_results=300):
    rows = []
    date = f"submittedDate:[201801010000 TO {TO_DATE.replace('-', '')}2359]"
    for start in range(0, max_results, 100):
        params = {"search_query": f"({q}) AND {date}", "start": start, "max_results": 100,
                  "sortBy": "relevance"}
        raw = get("http://export.arxiv.org/api/query?" + urllib.parse.urlencode(params))
        if raw is None:
            break
        ns = {"a": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(raw)
        entries = root.findall("a:entry", ns)
        for e in entries:
            link = e.findtext("a:id", "", ns)
            rows.append(dict(source="arxiv", query=q[:80], id=link, doi="",
                             title=" ".join((e.findtext("a:title", "", ns) or "").split()),
                             year=(e.findtext("a:published", "", ns) or "")[:4], venue="arXiv", type="preprint",
                             cited_by="", oa_url=link.replace("/abs/", "/pdf/"),
                             abstract=" ".join((e.findtext("a:summary", "", ns) or "").split())))
        if len(entries) < 100:
            break
        time.sleep(3)
    return rows


def keyword_flag(r):
    text = f"{r['title']} {r['abstract']}"
    return bool(DET.search(text) and WX.search(text) and ADAPT.search(text))


def dedupe(rows):
    seen, out = {}, []
    for r in rows:
        key = r["doi"] or norm_title(r["title"])
        if not key:
            continue
        if key in seen:
            seen[key]["found_by"].add(r["source"] + ":" + r["query"][:40])
            continue
        r = dict(r, found_by={r["source"] + ":" + r["query"][:40]})
        seen[key] = r
        out.append(r)
    # second pass: same normalized title with different DOIs (preprint vs published)
    by_title, final = {}, []
    for r in out:
        nt = norm_title(r["title"])
        if nt in by_title:
            by_title[nt]["found_by"] |= r["found_by"]
            continue
        by_title[nt] = r
        final.append(r)
    return final


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "found_by": "; ".join(sorted(r["found_by"])) if "found_by" in r else ""})


S2_KEY = os.environ.get("S2_API_KEY", "")
S2_FIELDS = "title,abstract,year,venue,externalIds,openAccessPdf,citationCount"
S2_BASE = "https://api.semanticscholar.org/graph/v1"


def s2_get(path, params):
    url = S2_BASE + path + "?" + urllib.parse.urlencode(params)
    raw = get(url, headers={"x-api-key": S2_KEY} if S2_KEY else None)
    time.sleep(1.1)
    return json.loads(raw) if raw else None


def s2_rows(items, query):
    rows = []
    for p in items:
        if not p:
            continue
        ext = p.get("externalIds") or {}
        rows.append(dict(source="semanticscholar", query=query, id="S2:" + str(p.get("paperId", "")),
                         doi=(ext.get("DOI") or "").lower(), title=p.get("title") or "",
                         year=p.get("year") or "", venue=p.get("venue") or "", type="",
                         cited_by=p.get("citationCount") or 0,
                         oa_url=(p.get("openAccessPdf") or {}).get("url") or "",
                         abstract=p.get("abstract") or ""))
    return rows


def s2_search(query, cap=300):
    rows = []
    for offset in range(0, cap, 100):
        d = s2_get("/paper/search", {"query": query, "year": f"2018-{TO_DATE[:4]}", "limit": 100,
                                       "offset": offset, "fields": S2_FIELDS})
        if d is None:
            return None if not rows else rows
        rows += s2_rows(d.get("data", []), query)
        if "next" not in d:
            break
    return rows


def s2_seed(title):
    d = s2_get("/paper/search/match", {"query": title, "fields": "title,year"})
    if d and d.get("data"):
        p = d["data"][0]
        return p.get("paperId"), p.get("title"), p.get("year")
    return None, None, None


def s2_cited_by(pid, label):
    rows, offset = [], 0
    while True:
        d = s2_get(f"/paper/{pid}/citations", {"fields": S2_FIELDS, "limit": 1000, "offset": offset})
        if d is None:
            break
        rows += s2_rows([c.get("citingPaper") for c in d.get("data", [])], "S2 cites: " + label[:60])
        if "next" not in d:
            break
        offset = d["next"]
    return [r for r in rows if str(r["year"]) >= "2018"]


def main():
    sources = os.environ.get("SOURCES", "openalex,arxiv,s2").split(",")
    os.makedirs(OUT, exist_ok=True)
    log = {"run_date": datetime.date.today().isoformat(), "from": FROM_DATE, "to": TO_DATE,
           "per_query_cap": PER_QUERY, "sources_requested": sources, "openalex": {}, "arxiv": {},
           "semanticscholar": {}, "seeds": {}}
    allrows = []
    if "openalex" in sources:
        fails = 0
        for q in OA_QUERIES:
            rows = openalex_search(q)
            if rows is None:
                fails += 1
                print(f"OpenAlex  FAILED  {q}", flush=True)
                log["openalex"][q] = "failed"
                if fails >= 2:
                    print("OpenAlex appears to be down; skipping the rest of OpenAlex.", flush=True)
                    log["openalex"]["skipped_rest"] = True
                    break
                continue
            fails = 0
            print(f"OpenAlex  {len(rows):4d}  {q}", flush=True)
            log["openalex"][q] = len(rows)
            allrows += rows
        if not log["openalex"].get("skipped_rest"):
            for t in SEED_TITLES:
                sid, found, yr = resolve_seed(t)
                if not sid:
                    print(f"OpenAlex seed not resolved: {t[:70]}", flush=True)
                    log["seeds"]["openalex: " + t] = {"resolved": None}
                    continue
                rows = forward_citations(sid, t)
                print(f"OA cited-by {len(rows):4d}  {t[:60]}", flush=True)
                log["seeds"]["openalex: " + t] = {"resolved": sid, "matched_title": found, "citing": len(rows)}
                allrows += rows
    if "arxiv" in sources:
        for q in ARXIV_QUERIES:
            rows = arxiv_search(q)
            print(f"arXiv     {len(rows):4d}  {q[:70]}", flush=True)
            log["arxiv"][q] = len(rows)
            allrows += rows
    if "s2" in sources:
        fails = 0
        for q in OA_QUERIES:
            rows = s2_search(q)
            if rows is None:
                fails += 1
                print(f"S2        FAILED  {q}", flush=True)
                log["semanticscholar"][q] = "failed"
                if fails >= 2:
                    print("Semantic Scholar appears unavailable; skipping the rest.", flush=True)
                    break
                continue
            fails = 0
            print(f"S2        {len(rows):4d}  {q}", flush=True)
            log["semanticscholar"][q] = len(rows)
            allrows += rows
        for t in SEED_TITLES:
            pid, found, yr = s2_seed(t)
            if not pid:
                print(f"S2 seed not resolved: {t[:70]}", flush=True)
                log["seeds"]["s2: " + t] = {"resolved": None}
                continue
            rows = s2_cited_by(pid, t)
            print(f"S2 cited-by {len(rows):4d}  {t[:60]} -> '{(found or '')[:45]}' ({yr})", flush=True)
            log["seeds"]["s2: " + t] = {"resolved": pid, "matched_title": found, "year": yr, "citing": len(rows)}
            allrows += rows
    cols = ["source", "query", "id", "doi", "title", "year", "venue", "type", "cited_by", "oa_url", "abstract"]
    write_csv(f"{OUT}/records_all.csv", allrows, cols)
    uniq = dedupe(allrows)
    for r in uniq:
        r["kw_pass"] = keyword_flag(r)
    log["records_total"] = len(allrows)
    log["records_unique"] = len(uniq)
    log["unique_keyword_pass"] = sum(r["kw_pass"] for r in uniq)
    write_csv(f"{OUT}/records_unique.csv", uniq, cols + ["kw_pass", "found_by"])
    json.dump(log, open(f"{OUT}/search_log.json", "w"), indent=1)
    print(f"\nTotal rows {len(allrows)}, unique {len(uniq)}, keyword-pass {log['unique_keyword_pass']}")
    print(f"Wrote {OUT}/records_all.csv, records_unique.csv, search_log.json")


if __name__ == "__main__":
    main()
