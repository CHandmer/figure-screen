"""Free, deterministic integrity checks over every PMC paper of a list of researchers.
Papers: PMCIDs in $SA_DATA/ad_lab/<person_id>/works.json (written by ad_lab.py fetch) for the person ids in $SA_DATA/people.txt.
Full text = PMC JATS XML from the pmc-oa-opendata bucket (anonymous, free).
Checks per paper (all deterministic, $0):
  stats      statcheck p-value recompute (battery.py), SEM CR/AVE, Carlisle baseline balance (RCT tables)
  grim       GRIM on MMSE/MoCA table means (whole-number scales; n >= 5; merged cells expanded), conservative: a mean fails only if no n' in
             [ceil(0.8 n), n] gives it (covers missing data), so only papers with impossible means for any plausible n flag
  text       tortured phrases (paper-mill), hard LLM residue ("as an AI language model", "regenerate response"), template
             residue/placeholders, hidden reviewer prompts, data-availability class
  record     Retraction Watch notice (retraction / EoC / correction) on the paper itself
  reuse      8-word shingle text recycling between papers of the corpus, outside Methods sections; pairs are classified
             by author overlap (self-recycling vs disjoint authors = potential plagiarism)
Image reuse across papers is screened separately (ad_lab.py). This script prints counts only.
The record and author-overlap columns need $SA_DSN (see common.py); without it they are left empty.
Out: $SA_DATA/screen/{xml/, text/, papers.json, screen.json, reuse.json, summary.json}
Usage: ad_screen.py ids | fetch | run | reuse | summary   (process pool of $SA_WORKERS, default 6; BLAS threads pinned to 1)"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[v] = '1'
import sys, re, json, math, time, zlib, pathlib, collections, concurrent.futures as cf
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import DATA, get, conn
D = DATA / 'screen'; X = D / 'xml'; X.mkdir(parents=True, exist_ok=True)
B = 'https://pmc-oa-opendata.s3.amazonaws.com/'


def xml_path(pc):
    for d in (X,):
        if (d / f'{pc}.xml').exists(): return d / f'{pc}.xml'
    return None


def ids():
    L = open(DATA / 'people.txt').read().split()
    P = {}
    for p in L:
        f = DATA / 'ad_lab' / str(p) / 'works.json'
        if not f.exists(): continue
        for w in json.load(open(f)):
            if w.get('pmcid'):
                e = P.setdefault(w['pmcid'], dict(doi=w.get('doi'), year=w.get('year'), people=[]))
                e['people'].append(p)
    json.dump(P, open(D / 'papers.json', 'w'))
    print('papers', len(P), 'people', len({q for e in P.values() for q in e['people']}))


def fetch_one(pc):
    if xml_path(pc): return 'have'
    for v in (1, 2, 3):
        b = get(f'{B}{pc}.{v}/{pc}.{v}.xml')
        if b and b.lstrip()[:1] == b'<': (X / f'{pc}.xml').write_bytes(b); return 'ok'
        if b is None and v > 1: break
    return 'missing'


def fetch():
    P = json.load(open(D / 'papers.json')); c = collections.Counter(); t0 = time.time()
    with cf.ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(fetch_one, sorted(P))):
            c[r] += 1
            if i % 2000 == 0: print(i, len(P), dict(c), round(time.time() - t0), 's', flush=True)
    print('fetch done', dict(c))


# ---------------------------------------------------------------- GRIM (conservative)
# only scales whose per-person score is a whole number: age is often computed from birth dates and education is recorded in half
# years, both gave false GRIM failures in the 2026-12-07 trial run
INT_ROW = re.compile(r'^\s*(mmse|mini[- ]mental|moca|montreal cognitive)', re.I)
NHEAD = re.compile(r'\(?\b[nN]\s*=\s*(\d{1,4})\b')
MEAN = re.compile(r'(?<![\d.])(\d{1,3}\.\d{1,3})\s*(?:±|\+/-|\(|\[)')


def grim_possible(m, d, n):
    T = m * n
    for t in range(int(math.floor(T)) - 1, int(math.ceil(T)) + 2):
        if abs(round(t / n, d) - m) < 10 ** -(d + 3) or abs(float(f'{t / n + 1e-9:.{d}f}') - m) < 10 ** -(d + 3) or abs(float(f'{t / n - 1e-9:.{d}f}') - m) < 10 ** -(d + 3): return True
    return False


def grim_cell(mean_s, n):
    d = len(mean_s.split('.')[1]); m = float(mean_s)
    lo = max(2, math.ceil(0.8 * n))
    if lo >= 10 ** d: return None                       # every plausible n is untestable
    return any(grim_possible(m, d, k) for k in range(lo, n + 1))


def grid(tb):
    """Table as a rectangular grid: a cell with colspan/rowspan is copied into every slot it covers, so an N header that spans two
    columns lines up with both. None if the rows still disagree in width (malformed spans)."""
    out, carry = [], {}                                   # carry: column -> (text, rows left) from rowspans above
    for tr in tb.iter('tr'):
        row, col = [], 0
        cells = [c for c in tr if c.tag in ('td', 'th')]
        for c in cells:
            while col in carry:
                t, k = carry[col]; row.append(t); carry[col] = (t, k - 1)
                if k - 1 == 0: del carry[col]
                col += 1
            t = ' '.join(''.join(c.itertext()).split())
            cs = int(c.get('colspan') or 1) if (c.get('colspan') or '1').isdigit() else 1
            rs = int(c.get('rowspan') or 1) if (c.get('rowspan') or '1').isdigit() else 1
            for _ in range(min(cs, 50)):
                row.append(t)
                if rs > 1: carry[col] = (t, rs - 1)
                col += 1
        while col in carry:
            t, k = carry[col]; row.append(t); carry[col] = (t, k - 1)
            if k - 1 == 0: del carry[col]
            col += 1
        out.append(row)
    w = collections.Counter(len(r) for r in out if r)
    if not w: return None
    width = w.most_common(1)[0][0]
    return [r for r in out if len(r) == width]


def grim(root):
    out = []
    for tw in root.iter('table-wrap'):
        tb = tw.find('.//table')
        if tb is None: continue
        rows = grid(tb)
        if rows is None: continue
        ns = None
        best = 1                                          # the header row with the most distinct N columns, the later on ties: a
        for r in rows[:4]:                                # spanning "All (n = 100)" above "AD (n = 60) | HC (n = 40)" must lose
            got = [NHEAD.search(c) for c in r]
            k = len({(c, g.group(1)) for c, g in zip(r, got) if g})
            if k >= 2 and k >= best: best = k; ns = [int(g.group(1)) if g else None for g in got]
        if not ns: continue
        lab = ' '.join(''.join(tw.find('label').itertext()).split()) if tw.find('label') is not None else ''
        for r in rows:
            if not r or not INT_ROW.search(r[0]) or len(r) != len(ns): continue
            if re.search(r'onset|duration|at death|range|median|%|months|ratio|change|slope|score\s*change|z-?score', r[0], re.I): continue
            for c, n in zip(r[1:], ns[1:]):
                mm = MEAN.search(c or '')
                if not (mm and n and n >= 5): continue
                ok = grim_cell(mm.group(1), n)
                if ok is not None: out.append(dict(table=lab, row=r[0][:60], cell=c[:40], mean=mm.group(1), n=n, ok=ok))
    return out


# ---------------------------------------------------------------- per paper
def body_text(root):
    """Body text outside Methods/Materials sections, and the full body."""
    from lxml import etree
    body = root.find('.//body')
    if body is None: return '', ''
    full = ' '.join(''.join(body.itertext()).split())
    keep = []
    for sec in body.iterfind('./sec'):
        t = (sec.get('sec-type') or '') + ' ' + ' '.join(''.join(sec.find('title').itertext()).split() if sec.find('title') is not None else [])
        if re.search(r'method|material|procedure|experimental|statistic|supplement', t, re.I): continue
        keep.append(' '.join(''.join(sec.itertext()).split()))
    return (' '.join(keep) if keep else full), full


def one(pc):
    from lxml import etree
    import battery, text_patterns as T; S = T
    f = xml_path(pc)
    if not f: return dict(pmcid=pc, missing=True)
    try: root = etree.parse(str(f), etree.XMLParser(recover=True, huge_tree=True)).getroot()
    except Exception as e: return dict(pmcid=pc, error=str(e)[:100])
    out = dict(pmcid=pc)
    try: out.update({k: v for k, v in battery.one(f).items() if k != 'pmcid'})
    except Exception as e: out['battery_error'] = str(e)[:100]
    try: out['grim'] = grim(root)
    except Exception as e: out['grim_error'] = str(e)[:100]
    nm, full = body_text(root)
    low = full.lower(); n = len(T.WORD.findall(full)) or 1
    out['words'] = n
    out['tortured'] = {p: low.count(p) for p in T.TORTURED if p in low}
    out['llm_hard'] = [full[max(0, m.start() - 80): m.end() + 40] for m in T.LLM_HARD.finditer(full)][:3]
    out['residue'] = [full[max(0, m.start() - 60): m.end() + 30] for m in T.RESIDUE.finditer(full)][:3]
    out['prompt'] = [full[max(0, m.start() - 100): m.end() + 100] for m in S.PROMPT.finditer(full)][:3]
    out['avail'] = 'repository' if S.REPO.search(full) else 'request-only' if S.REQUEST.search(full) else 'statement-no-link' if S.STATEMENT.search(full) else 'none'
    (D / 'text').mkdir(exist_ok=True); (D / 'text' / f'{pc}.txt').write_text(nm)
    return out


def run():
    P = json.load(open(D / 'papers.json')); I = sorted(pc for pc in P if xml_path(pc)); R = []; t0 = time.time()
    with cf.ProcessPoolExecutor(int(os.environ.get('SA_WORKERS', 6))) as ex:
        for i, r in enumerate(ex.map(one, I, chunksize=20)):
            R.append(r)
            if i % 2000 == 0: print(i, len(I), round(time.time() - t0), 's', flush=True)
    # record: Retraction Watch notices on the papers themselves
    c = conn()
    dois = {P[r['pmcid']]['doi'].lower(): r for r in R if P[r['pmcid']].get('doi')}
    for doi, nature, reason in (c.execute('select lower(original_doi), nature, reason from retraction_watch where lower(original_doi) = any(%s)', (list(dois),)) if c else []):
        dois[doi].setdefault('rw', []).append(dict(nature=nature, reason=(reason or '')[:200]))
    json.dump(R, open(D / 'screen.json', 'w'))
    print('screened', len(R), round(time.time() - t0), 's')


# ---------------------------------------------------------------- text recycling
K = 8; MOD = 8; MAXDF = 12; MIN_SHARED = 25


def shingles(t):
    w = re.findall(r'[a-z0-9]+', t.lower()); h = [zlib.crc32(x.encode()) for x in w]; s = set()
    for i in range(len(h) - K + 1):
        v = 0
        for x in h[i:i + K]: v = (v * 1000003 + x) & 0xFFFFFFFFFFFFFFFF
        if v % MOD == 0: s.add(v)
    return s


def reuse():
    P = json.load(open(D / 'papers.json'))
    files = sorted((D / 'text').glob('PMC*.txt')); S = {}
    for f in files:
        t = f.read_text(errors='replace')
        if len(t) > 2000: S[f.stem] = shingles(t)
    df = collections.Counter(h for s in S.values() for h in s)
    inv = collections.defaultdict(list)
    for pc, s in S.items():
        for h in s:
            if df[h] <= MAXDF: inv[h].append(pc)
    pair = collections.Counter()
    for h, L in inv.items():
        if len(L) < 2: continue
        for i in range(len(L)):
            for j in range(i + 1, len(L)): pair[(L[i], L[j])] += 1
    c = conn()
    def authors(pc):
        doi = P[pc].get('doi')
        if not doi or c is None: return set()
        return {r[0] for r in c.execute('select a.person_id from authorship a join work w using(work_id) where w.doi = any(%s) and a.person_id is not null', ([doi, doi.upper(), doi.lower()],))}
    out = []
    for (a, b), n in pair.most_common():
        if n < MIN_SHARED: break
        A, Bs = authors(a), authors(b)
        frac = n / max(1, min(len(S[a]), len(S[b])))
        out.append(dict(a=a, b=b, shared=n, frac=round(frac, 3), overlap_authors=len(A & Bs), disjoint=bool(A and Bs and not (A & Bs)),
                        ya=P[a].get('year'), yb=P[b].get('year')))
    json.dump(out, open(D / 'reuse.json', 'w'), indent=0)
    print('papers', len(S), 'pairs >=', MIN_SHARED, len(out), 'disjoint-author', sum(o['disjoint'] for o in out), 'frac>=0.3', sum(o['frac'] >= 0.3 for o in out))


def summary():
    R = json.load(open(D / 'screen.json')); s = collections.Counter()
    for r in R:
        s['papers'] += 1; st = r.get('stat') or {}
        s['with_stats'] += bool(st.get('n')); s['stat_anti_gross'] += st.get('n_anti_gross', 0) > 0; s['stat_material'] += st.get('n_material', 0) > 0
        g = r.get('grim') or []; s['grim_tested'] += bool(g); s['grim_fail'] += any(x['ok'] is False for x in g)
        k = r.get('carlisle') or {}; s['carlisle_scored'] += bool(k); s['carlisle_similar_p<0.001'] += bool(k) and (k.get('p_similar') or 1) < 0.001
        s['tortured>=2'] += sum(r.get('tortured', {}).values()) >= 2; s['llm_hard'] += bool(r.get('llm_hard')); s['prompt'] += bool(r.get('prompt')); s['residue'] += bool(r.get('residue'))
        for n in r.get('rw', []): s['rw_' + n['nature']] += 1
    if (D / 'reuse.json').exists():
        U = json.load(open(D / 'reuse.json')); s['reuse_pairs'] = len(U); s['reuse_frac>=0.3'] = sum(u['frac'] >= 0.3 for u in U); s['reuse_disjoint'] = sum(u['disjoint'] for u in U)
    json.dump(dict(s), open(D / 'summary.json', 'w'), indent=1); print(json.dumps(dict(s), indent=1))


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); sys.exit(0)
    {'ids': ids, 'fetch': fetch, 'run': run, 'reuse': reuse, 'summary': summary}[sys.argv[1]]()
