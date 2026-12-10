"""One researcher, all their papers: cross-paper figure reuse from the journals' original figure files.
Every work of the person in any author position (OpenAlex, 1995-2025) -> PMCID (NCBI idconv) -> the figure files listed under the
newest version prefix of that PMCID in the PMC open-access bucket (pmc-oa-opendata, anonymous) -> one figure-only PDF per paper
(one page per figure, image embedded unchanged at 1 px = 1 pt) so img_index.py runs as it is -> build with four copies of every
region (as published, mirrored, contrast-inverted, both) and query. Supplementary files are skipped.
Person ids are OpenAlex author ids (A123...) when works come from the API, or the snapshot's integer ids with $SA_DSN.
Out: $SA_DATA/ad_lab/<person_id>/{works.json, figs/<PMCID>/<file>, pdf/<PMCID>.pdf}; index $SA_DATA/imgindex/lab_<person_id>.
batch: per person fetch, pack, build, query; then the packed PDFs and descriptor files are deleted (regenerable with pack + build)
and matches.json is kept.
Usage: ad_lab.py fetch <person_id> | pack <person_id> | status <person_id> | batch <person_id> [...] | batch --file ids.txt"""
import sys, json, time, re, pathlib, urllib.parse
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from common import get, conn, DATA
B = 'https://pmc-oa-opendata.s3.amazonaws.com/'
FIG = re.compile(r'\.(jpe?g|png|gif|tiff?)$', re.I)
SKIP = re.compile(r'ESM|supp|_S\d|\.sd\d|-s\d{3}|mmc\d|media-\d', re.I)


def D(pid): d = DATA / 'ad_lab' / str(pid); (d / 'figs').mkdir(parents=True, exist_ok=True); (d / 'pdf').mkdir(exist_ok=True); return d


def works_api(pid):
    """Works from the OpenAlex API, page by page (anonymous; set $OPENALEX_API_KEY to use your own free key)."""
    import os, urllib.parse as up
    R, page = [], 1
    while True:
        q = {'filter': f'author.id:{pid},publication_year:1995-2025,type:article|letter|review', 'per-page': 200, 'page': page,
             'select': 'id,doi,publication_year,title'}
        if os.environ.get('OPENALEX_API_KEY'): q['api_key'] = os.environ['OPENALEX_API_KEY']
        r = json.loads(get('https://api.openalex.org/works?' + up.urlencode(q)) or b'{}'); time.sleep(0.2)
        res = r.get('results') or []
        R += [(x['id'].rsplit('/', 1)[-1], x['doi'].lower().replace('https://doi.org/', ''), x['publication_year'], x['title'])
              for x in res if x.get('doi')]
        if len(res) < 200: return R
        page += 1


def works(pid):
    c = conn()
    R = works_api(pid) if c is None else c.execute("""select w.work_id, lower(replace(w.doi, 'https://doi.org/', '')), w.pub_year, w.title from authorship a join work w using (work_id)
        where a.person_id = %s and w.doi is not null and w.pub_year between 1995 and 2025 and w.work_type in ('article', 'letter', 'review')""", (int(pid),)).fetchall()
    dois = [r[1] for r in R]; pm = {}
    for i in range(0, len(dois), 150):
        q = urllib.parse.urlencode(dict(format='json', ids=','.join(dois[i:i + 150])))
        r = json.loads(get('https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?' + q) or b'{}', strict=False); time.sleep(0.4)
        pm.update({x['doi'].lower(): x['pmcid'] for x in r.get('records', []) if x.get('pmcid')})
    return [dict(work_id=r[0], doi=r[1], year=r[2], title=r[3], pmcid=pm.get(r[1])) for r in R]


def listing(pmcid):
    """Keys under the newest version prefix of this PMCID in the bucket."""
    x = get(B + '?' + urllib.parse.urlencode({'list-type': 2, 'prefix': pmcid + '.'}))
    keys = re.findall(r'<Key>([^<]+)</Key>', (x or b'').decode())
    if not keys: return []
    v = max(int(k.split('/')[0].split('.')[1]) for k in keys)
    return [k for k in keys if k.startswith(f'{pmcid}.{v}/')]


def fetch(pid):
    d = D(pid); f = d / 'works.json'
    W = json.load(open(f)) if f.exists() else works(pid)
    json.dump(W, open(f, 'w'), indent=1)
    todo = [w for w in W if w['pmcid'] and 'figs' not in w]
    print(len(W), 'works,', sum(1 for w in W if w['pmcid']), 'in PMC,', len(todo), 'to list', flush=True)
    for i, w in enumerate(todo):
        ks = [k for k in listing(w['pmcid']) if FIG.search(k) and not SKIP.search(k.split('/')[-1])]
        od = d / 'figs' / w['pmcid']; od.mkdir(exist_ok=True); got = []
        for k in ks:
            p = od / k.split('/')[-1]
            if not p.exists():
                b = get(B + k)
                if not b: continue
                p.write_bytes(b)
            got.append(p.name)
        w['figs'] = got
        if i % 25 == 0: json.dump(W, open(f, 'w'), indent=1); print(i, w['pmcid'], len(got), flush=True)
    json.dump(W, open(f, 'w'), indent=1); status(pid)


def pack(pid, out_dir=None):
    """One PDF per paper, one page per figure (image inserted at native pixel size, 1 px = 1 pt)."""
    import pymupdf
    from PIL import Image
    d = D(pid); n = 0; out_dir = pathlib.Path(out_dir) if out_dir else d / 'pdf'
    for od in sorted((d / 'figs').iterdir()):
        out = out_dir / f'{od.name}.pdf'
        fs = sorted(p for p in od.iterdir() if FIG.search(p.name))
        if out.exists() or not fs: continue
        doc = pymupdf.open()
        for p in fs:
            try: im = Image.open(p); w, h = im.size
            except Exception: continue
            if min(w, h) < 120: continue                           # icons, equation images, thumbnails
            if p.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                q = p.with_suffix('.png'); im.convert('RGB').save(q); p = q
            # margins: img_forensics.regions skips images covering > 70% of a page and boxes repeated on several pages (logos),
            # so each figure sits at 64% of its page, offset by the page number
            k = len(doc); pg = doc.new_page(width=w * 1.25 + k, height=h * 1.25 + k)
            pg.insert_image(pymupdf.Rect(w * 0.1 + k, h * 0.1 + k, w * 1.1 + k, h * 1.1 + k), filename=str(p))
        if len(doc): doc.save(out); n += 1
    print('packed', n)


def status(pid):
    d = D(pid); W = json.load(open(d / 'works.json'))
    print(len(W), 'works;', sum(1 for w in W if w['pmcid']), 'PMC;', sum(1 for w in W if w.get('figs')), 'with figures;',
          sum(len(w.get('figs') or []) for w in W), 'figure files;', len(list((d / 'pdf').glob('*.pdf'))), 'packed')


def batch(order):
    """Full screen for each person id: fetch, pack, build (with mirrored and inverted copies), query; then delete the bulky files."""
    import subprocess, shutil
    IX = DATA / 'imgindex'; sc = str(pathlib.Path(__file__).with_name('img_index.py')); py = sys.executable
    for pid in order:
        if (IX / f'lab_{pid}' / 'matches.json').exists(): continue
        print(time.strftime('%m-%d %H:%M'), pid, flush=True)
        fetch(pid); pack(pid)
        r = subprocess.run([py, '-u', sc, 'build', f'lab_{pid}', '--invert', str(D(pid) / 'pdf')], capture_output=True, text=True)
        r2 = subprocess.run([py, '-u', sc, 'query', f'lab_{pid}'], capture_output=True, text=True)
        print((r.stdout + r2.stdout).strip().splitlines()[-1:] or r2.stderr[-300:], flush=True)
        if (IX / f'lab_{pid}' / 'matches.json').exists():
            for f in (IX / f'lab_{pid}').glob('*.pt'): f.unlink()
            shutil.rmtree(D(pid) / 'pdf', ignore_errors=True)


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); sys.exit(0)
    a = sys.argv[2:]
    if sys.argv[1] == 'batch': batch(open(a[1]).read().split() if a[:1] == ['--file'] else a)
    else: {'fetch': fetch, 'pack': pack, 'status': status}[sys.argv[1]](a[0])
