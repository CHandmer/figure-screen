"""Contact sheets for eye-checking ad_lab.py matches without the packed PDFs (deleted after each lab). ad_lab.pack puts figure k of a
paper (its figure files sorted, those under 120 px skipped) on page k+1 at offset (0.1w+k, 0.1h+k) at 1 px = 1 pt, so a match box maps
back to pixels of the original file. Each row: paper A crop | paper B crop, with channel, inliers, file names.
Out: $SA_DATA/ad_lab/<pid>/sheets/sheet_NN.png (12 rows each) and index.json (row -> match). Usage: ad_sheet.py [--new] <pid> [...] | all   (--new: only a second run's new or inverted matches, to sheets_new/)"""
import sys, json, pathlib
from PIL import Image, ImageDraw, ImageOps
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ad_lab import FIG
from common import DATA
IX = DATA / 'imgindex'


def figlist(figdir):
    out = []
    for p in sorted(p for p in figdir.iterdir() if FIG.search(p.name)):
        try: w, h = Image.open(p).size
        except Exception: continue
        if min(w, h) < 120: continue
        if p.suffix.lower() not in ('.jpg', '.jpeg', '.png') and p.with_suffix('.png').exists(): continue   # pack's converted copy is listed itself
        out.append(p)
    return out


def packlist(figdir):
    """Page order of a later ad_lab.pack run over the same figs/ directory: the first pack left .png copies of .gif/.tif files beside
    them, so a re-pack lists both (each page then shows the png)."""
    out = []
    for p in sorted(p for p in figdir.iterdir() if FIG.search(p.name)):
        try: w, h = Image.open(p).size
        except Exception: continue
        if min(w, h) < 120: continue
        out.append(p if p.suffix.lower() in ('.jpg', '.jpeg', '.png') else p.with_suffix('.png'))
    return out


def crop(pid, x, repack=False):
    fs = (packlist if repack else figlist)(DATA / 'ad_lab' / pid / 'figs' / x['paper'])
    k = x['page'] - 1; p = fs[k]; im = Image.open(p).convert('RGB'); w, h = im.size
    r = x.get('rect')
    if r and abs((r[2] - r[0]) - w) > 2: raise ValueError(f'page {k + 1} is {w} px wide, rect {r[2] - r[0]:.0f}: page order mismatch')
    ox, oy = w * 0.1 + k, h * 0.1 + k; b = x['box']
    c = im.crop((max(0, b[0] - ox - 6), max(0, b[1] - oy - 6), min(w, b[2] - ox + 6), min(h, b[3] - oy + 6)))
    c.thumbnail((440, 320)); return c, p.name


def new_matches(pid):
    """Matches of a second run (index lab_inv_<pid>, e.g. with --invert or changed filters) that the first run did not report."""
    F = DATA / 'ad_lab' / pid / 'figs'; cache = {}
    def name(x, repack):                     # page numbers differ between the runs (packlist vs figlist), file names do not
        k = (x['paper'], repack)
        if k not in cache: cache[k] = [q.stem for q in (packlist if repack else figlist)(F / x['paper'])]
        L = cache[k]; return (x['paper'], L[x['page'] - 1] if x['page'] <= len(L) else x['page'])
    key = lambda d, r: frozenset([name(d['a'], r), name(d['b'], r)])
    old = {key(d, False) for d in json.load(open(IX / f'lab_{pid}' / 'matches.json'))['matches']}
    return [d for d in json.load(open(IX / f'lab_inv_{pid}' / 'matches.json'))['matches'] if d.get('inverted') or key(d, True) not in old]


def sheets(pid, new=False):
    m = new_matches(pid) if new else json.load(open(IX / f'lab_{pid}' / 'matches.json'))['matches']
    od = DATA / 'ad_lab' / pid / ('sheets_new' if new else 'sheets'); od.mkdir(exist_ok=True); idx = []
    for s in range(0, len(m), 12):
        rows = []
        for i, d in enumerate(m[s:s + 12], s):
            try: (ca, na), (cb, nb) = crop(pid, d['a'], new), crop(pid, d['b'], new)
            except Exception as e: print(pid, i, 'crop failed', e); continue
            if d.get('inverted'): cb = ImageOps.invert(cb)            # shown as a negative so it reads like A; the file itself is not
            hh = max(ca.height, cb.height) + 18; row = Image.new('RGB', (900, hh), 'white'); dr = ImageDraw.Draw(row)
            dr.text((4, 2), f"#{i} {d['channel']}{' mirror' if d['mirror'] else ''}{' INVERTED (B shown as negative)' if d.get('inverted') else ''} inl={d['inliers']}  {d['a']['paper']} {na} | {d['b']['paper']} {nb}", fill='black')
            row.paste(ca, (0, 18)); row.paste(cb, (455, 18)); rows.append(row)
            idx.append(dict(i=i, sheet=s // 12, a=d['a']['paper'], fa=na, b=d['b']['paper'], fb=nb, inliers=d['inliers'], channel=d['channel'],
                            mirror=d['mirror'], inverted=bool(d.get('inverted')), box_a=d['a']['box'], box_b=d['b']['box']))
        if not rows: continue
        H = sum(r.height for r in rows) + 4 * len(rows); S = Image.new('RGB', (900, H), (120, 120, 120)); y = 0
        for r in rows: S.paste(r, (0, y)); y += r.height + 4
        S.save(od / f'sheet_{s // 12:02d}.png')
    json.dump(idx, open(od / 'index.json', 'w'), indent=0)
    return len(m)


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); sys.exit(0)
    new = '--new' in sys.argv; ids = [a for a in sys.argv[1:] if a != '--new']
    if ids == ['all']: ids = sorted(p.name[4:] for p in IX.glob('lab_*') if not p.name.startswith('lab_inv_') and (p / 'matches.json').exists()
                                    and (not new or (IX / f'lab_inv_{p.name[4:]}' / 'matches.json').exists()))
    for pid in ids: print(pid, sheets(pid, new), flush=True)
