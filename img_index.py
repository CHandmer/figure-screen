"""Cross-paper figure reuse: one GPU descriptor index over every figure of every paper we hold, queried all against all.
Per-paper tools (img_forensics.py, plot_forensics.py) only see repeats inside one PDF; most image fraud recycles a micrograph, blot
or spectrum from the authors' earlier papers. Two channels, kept apart:
  photo   photo-like keypoints from img_forensics.py, mirrored copies too
  plot    curve-ink keypoints from plot_forensics.py (text, axes and markers removed)
Matching: each unmirrored descriptor against all descriptors of other papers in its channel (cosine on RootSIFT, fp16 on the GPU).
The usual ratio test fails across a corpus (content reused in three papers has two true nearest neighbours), so a match is kept when
it is clearly closer than the crowd: distance < CROWD x the distance to the 16th nearest neighbour from other papers. Boilerplate
(publisher logos, licence badges, journal banners) is close to many papers at once and fails that test. Each (region, region, mirror)
group is then verified with RANSAC as in the per-paper tools.
Above BRUTE_MAX descriptors per channel the search runs inside IVF cells (spherical k-means on the GPU) with the same crowd test and
verification.
Usage: img_index.py build <name> [--invert] [--k N] [--shard i/n] <pdf_dir> [...]    descriptors (N keypoints per region, default PER_REGION) to $SA_DATA/imgindex/<name>/<pdf stem>.pt
       img_index.py query <name> [--invert-only]                          writes $SA_DATA/imgindex/<name>/matches.json
       img_index.py sheet <name> <out.png> [n]"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[v] = '1'
import sys, json, time, pathlib, collections
import numpy as np, pymupdf, cv2, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import img_forensics as IF, plot_forensics as PF
from img_forensics import DEV, FR
IX = FR / 'imgindex'
PER_REGION = 4000      # strongest keypoints kept per region and channel
CROWD = 0.7
KNN = 16
FAN_MAX = 10
MIN_INL = {'photo': 15, 'plot': 25}

@torch.no_grad()
def build_one(pdf, per_region=PER_REGION, invert=False):
    """Copy flag m per keypoint: bit 1 = left-right mirrored, bit 2 = contrast inverted (a negative: 255 - grey). A negative reverses
    every gradient, so SIFT on the original cannot match it; with invert the photo channel also holds inverted and inverted-mirrored
    copies. The texture test always runs on the uninverted pixels (same geometry), so a dark fluorescence field is judged as it is."""
    doc = pymupdf.open(pdf); regs, K, D = [], [], []
    for pn, r in IF.regions(doc):                        # photo channel
        a = IF.render(doc, pn, r); k = len(regs); regs.append(dict(ch='photo', page=pn + 1, rect=[round(v, 1) for v in r], shape=a.shape))
        for m in ((0, 1, 2, 3) if invert else (0, 1)):
            b = a[:, ::-1].copy() if m & 1 else a
            xy, sc, de = IF.feats(255 - b if m & 2 else b); ok = IF.textured(b, xy, sc); xy, de = xy[ok][:per_region], de[ok][:per_region]
            if not len(de): continue
            x = (b.shape[1] - 1 - xy[:, 0]) if m & 1 else xy[:, 0]
            K.append(torch.stack([torch.full_like(x, k), torch.full_like(x, m), x, xy[:, 1]], 1)); D.append(de)
    for pn, r in PF.figures(doc):                        # plot channel
        a, s = PF.render(doc, pn, r); c = PF.curve_ink(a)
        if (c < 200).sum() < 200: continue
        k = len(regs); regs.append(dict(ch='plot', page=pn + 1, rect=[round(v, 1) for v in r], shape=c.shape, scale=s))
        xy, de = PF.feats(c); xy, de = xy[:per_region], de[:per_region]
        if len(de): K.append(torch.stack([torch.full_like(xy[:, 0], k), torch.zeros_like(xy[:, 0]), xy[:, 0], xy[:, 1]], 1)); D.append(de)
    K = torch.cat(K).cpu() if K else torch.zeros(0, 4); D = torch.cat(D).half().cpu() if D else torch.zeros(0, 128, dtype=torch.half)
    return dict(regions=regs, K=K, D=D)

def build(name, dirs, per_region=PER_REGION, shard=(0, 1), invert=False):
    od = IX / name; od.mkdir(parents=True, exist_ok=True); t0 = time.time(); n = 0
    pdfs = sorted(p for d in dirs for p in pathlib.Path(d).glob('*.pdf'))[shard[0]::shard[1]]
    for p in pdfs:
        f = od / f'{p.stem}.pt'
        if f.exists(): continue
        try: r = build_one(p, per_region, invert)
        except Exception as e: print('ERR', p.name, str(e)[:100], flush=True); continue
        r['pdf'] = str(p); torch.save(r, f); n += 1
        if n % 25 == 0: print(n, '/', len(pdfs), round(time.time() - t0), 's', flush=True)
    print('built', n, 'in', round(time.time() - t0), 's')

BRUTE_MAX = 6_000_000   # descriptors per channel searched all against all; above this, IVF cells
NCELL = 4096
NPROBE = 2              # cells each descriptor is stored in (searched from the nearest)

def crowd(D, P, Q):
    """Pairs (n, 2) of local indices: unmirrored descriptor (Q) -> descriptor of another paper clearly closer than the crowd."""
    out = []
    for c in torch.split(Q.nonzero()[:, 0], max(32, min(384, int(1.5e9 / len(D))))):
        s = D[c] @ D.T                                               # cosine similarity
        s[P[c, None] == P[None, :]] = -2
        v, j = s.topk(min(KNN + 1, len(D)), dim=1); v = v.float()
        d = torch.sqrt((2 - 2 * v).clamp(min=0))
        ok = d[:, :4] < CROWD * d[:, -1:]
        qi, kk = ok.nonzero(as_tuple=True)
        out.append(torch.stack([c[qi], j[qi, kk]], 1))
    return torch.cat(out) if out else torch.zeros(0, 2, dtype=torch.long, device=DEV)

def ivf(D, sub, iters=15, seed=0):
    """The NPROBE nearest of NCELL spherical k-means centroids (trained on a 1M sample) for each descriptor, (N, NPROBE). A descriptor
    is stored in all of them and searched from its nearest, so a copy whose descriptors moved a little across a cell boundary is still
    found; the crowd within a cell is a subset of the true crowd, so the test only gets looser (RANSAC decides)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    X = D[sub[torch.randperm(len(sub), device=DEV, generator=g)[:1_000_000]]].float(); Cn = X[:NCELL].clone()
    for _ in range(iters):
        a = torch.cat([(x @ Cn.T).argmax(1) for x in X.split(65536)])
        Cn = torch.nn.functional.normalize(torch.zeros_like(Cn).index_add_(0, a, X) + 1e-6 * Cn, dim=1)
    Cn = Cn.half()
    return torch.cat([(D[x] @ Cn.T).topk(NPROBE, dim=1).indices for x in sub.split(262144)])

@torch.no_grad()
def query(name, invert_only=False):
    """invert_only: keep only matches in which one side is a contrast-inverted copy (for an index built with --invert, whose plain
    matches were already reported by the earlier run)."""
    od = IX / name; papers = []; Ks, Ds, P, C = [], [], [], []
    for i, f in enumerate(sorted(od.glob('*.pt'))):
        r = torch.load(f); papers.append(dict(stem=f.stem, pdf=r['pdf'], regions=r['regions']))
        if not len(r['D']): continue
        ch = torch.tensor([r['regions'][int(k)]['ch'] == 'plot' for k in r['K'][:, 0]], dtype=torch.int8)
        Ks.append(r['K']); Ds.append(r['D']); P.append(torch.full((len(r['K']),), i, dtype=torch.int32)); C.append(ch)
    K = torch.cat(Ks).to(DEV); Dc = torch.cat(Ds); del Ds
    D = torch.empty(Dc.shape, dtype=torch.half, device=DEV)          # normalised in chunks: a float copy of 45M rows does not fit
    for i in range(0, len(Dc), 1 << 22): D[i:i + (1 << 22)] = torch.nn.functional.normalize(Dc[i:i + (1 << 22)].to(DEV).float(), dim=1).half()
    del Dc
    P = torch.cat(P).to(DEV); C = torch.cat(C).to(DEV); N = len(D); t0 = time.time()
    print(len(papers), 'papers', N, 'descriptors', flush=True)
    keep = []
    for ch in (0, 1):                                                # channels never match each other: search each on its own
        sub = (C == ch).nonzero()[:, 0]
        if not len(sub): continue
        if len(sub) <= BRUTE_MAX: keep.append(sub[crowd(D[sub], P[sub], K[sub, 1] == 0)])
        else:                                                        # IVF: each descriptor searched only inside its own cell
            top = ivf(D, sub); flat = top.reshape(-1); own = torch.arange(len(flat), device=DEV) % NPROBE == 0
            order = flat.argsort(); b = torch.searchsorted(flat[order], torch.arange(NCELL + 1, device=DEV))
            for c in range(NCELL):
                o = order[b[c]:b[c + 1]]; idx = sub[o // NPROBE]
                if len(idx) > KNN: keep.append(idx[crowd(D[idx], P[idx], (K[idx, 1] == 0) & own[o])])
            print('channel', ch, len(sub), 'descriptors in', NCELL, 'cells', round(time.time() - t0), 's', flush=True)
    M = torch.cat(keep).cpu().numpy(); Kc = K.cpu().numpy(); Pc = P.cpu().numpy()
    import hashlib
    md5 = [hashlib.md5(open(p['pdf'], 'rb').read()).hexdigest() for p in papers]       # one paper stored twice is not reuse
    # figure-only PDFs from ad_lab.pack put every figure at a size-determined spot, so the same figure file in two papers lands in the
    # same box, and a short first figure sits where a masthead would: the publisher-layout tests would drop real reuse
    packed = ['/ad_lab/' in p['pdf'] for p in papers]
    W = works(); wk = [W.get(p['stem'].split('__')[0], p['stem'].split('__')[0]) for p in papers]
    print('candidate matches', len(M), round(time.time() - t0), 's', flush=True)
    groups = collections.defaultdict(list)
    for a, b in M:
        pa, pb = int(Pc[a]), int(Pc[b]); ra, rb = int(Kc[a, 0]), int(Kc[b, 0])
        Ra, Rb = papers[pa]['regions'][ra], papers[pb]['regions'][rb]
        if md5[pa] == md5[pb] or wk[pa] == wk[pb] or (banner(Ra) and not packed[pa]) or (banner(Rb) and not packed[pb]) or (template(Ra, Rb) and not (packed[pa] and packed[pb])): continue
        if (pa, ra) > (pb, rb): a, b, pa, pb, ra, rb = b, a, pb, pa, rb, ra
        f = int(Kc[a, 1]) | int(Kc[b, 1])
        if invert_only and not f & 2: continue
        groups[(pa, ra, pb, rb, f)].append((a, b))
    out = []
    for (pa, ra, pb, rb, m), ms in groups.items():
        ch = papers[pa]['regions'][ra]['ch']
        if len(ms) < MIN_INL[ch]: continue
        ms = list(set(ms))
        A = np.float32([Kc[a, 2:4] for a, _ in ms]); B = np.float32([Kc[b, 2:4] for _, b in ms])
        if m & 1:  # one side is mirrored: map onto the flipped other side
            w = papers[pb]['regions'][rb]['shape'][1]; B[:, 0] = w - 1 - B[:, 0]
        T, li = cv2.estimateAffine2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=4, maxIters=4000, confidence=0.999)
        if T is None: continue
        inl = li.ravel().astype(bool); n = int(inl.sum())
        if n < MIN_INL[ch]: continue
        sa = np.ptp(A[inl], 0); sb = np.ptp(B[inl], 0)
        if ch == 'photo' and min(sa.min(), sb.min()) < IF.MIN_SPREAD: continue
        if ch == 'plot' and min(sa[0], sb[0]) < PF.MIN_XSPREAD: continue
        sx, sy = float(np.hypot(T[0, 0], T[1, 0])), float(np.hypot(T[0, 1], T[1, 1]))
        if not (0.2 < sx < 5 and 0.2 < sy < 5) or np.linalg.det(T[:, :2]) <= 0: continue
        side = lambda p, r, P_: dict(paper=papers[p]['stem'], page=papers[p]['regions'][r]['page'], rect=papers[p]['regions'][r]['rect'],
                                     box=region_box(papers[p]['regions'][r], P_))
        Bo = B[inl].copy()
        if m & 1: Bo[:, 0] = papers[pb]['regions'][rb]['shape'][1] - 1 - Bo[:, 0]
        out.append(dict(channel=ch, mirror=bool(m & 1), inverted=bool(m & 2), ra=(pa, ra), rb=(pb, rb), inliers=n, matches=len(ms), sx=round(sx, 2), sy=round(sy, 2),
                        a=side(pa, ra, A[inl]), b=side(pb, rb, Bo)))
    # a region verified against many distinct works is boilerplate (badges, banners, stock art). The cut is high on purpose: one
    # image in several papers is what a paper mill looks like, so the count is reported and only very wide fans are dropped
    fan = collections.defaultdict(set)
    for d in out: fan[d['ra']].add(wk[d['rb'][0]]); fan[d['rb']].add(wk[d['ra'][0]])
    for d in out: d['fan'] = max(len(fan[d['ra']]), len(fan[d['rb']])); del d['ra'], d['rb']
    out = [d for d in out if d['fan'] <= FAN_MAX]
    out.sort(key=lambda d: -d['inliers'])
    json.dump(dict(papers=len(papers), descriptors=N, secs=round(time.time() - t0), matches=out), open(od / 'matches.json', 'w'), indent=1)
    print(len(out), 'verified cross-paper matches', round(time.time() - t0), 's')

def works():
    """Optional map from PDF file stem to work id ($SA_DATA/controls.json, list of {key, doi}), so one paper stored under several
    file names counts once. Absent: each file stem is its own work."""
    W = {}
    if not (FR / 'controls.json').exists(): return W
    for c in json.load(open(FR / 'controls.json')):
        _, doi, k = c['key'].rsplit(':', 2) if c['key'].count(':') >= 2 else (None, c['key'], '0')
        W[f"ctl_{doi.replace('/', '_')}_{k}"] = (c.get('doi') or '').lower().replace('/', '_') or None
    return {k: v for k, v in W.items() if v}

def banner(reg):
    """Journal mastheads, society and university logos and footers: full-width images at the top or bottom of a page, and anything
    in the top third of page 1 (A4/letter, points)."""
    x0, y0, x1, y1 = reg['rect']
    return (x1 - x0 > 430 and (y1 < 170 or y0 > 680)) or (reg['page'] == 1 and y1 < 260)

def template(ra, rb):
    """The same box at the same spot in two papers is the publisher's layout (advert pages, badges), not a figure."""
    return max(abs(u - v) for u, v in zip(ra['rect'], rb['rect'])) < 4

def region_box(reg, P_):
    """Matched extent in page points."""
    r = pymupdf.Rect(reg['rect'])
    s = reg.get('scale') or (IF.DPI / 72 / max(1, max(r.width, r.height) * IF.DPI / 72 / IF.MAXSIDE))
    lo, hi = P_.min(0) / s, P_.max(0) / s
    return [round(r.x0 + lo[0]), round(r.y0 + lo[1]), round(r.x0 + hi[0]), round(r.y0 + hi[1])]

def sheet(name, out_png, n=12, matches=None):
    from PIL import Image, ImageDraw
    od = IX / name; ms = matches if matches is not None else json.load(open(od / 'matches.json'))['matches'][:n]
    pdf = {f.stem: torch.load(f)['pdf'] for f in od.glob('*.pt')} if ms else {}; rows = []
    for d in ms:
        ims = []
        for side in ('a', 'b'):
            x = d[side]; doc = pymupdf.open(pdf[x['paper']]); pg = doc[x['page'] - 1]
            pix = pg.get_pixmap(clip=(pymupdf.Rect(x['box']) + (-8, -8, 8, 8)) & pg.rect, dpi=110)
            im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples); im.thumbnail((440, 300)); ims.append(im)
        h = max(i.height for i in ims) + 18; row = Image.new('RGB', (900, h), 'white'); dr = ImageDraw.Draw(row)
        dr.text((4, 2), f"{d['channel']}{' mirror' if d['mirror'] else ''}{' inverted' if d.get('inverted') else ''} inl={d['inliers']} {d['a']['paper'][:38]} p{d['a']['page']} | {d['b']['paper'][:38]} p{d['b']['page']}", fill='black')
        row.paste(ims[0], (0, 18)); row.paste(ims[1], (455, 18)); rows.append(row)
    if not rows: return
    S = Image.new('RGB', (900, sum(x.height + 6 for x in rows)), (200, 200, 200)); y = 0
    for x in rows: S.paste(x, (0, y)); y += x.height + 6
    S.save(out_png)

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); sys.exit(0)
    if sys.argv[1] == 'build':
        a = sys.argv[3:]; k, sh, inv = PER_REGION, (0, 1), False
        while a[0].startswith('--'):
            if a[0] == '--invert': inv = True; a = a[1:]; continue
            if a[0] == '--k': k = int(a[1])
            if a[0] == '--shard': sh = tuple(map(int, a[1].split('/')))
            a = a[2:]
        build(sys.argv[2], a, k, sh, inv)
    elif sys.argv[1] == 'query': query(sys.argv[2], '--invert-only' in sys.argv[3:])
    elif sys.argv[1] == 'sheet': sheet(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 12)
