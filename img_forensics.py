"""Image duplication forensics with no model calls: copy-move and reuse detection over the figures of a PDF (sin #6).
Works on what a reader sees, not on how the PDF is built: every raster region on a page (merged when regions are stacked or nested,
so an overlaid copy cannot be found by its object structure) is rendered at 200 dpi in grey. SIFT keypoints and descriptors come from
kornia on the GPU, for each region and for its mirror image. All descriptors of a paper are matched at once on the GPU (Lowe ratio
test over the two nearest keypoints that are not the keypoint's own neighbourhood); each (region, region, mirrored?) group of matches
is verified with RANSAC on a similarity transform. A detection is a group with enough inliers spread over enough area:
  dup     the same content in two regions (scaled or cropped allowed)
  mirror  one region holds a left-right flipped copy of (part of) another, or of itself
  clone   one part of a region repeated elsewhere in the same region (copy-move)
Known false-positive sources: periodic structures (lattices, arrays) give several translations and are suppressed; identical labels,
scale bars and insets are kept below the inlier and spread thresholds; reused schematics between related papers are not looked at here.
Usage: img_forensics.py <set> [stem ...]      set: a directory $SA_DATA/<set>/pdf of PDFs; writes $SA_DATA/<set>/imgf/<stem>.json
       img_forensics.py score <set>"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[v] = '1'
import sys, json, time, pathlib, collections
import numpy as np, pymupdf, cv2, torch, kornia
cv2.setNumThreads(1)
sys.path.insert(0, str(pathlib.Path(__file__).parent)); from common import DATA as FR
DEV = 'cuda'
assert torch.cuda.is_available(), 'GPU not available: stop rather than run on the CPU'
DPI = 200; MINPT = 60; MAXSIDE = 1600
RATIO = 0.8          # Lowe ratio
MIN_INL = 15         # RANSAC inliers for a detection
MIN_SPREAD = 60      # px (at 200 dpi, ~7.6 mm): the inliers must cover at least this in both directions on each side
SELF_GAP = 40        # px: a clone must move content at least this far
PANEL_NCC = 0.95     # whole-panel match (aspect-free, 48x48 grey): catches a copy squeezed into another frame, which SIFT loses
_SIFT = {}
def sift(n):
    if n not in _SIFT: _SIFT[n] = kornia.feature.SIFTFeature(num_features=n, upright=False, rootsift=True, device=torch.device(DEV))
    return _SIFT[n]

def regions(doc):
    """Raster regions per page, >= MINPT in both sides, not the whole page, merged when nested or stacked, and dropped when the same
    box recurs on several pages (logos, banners)."""
    boxes = []
    for p in doc:
        rs = [pymupdf.Rect(i['bbox']) & p.rect for i in p.get_image_info()]
        rs = [r for r in rs if r.width >= MINPT and r.height >= MINPT and r.get_area() < 0.7 * p.rect.get_area()]
        rs.sort(key=lambda r: -r.get_area()); keep = []
        for r in rs:
            if any((r & k).get_area() >= 0.6 * r.get_area() for k in keep): continue     # nested or stacked under a larger one
            keep.append(r)
        boxes += [(p.number, r) for r in keep]
    sig = collections.Counter((round(r.x0), round(r.y0), round(r.width), round(r.height)) for _, r in boxes)
    return [(pn, r) for pn, r in boxes if sig[(round(r.x0), round(r.y0), round(r.width), round(r.height))] < 2]

def render(doc, pn, r):
    pix = doc[pn].get_pixmap(clip=r, dpi=DPI, colorspace=pymupdf.csGRAY, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    s = MAXSIDE / max(a.shape)
    return cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else a.copy()

@torch.no_grad()
def feats(img):
    t = torch.from_numpy(img).to(DEV, torch.float32)[None, None] / 255
    n = int(min(6000, max(1500, 2500 * img.size / 1e6)) // 500 * 500)      # keypoints scale with area: a small clone in a big figure
    laf, resp, desc = sift(n)(t)
    xy = kornia.feature.get_laf_center(laf)[0]; sc = kornia.feature.get_laf_scale(laf)[0, :, 0, 0]
    return xy, sc, desc[0]

def photo_like(p):
    """Photographs and micrographs carry sensor noise, so few pixels share one exact grey value; charts, maps, schematics and labels are
    flat fills. Dark pixels (< 16) are left out of the test: fluorescence images sit on near-black backgrounds."""
    if p.size == 0: return False
    v = p[p >= 16]
    if v.size < 0.3 * p.size: return p.std() > 4               # mostly dark: fluorescence, IVIS, dark-field
    return v.std() > 6 and np.bincount(v).max() < 0.2 * v.size

def textured(img, xy, sc):
    """Keep keypoints on photo-like texture only."""
    keep = []
    for (x, y), s in zip(xy.tolist(), sc.tolist()):
        h = max(8, int(s * 2)); keep.append(photo_like(img[max(0, int(y) - h):int(y) + h, max(0, int(x) - h):int(x) + h]))
    return torch.tensor(keep, device=DEV, dtype=torch.bool)

def analyse(pdf):
    doc = pymupdf.open(pdf); R = regions(doc)
    imgs, K = [], []          # K: per keypoint (region, mirrored, x, y in the region's own unflipped coordinates)
    D = []
    for k, (pn, r) in enumerate(R):
        a = render(doc, pn, r); imgs.append(a)
        for m in (0, 1):
            b = a[:, ::-1].copy() if m else a
            xy, sc, de = feats(b)
            ok = textured(b, xy, sc); xy, sc, de = xy[ok], sc[ok], de[ok]
            if not len(de): continue
            x = (b.shape[1] - 1 - xy[:, 0]) if m else xy[:, 0]
            K.append(torch.stack([torch.full_like(x, k), torch.full_like(x, m), x, xy[:, 1], sc], 1)); D.append(de)
    out = dict(pdf=pdf.name, n_regions=len(R), pages=doc.page_count, detections=[])
    if not D: return out
    K = torch.cat(K); D = torch.nn.functional.normalize(torch.cat(D), dim=1)
    if len(D) < 3: return out                                         # nothing to match against
    src = (K[:, 1] == 0).nonzero()[:, 0]          # query with unmirrored keypoints, against everything
    pairs = []
    for c in torch.split(src, 4096):
        dist = torch.cdist(D[c], D)                                   # (n, N)
        same_reg = K[c, 0:1] == K[None, :, 0]
        near = same_reg & ((K[c, 2:3] - K[None, :, 2]) ** 2 + (K[c, 3:4] - K[None, :, 3]) ** 2 < SELF_GAP ** 2)
        dist[near] = 9                                                # own neighbourhood (and own mirror spot) excluded
        v, j = dist.topk(2, largest=False)
        good = v[:, 0] < RATIO * v[:, 1]
        pairs.append(torch.stack([c[good], j[good, 0]], 1))
    P = torch.cat(pairs).cpu().numpy(); Kc = K.cpu().numpy()
    groups = collections.defaultdict(list)
    for a, b in P:
        # coordinates are each region's own, unflipped: a mirror relation is symmetric, so pairs are put in region order
        ra, rb, m = int(Kc[a, 0]), int(Kc[b, 0]), int(Kc[b, 1])
        if ra > rb: a, b, ra, rb = b, a, rb, ra
        groups[(ra, rb, m)].append((a, b))
    for (ra, rb, m), ms in groups.items():
        if len(ms) < MIN_INL: continue
        ms = list({(min(a, b), max(a, b)) if ra == rb and not m else (a, b) for a, b in ms})
        A = np.float32([Kc[a, 2:4] for a, _ in ms]); B = np.float32([Kc[b, 2:4] for _, b in ms])
        Bt = B.copy()          # a mirror match maps A onto B flipped within its region
        if m: Bt[:, 0] = imgs[rb].shape[1] - 1 - Bt[:, 0]
        left = np.ones(len(A), bool)
        for _ in range(4):          # peel off up to four relations: one region pair can hold a real repeat and a planted one
            if left.sum() < MIN_INL: break
            idx = np.flatnonzero(left)
            # full affine: a copy squeezed into another panel's frame changes aspect ratio (the planted copies do, and real reuse can)
            T, li = cv2.estimateAffine2D(A[idx], Bt[idx], method=cv2.RANSAC, ransacReprojThreshold=4, maxIters=4000, confidence=0.999)
            if T is None: break
            inl = np.zeros(len(A), bool); inl[idx[li.ravel().astype(bool)]] = True; left &= ~inl; n = int(inl.sum())
            if n < MIN_INL: break
            sa = A[inl].max(0) - A[inl].min(0); sb = B[inl].max(0) - B[inl].min(0)
            if min(sa.min(), sb.min()) < MIN_SPREAD: continue
            sx, sy = float(np.hypot(T[0, 0], T[1, 0])), float(np.hypot(T[0, 1], T[1, 1])); scale = (sx * sy) ** 0.5
            if not (0.25 < sx < 4 and 0.25 < sy < 4) or np.linalg.det(T[:, :2]) <= 0: continue      # no reflections: mirrors are matched explicitly
            shift = float(np.hypot(*(B[inl] - A[inl]).mean(0)))
            if ra == rb and m == 0 and shift < SELF_GAP: continue
            if ra == rb and m and iou(A[inl], B[inl]) > 0.3: continue        # a mirror-symmetric object matching itself
            if ra == rb and m == 0 and periodic(A, B, inl): continue
            kind = 'mirror' if m else 'clone' if ra == rb else 'dup'
            pa, rect_a = R[ra]; pb, rect_b = R[rb]
            out['detections'].append(dict(kind=kind, inliers=n, matches=len(ms), scale=round(scale, 2), shift_px=round(shift),
                                          a=dict(page=pa + 1, rect=[round(v) for v in rect_a], box=box(A[inl], rect_a)),
                                          b=dict(page=pb + 1, rect=[round(v) for v in rect_b], box=box(B[inl], rect_b))))
    panel_pass(imgs, R, out)
    out['detections'].sort(key=lambda d: -d['inliers'])
    return out

def panels(a, depth=0):
    """Split a figure on blank gutters (rows or columns that are nearly all one light level) into panels, recursively."""
    out = []
    for axis in (0, 1):
        prof = (a > 230).mean(1 - axis) > 0.97
        cuts = np.flatnonzero(np.diff(np.r_[0, prof.astype(np.int8), 0]))
        segs = [(lo, hi) for lo, hi in zip(np.r_[0, cuts[1::2]], np.r_[cuts[::2], len(prof)]) if hi - lo >= 60]
        if len(segs) > 1 and depth < 4:
            for lo, hi in segs:
                sub = a[lo:hi] if axis == 0 else a[:, lo:hi]
                out += [((y + (lo if axis == 0 else 0), x + (lo if axis == 1 else 0), h, w), q) for (y, x, h, w), q in panels(sub, depth + 1)]
            return out
    return [((0, 0) + a.shape, a)]

@torch.no_grad()
def panel_pass(imgs, R, out):
    """Whole-panel near-duplicates, aspect ratio ignored, mirrored too. Only photo-like panels (many grey levels, not mostly white)."""
    rows = []; V = []
    for k, a in enumerate(imgs):
        for (y, x, h, w), q in panels(a) + ([((0, 0) + a.shape, a)] if len(panels(a)) > 1 else []):
            if min(h, w) < 60 or q.std() < 10 or not photo_like(q): continue
            for m in (0, 1):
                g = cv2.resize(q[:, ::-1] if m else q, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
                g -= g.mean(); g /= np.linalg.norm(g) + 1e-6
                rows.append((k, m, y, x, h, w)); V.append(g)
    if len(V) < 2: return
    V = torch.tensor(np.array(V), device=DEV); S = V @ V.T
    have = {(d['a']['page'], tuple(d['a']['rect']), d['b']['page'], tuple(d['b']['rect'])) for d in out['detections']}
    for i, j in (S > PANEL_NCC).nonzero().tolist():
        (ki, mi, *bi), (kj, mj, *bj) = rows[i], rows[j]
        if mi or i >= j or (ki == kj and overlap(bi, bj)): continue          # query unmirrored; a panel and its parent figure overlap
        pa, ra_ = R[ki]; pb, rb_ = R[kj]
        key = (pa + 1, tuple(round(v) for v in ra_), pb + 1, tuple(round(v) for v in rb_))
        if key in have or key[2:] + key[:2] in have: continue
        have.add(key)
        out['detections'].append(dict(kind='mirror' if mj else 'dup', how='panel', ncc=round(float(S[i, j]), 3), inliers=0,
                                      a=dict(page=pa + 1, rect=list(key[1]), box=pbox(bi, ra_)), b=dict(page=pb + 1, rect=list(key[3]), box=pbox(bj, rb_))))

def overlap(a, b):
    ya, xa, ha, wa = a; yb, xb, hb, wb = b
    return ya < yb + hb and yb < ya + ha and xa < xb + wb and xb < xa + wa

def pbox(b, rect):
    y, x, h, w = b; s = 72 / DPI * max(1, max(rect.width, rect.height) * DPI / 72 / MAXSIDE)
    return [round(rect.x0 + x * s), round(rect.y0 + y * s), round(rect.x0 + (x + w) * s), round(rect.y0 + (y + h) * s)]

def iou(A, B):
    a = np.r_[A.min(0), A.max(0)]; b = np.r_[B.min(0), B.max(0)]
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0

def periodic(A, B, inl):
    """A lattice, array or repeated drawn unit matches itself at several translations; a copied patch moves by one. Periodic when the
    matches outside the fitted translation form two or more other clusters each at least 30% as strong."""
    d = B - A; d[d[:, 0] < 0] *= -1                       # a translation and its reverse are the same relation
    t0 = np.median(d[inl], 0); rest = d[~inl]
    rest = rest[np.hypot(*(rest - t0).T) > 16]
    c = collections.Counter(map(tuple, np.round(rest / 16)))
    return sum(v >= max(5, 0.3 * inl.sum()) for v in c.values()) >= 2

def box(pts, rect):
    """Inlier extent in page points."""
    s = 72 / DPI; f = max(1, max(rect.width, rect.height) * DPI / 72 / MAXSIDE)
    lo, hi = pts.min(0) * s * f, pts.max(0) * s * f
    return [round(rect.x0 + lo[0]), round(rect.y0 + lo[1]), round(rect.x0 + hi[0]), round(rect.y0 + hi[1])]

def run(set_, stems):
    pdfdir = FR / set_ / 'pdf'; od = FR / set_ / 'imgf'; od.mkdir(exist_ok=True)
    stems = stems or sorted(p.stem for p in pdfdir.glob('*.pdf')); t0 = time.time()
    for s in stems:
        f = od / f'{s}.json'
        if f.exists(): continue
        t = time.time(); r = analyse(pdfdir / f'{s}.pdf'); r['secs'] = round(time.time() - t, 1)
        json.dump(r, open(f, 'w'), indent=1)
        print(f"{s[:50]:50s} regions={r['n_regions']:3d} det={[(d['kind'], d['inliers']) for d in r['detections']][:4]} {r['secs']}s", flush=True)
    print('total', round(time.time() - t0), 's')

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); sys.exit(0)
    if sys.argv[1] != 'score': run(sys.argv[1], sys.argv[2:])

def sheet(set_, stem, out_png, maxn=8):
    """Contact sheet: each detection's two boxes side by side, for a person to judge."""
    from PIL import Image, ImageDraw
    r = json.load(open(FR / set_ / 'imgf' / f'{stem}.json')); doc = pymupdf.open(FR / set_ / 'pdf' / f'{stem}.pdf'); rows = []
    for d in r['detections'][:maxn]:
        ims = []
        for side in ('a', 'b'):
            x = d[side]; rc = pymupdf.Rect(x['box']) + (-6, -6, 6, 6)
            pix = doc[x['page'] - 1].get_pixmap(clip=rc & doc[x['page'] - 1].rect, dpi=110)
            im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples); im.thumbnail((420, 300)); ims.append(im)
        h = max(i.height for i in ims) + 18; row = Image.new('RGB', (860, h), 'white'); dr = ImageDraw.Draw(row)
        dr.text((4, 2), f"{d['kind']} {d.get('how', 'sift')} inl={d['inliers']} ncc={d.get('ncc', '')} p{d['a']['page']}->p{d['b']['page']}", fill='black')
        row.paste(ims[0], (0, 18)); row.paste(ims[1], (440, 18)); rows.append(row)
    if not rows: return
    S = Image.new('RGB', (860, sum(x.height + 6 for x in rows)), (200, 200, 200)); y = 0
    for x in rows: S.paste(x, (0, y)); y += x.height + 6
    S.save(out_png)

def score(set_):
    T = [json.loads(l) for l in open(FR / set_ / 'truth.jsonl')]
    load = lambda s: json.load(open(FR / set_ / 'imgf' / f'{s}.json'))['detections'] if (FR / set_ / 'imgf' / f'{s}.json').exists() else None
    hit = lambda d, t: any(d[k]['page'] == t['dst_page'] and pymupdf.Rect(d[k]['box']).intersects(pymupdf.Rect(t['dst_rect'])) for k in 'ab')
    res = collections.defaultdict(lambda: [0, 0]); clean = []
    for t in T:
        ds = load(t['stem'])
        if ds is None: continue
        if t['kind'].startswith('img'):
            ok = [d for d in ds if hit(d, t)]
            res[t['kind']][0] += 1; res[t['kind']][1] += bool(ok)
            if not ok: print('MISS', t['stem'], t['kind'], t.get('src_page'), t['dst_page'], t['dst_rect'])
        elif t['kind'] == 'none': clean.append((t['stem'], len(ds), [(d['kind'], d.get('how', 'sift'), d['inliers'] or d.get('ncc')) for d in ds]))
    print({k: f'{v[1]}/{v[0]}' for k, v in res.items()})
    for c in clean: print('CLEAN', c[0][:45], c[1], c[2][:6])

if __name__ == '__main__' and sys.argv[1] == 'score': score(sys.argv[2])
