"""Plot reuse forensics with no model calls: the same measured curve shown twice (sin #6 for line art). A real measurement carries
noise, and noise does not repeat: two traces, spectra, diffractograms or histograms whose wiggles coincide point for point are one
measurement, however the axes were relabelled, rescaled or offset. Works on what a reader sees, like img_forensics.py:
  figure boxes   raster images and vector drawing clusters, merged; a box recurring on several pages (banners) is dropped
  curve ink      rendered at 200 dpi in grey; the PDF's own text is painted out, then straight runs (axes, frames, gridlines, ticks)
                 are removed by morphological opening and small isolated components (glyphs baked into rasters, markers) are dropped;
                 photo-like panels are blanked (img_forensics.py looks at those)
  matching       SIFT on the curve ink on the GPU, all pairs within the paper, Lowe ratio test, RANSAC on a full affine (x and y
                 scale independently: a re-plotted curve keeps its shape, not its aspect)
A detection needs MIN_INL inliers spread over MIN_XSPREAD px along the curve on both sides. Kinds: 'plot_dup' (two boxes) and
'plot_clone' (one box, content moved at least SELF_GAP: a stacked pattern copied with an offset).
The tool finds repeats; it cannot say whether one is legitimate (an inset magnifying the main plot, a shared control trace overlaid
in every panel, the same figure in main text and SI). That needs the caption and a reader.
Usage: plot_forensics.py <set> [stem ...]      writes $SA_DATA/<set>/plotf/<stem>.json
       plot_forensics.py sheet <set> <stem> <out.png>"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[v] = '1'
import sys, json, time, pathlib, collections
import numpy as np, pymupdf, cv2, torch, kornia
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import img_forensics as IF
from img_forensics import DEV, DPI, MAXSIDE, FR
cv2.setNumThreads(1)
MINPT = 60
INK = 200            # grey level below which a pixel is ink (pale colours are lost; most plotted lines are darker)
LINE = 41            # px: straight runs at least this long are axes, frames, gridlines or flat fills
MIN_COMP = 45        # px: ink components smaller than this in both directions are glyphs, ticks or markers
MIN_INL = 20
MIN_XSPREAD = 90     # px along the curve on both sides
SELF_GAP = IF.SELF_GAP

def merge(rs):
    rs = [pymupdf.Rect(r) for r in rs]; changed = True
    while changed:
        changed = False; out = []
        for r in rs:
            for k, o in enumerate(out):
                if (r & o).get_area() > 0 or (r + (-4, -4, 4, 4)).intersects(o):
                    out[k] = o | r; changed = True; break
            else: out.append(r)
        rs = out
    return rs

def figures(doc):
    boxes = []
    for p in doc:
        rs = [pymupdf.Rect(i['bbox']) & p.rect for i in p.get_image_info()] + [r & p.rect for r in p.cluster_drawings()]
        rs = [r for r in merge([r for r in rs if r.width >= 20 and r.height >= 20]) if r.width >= MINPT and r.height >= MINPT
              and r.get_area() < 0.8 * p.rect.get_area()]
        boxes += [(p.number, r) for r in rs]
    sig = collections.Counter((round(r.x0), round(r.y0), round(r.width), round(r.height)) for _, r in boxes)
    return [(pn, r) for pn, r in boxes if sig[(round(r.x0), round(r.y0), round(r.width), round(r.height))] < 2]

def render(doc, pn, r):
    """Grey render with the page's real text painted out, and the scale factor from page points to pixels."""
    page = doc[pn]; pix = page.get_pixmap(clip=r, dpi=DPI, colorspace=pymupdf.csGRAY, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy(); s = DPI / 72
    for b in page.get_text('dict', clip=r)['blocks']:
        for l in b.get('lines', []):
            for sp in l['spans']:
                x0, y0, x1, y1 = sp['bbox']
                a[max(0, int((y0 - r.y0) * s) - 1):int((y1 - r.y0) * s) + 2, max(0, int((x0 - r.x0) * s) - 1):int((x1 - r.x0) * s) + 2] = 255
    f = min(1, MAXSIDE / max(a.shape))
    if f < 1: a = cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return a, s * f

def curve_ink(a, with_axes=False):
    """Plotted curves only: no photos, text, axes, gridlines, ticks or markers. With with_axes, also the long horizontal and vertical
    rules (axes and frames) as two masks."""
    a = a.copy()
    for (y, x, h, w), q in IF.panels(a):
        if min(h, w) >= 60 and IF.photo_like(q): a[y:y + h, x:x + w] = 255
    ink = (a < INK).astype(np.uint8)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, LINE), np.uint8)) | cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((LINE, 1), np.uint8))
    ink &= 1 - cv2.dilate(lines, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, np.uint8); keep[1:] = (np.maximum(st[1:, 2], st[1:, 3]) >= MIN_COMP)
    ink = keep[lab]
    c = 255 - cv2.GaussianBlur(ink * 255, (0, 0), 1.0)
    if not with_axes: return c
    small = np.zeros(n, np.uint8); small[1:] = (np.maximum(st[1:, 2], st[1:, 3]) < MIN_COMP) & (np.maximum(st[1:, 2], st[1:, 3]) >= 6)
    glyph = np.zeros(a.shape, np.uint8); cx = st[1:, 0] + st[1:, 2] // 2; cy = st[1:, 1] + st[1:, 3] // 2
    glyph[cy[small[1:] == 1], cx[small[1:] == 1]] = 1
    return c, glyph, a

def glyphs(glyph, P):
    """Small isolated marks per 100x100 px around the matched stretch: letters baked into the drawing. Chemical structures (atom
    labels), legends and reaction schemes are dense with them; the inside of a plot is not."""
    x0, y0 = np.maximum(P.min(0).astype(int) - 10, 0); x1, y1 = P.max(0).astype(int) + 10
    return float(glyph[y0:y1, x0:x1].sum() / max(1, (x1 - x0) * (y1 - y0)) * 1e4)

@torch.no_grad()
def feats(img):
    t = torch.from_numpy(img).to(DEV, torch.float32)[None, None] / 255
    n = int(min(6000, max(1500, 2500 * img.size / 1e6)) // 500 * 500)
    laf, resp, desc = IF.sift(n)(t)
    xy = kornia.feature.get_laf_center(laf)[0]
    ok = resp[0] > 0
    on = torch.from_numpy(cv2.dilate((img < 200).astype(np.uint8), np.ones((9, 9), np.uint8))).to(DEV).bool()      # on or beside a curve
    xi = xy[:, 0].long().clamp(0, img.shape[1] - 1); yi = xy[:, 1].long().clamp(0, img.shape[0] - 1)
    ok &= on[yi, xi]
    return xy[ok], desc[0][ok]

def analyse(pdf, keep_imgs=False):
    doc = pymupdf.open(pdf); R = figures(doc); imgs, K, D, S = [], [], [], []
    for k, (pn, r) in enumerate(R):
        a, s = render(doc, pn, r); c, g, _ = curve_ink(a, True); imgs.append((c, g)); S.append(s)
        if (c < 200).sum() < 200: continue
        c = imgs[-1][0]
        xy, de = feats(c)
        if len(de): K.append(torch.cat([torch.full_like(xy[:, :1], k), xy], 1)); D.append(de)
    out = dict(pdf=pdf.name, n_figures=len(R), pages=doc.page_count, detections=[])
    if not D: return (out, imgs, R) if keep_imgs else out
    K = torch.cat(K); D = torch.nn.functional.normalize(torch.cat(D), dim=1); pairs = []
    for c in torch.split(torch.arange(len(D), device=DEV), 4096):
        dist = torch.cdist(D[c], D)
        near = (K[c, 0:1] == K[None, :, 0]) & ((K[c, 1:2] - K[None, :, 1]) ** 2 + (K[c, 2:3] - K[None, :, 2]) ** 2 < SELF_GAP ** 2)
        dist[near] = 9
        v, j = dist.topk(2, largest=False); good = v[:, 0] < IF.RATIO * v[:, 1]
        pairs.append(torch.stack([c[good], j[good, 0]], 1))
    P = torch.cat(pairs).cpu().numpy(); Kc = K.cpu().numpy(); groups = collections.defaultdict(set)
    for a, b in P:
        ra, rb = int(Kc[a, 0]), int(Kc[b, 0])
        # one direction per relation: region order, and within one region the copy that sits higher (then further left) first
        if ra > rb or (ra == rb and (Kc[a, 2] - Kc[b, 2], Kc[a, 1] - Kc[b, 1]) > (0, 0)): a, b, ra, rb = b, a, rb, ra
        groups[(ra, rb)].add((a, b))
    for (ra, rb), ms in groups.items():
        out['detections'] += relations(Kc, list(ms), ra, rb, R, S, imgs)
    out['detections'].sort(key=lambda d: -d['inliers'])
    return (out, imgs, R) if keep_imgs else out

def relations(Kc, ms, ra, rb, R, S, imgs):
    if len(ms) < MIN_INL: return []
    A = np.float32([Kc[a, 1:3] for a, _ in ms]); B = np.float32([Kc[b, 1:3] for _, b in ms]); left = np.ones(len(A), bool); found = []
    for _ in range(6):          # a stacked figure can hold several copies of one curve
        if left.sum() < MIN_INL: break
        idx = np.flatnonzero(left)
        T, li = cv2.estimateAffine2D(A[idx], B[idx], method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=4000, confidence=0.999)
        if T is None: break
        inl = np.zeros(len(A), bool); inl[idx[li.ravel().astype(bool)]] = True; left &= ~inl; n = int(inl.sum())
        if n < MIN_INL: break
        if min(np.ptp(A[inl][:, 0]), np.ptp(B[inl][:, 0])) < MIN_XSPREAD: continue
        sx, sy = float(np.hypot(T[0, 0], T[1, 0])), float(np.hypot(T[0, 1], T[1, 1]))
        if not (0.25 < sx < 4 and 0.25 < sy < 4) or np.linalg.det(T[:, :2]) <= 0: continue
        if abs(T[0, 1]) > 0.15 * sx or abs(T[1, 0]) > 0.15 * sy: continue        # plots are re-scaled and shifted, not rotated or sheared
        shift = float(np.hypot(*(B[inl] - A[inl]).mean(0)))
        if ra == rb and shift < SELF_GAP: continue
        gl = max(glyphs(imgs[ra][1], A[inl]), glyphs(imgs[rb][1], B[inl]))
        pa, rect_a = R[ra]; pb, rect_b = R[rb]
        bx = lambda P, r, s: [round(r.x0 + P[:, 0].min() / s), round(r.y0 + P[:, 1].min() / s), round(r.x0 + P[:, 0].max() / s), round(r.y0 + P[:, 1].max() / s)]
        found.append(dict(kind='plot_clone' if ra == rb else 'plot_dup', inliers=n, matches=len(ms), glyphs=round(gl, 2), sx=round(sx, 2), sy=round(sy, 2), shift_px=round(shift),
                          a=dict(page=pa + 1, rect=[round(v) for v in rect_a], box=bx(A[inl], rect_a, S[ra])),
                          b=dict(page=pb + 1, rect=[round(v) for v in rect_b], box=bx(B[inl], rect_b, S[rb]))))
    return found

def run(set_, stems, pdfdir=None):
    pdfdir = pathlib.Path(pdfdir) if pdfdir else FR / set_ / 'pdf'; od = FR / set_ / 'plotf'; od.mkdir(exist_ok=True)
    stems = stems or sorted(p.stem for p in pdfdir.glob('*.pdf')); t0 = time.time()
    for s in stems:
        f = od / f'{s}.json'
        if f.exists(): continue
        t = time.time(); r = analyse(pdfdir / f'{s}.pdf'); r['secs'] = round(time.time() - t, 1)
        json.dump(r, open(f, 'w'), indent=1)
        print(f"{s[:50]:50s} figs={r['n_figures']:3d} det={[(d['kind'], d['inliers']) for d in r['detections']][:4]} {r['secs']}s", flush=True)
    print('total', round(time.time() - t0), 's')

def sheet(set_, stem, out_png, maxn=8, pdfdir=None):
    from PIL import Image, ImageDraw
    pdfdir = pathlib.Path(pdfdir) if pdfdir else FR / set_ / 'pdf'
    r = json.load(open(FR / set_ / 'plotf' / f'{stem}.json')); doc = pymupdf.open(pdfdir / f'{stem}.pdf'); rows = []
    for d in r['detections'][:maxn]:
        ims = []
        for side in ('a', 'b'):
            x = d[side]; rc = pymupdf.Rect(x['box']) + (-10, -10, 10, 10)
            pix = doc[x['page'] - 1].get_pixmap(clip=rc & doc[x['page'] - 1].rect, dpi=130)
            im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples); im.thumbnail((440, 320)); ims.append(im)
        h = max(i.height for i in ims) + 18; row = Image.new('RGB', (900, h), 'white'); dr = ImageDraw.Draw(row)
        dr.text((4, 2), f"{d['kind']} inl={d['inliers']}/{d['matches']} sx={d['sx']} sy={d['sy']} p{d['a']['page']}->p{d['b']['page']}", fill='black')
        row.paste(ims[0], (0, 18)); row.paste(ims[1], (455, 18)); rows.append(row)
    if not rows: return False
    Sh = Image.new('RGB', (900, sum(x.height + 6 for x in rows)), (200, 200, 200)); y = 0
    for x in rows: Sh.paste(x, (0, y)); y += x.height + 6
    Sh.save(out_png); return True

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); sys.exit(0)
    if sys.argv[1] == 'sheet': sheet(sys.argv[2], sys.argv[3], sys.argv[4])
    else: run(sys.argv[1], sys.argv[2:])
