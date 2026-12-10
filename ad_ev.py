"""Side-by-side evidence images for a figure-reuse report, from the original figure files:
a header line, then  A (matched region, with context, box marked) | B (same) | overlay of A registered onto B (A green, B magenta,
white where they agree). The pair comes from lab_<pid>/matches.json (the strongest match between the two papers, or the given rank),
or from two explicit figure files. Registration: SIFT + RANSAC affine on the matched crops (mirror handled), then the high-pass NCC
(sigma 2 and 4) over the overlap and a shifted control are printed for the record.
Usage: ad_ev.py <out.png> "<header>" match <pid> <PMCID_A> <PMCID_B> [rank]
       ad_ev.py <out.png> "<header>" files <fileA> <fileB> [x0,y0,x1,y1 x0,y0,x1,y1]"""
import sys, json, pathlib
import numpy as np, cv2
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ad_sheet import figlist
from common import DATA
IX = DATA / 'imgindex'; EV = DATA / 'evidence'; EV.mkdir(parents=True, exist_ok=True)
H = 420; PAD = 0.35


def region(pid, x):
    """Original-file pixels of a match side: (image BGR, box x0,y0,x1,y1)."""
    fs = figlist(DATA / 'ad_lab' / pid / 'figs' / x['paper']); k = x['page'] - 1; p = fs[k]
    im = cv2.imread(str(p)); h, w = im.shape[:2]; ox, oy = w * 0.1 + k, h * 0.1 + k; b = x['box']
    return im, [max(0, int(b[0] - ox)), max(0, int(b[1] - oy)), min(w, int(b[2] - ox)), min(h, int(b[3] - oy))], p.name


def context(im, b, mark=True):
    h, w = im.shape[:2]; dx, dy = int((b[2] - b[0]) * PAD), int((b[3] - b[1]) * PAD)
    c = [max(0, b[0] - dx), max(0, b[1] - dy), min(w, b[2] + dx), min(h, b[3] + dy)]
    out = im[c[1]:c[3], c[0]:c[2]].copy()
    if mark: cv2.rectangle(out, (b[0] - c[0], b[1] - c[1]), (b[2] - c[0], b[3] - c[1]), (0, 200, 255), 2)
    return out


def register(A, B, mirror=False, invert=False):
    g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    a, b = g(A), g(B)
    if mirror: a = a[:, ::-1].copy()
    if invert: a = 255 - a                # contrast-inverted reuse: compare A's negative with B
    s = cv2.SIFT_create(4000); bf = cv2.BFMatcher()
    ka, da = s.detectAndCompute(a, None); kb, db = s.detectAndCompute(b, None)
    m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.8 * y.distance] if da is not None and db is not None and len(db) > 1 else []
    T = li = None
    if len(m) >= 6:
        T, li = cv2.estimateAffine2D(np.float32([ka[x.queryIdx].pt for x in m]), np.float32([kb[x.trainIdx].pt for x in m]),
                                     method=cv2.RANSAC, ransacReprojThreshold=4)
    if T is None or li.sum() < 6:       # smooth blot lanes have too few keypoints: scale A onto B's box, then ECC (affine)
        T = np.float32([[b.shape[1] / a.shape[1], 0, 0], [0, b.shape[0] / a.shape[0], 0]])
        try:
            W0 = cv2.warpAffine(a, T, (b.shape[1], b.shape[0])); E = np.eye(2, 3, dtype=np.float32)
            _, E = cv2.findTransformECC(b.astype(np.float32), W0.astype(np.float32), E, cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
            T = (np.vstack([cv2.invertAffineTransform(E), [0, 0, 1]]) @ np.vstack([T, [0, 0, 1]]))[:2].astype(np.float32)
        except cv2.error: pass
        li = np.zeros(1); m = []
    W = cv2.warpAffine(a, T, (b.shape[1], b.shape[0])); M = cv2.warpAffine(np.full_like(a, 255), T, (b.shape[1], b.shape[0])) > 0
    M = cv2.erode(M.astype(np.uint8), np.ones((7, 7))) > 0
    hp = lambda x, sg: x.astype(np.float32) - cv2.GaussianBlur(x.astype(np.float32), (0, 0), sg)
    ncc = [float(np.corrcoef(hp(W, sg)[M], hp(b, sg)[M])[0, 1]) for sg in (2, 4)]
    ctl = float(np.corrcoef(hp(W, 2)[M], hp(np.roll(b, max(8, b.shape[1] // 6), 1), 2)[M])[0, 1])
    print(f'inliers {int(li.sum())}/{len(m)}  hp-NCC {ncc[0]:.2f}/{ncc[1]:.2f}  shifted control {ctl:.2f}  scale {np.hypot(*T[:, 0]):.2f},{np.hypot(*T[:, 1]):.2f}')
    def st(x):                         # contrast-stretch over the overlap so a pale and a dark print of one blot still read as equal
        lo, hi = np.percentile(x[M], (1, 99)); return np.clip((x.astype(np.float32) - lo) * 255 / max(1, hi - lo), 0, 255).astype(np.uint8)
    W, b = st(W), st(b)
    O = np.dstack([b, W, b])           # B magenta, A green: white where equal
    O[~M] = (b[~M, None] * 0.45).astype(np.uint8)    # outside A's footprint: B only, dimmed grey
    return O


def compose(out, header, panels):
    up = lambda x: cv2.resize(x, (max(1, int(x.shape[1] * H / x.shape[0])), H), interpolation=cv2.INTER_AREA if x.shape[0] > H else cv2.INTER_CUBIC)
    sp = np.full((H, 12, 3), 255, np.uint8); row = [up(panels[0])]
    for p in panels[1:]: row += [sp, up(p)]
    row = np.hstack(row); tw = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 16
    if row.shape[1] < tw: row = np.hstack([row, np.full((H, tw - row.shape[1], 3), 255, np.uint8)])
    lab = np.full((40, row.shape[1], 3), 255, np.uint8)
    cv2.putText(lab, header, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(EV / out), np.vstack([lab, row])); print('wrote', EV / out, row.shape[1], 'px wide')


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); sys.exit(0)
    out, header, mode = sys.argv[1:4]
    if mode == 'match':
        pid, pa, pb = sys.argv[4:7]; rank = int(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7].isdigit() else 0
        ms = sorted((d for d in json.load(open(IX / f'lab_{pid}' / 'matches.json'))['matches'] if {d['a']['paper'], d['b']['paper']} == {pa, pb}),
                    key=lambda d: -d['inliers'])
        d = ms[rank]
        if d['a']['paper'] != pa: d = dict(d, a=d['b'], b=d['a'])
        (ia, ba, fa), (ib, bb, fb) = region(pid, d['a']), region(pid, d['b'])
        print(fa, ba, '|', fb, bb, 'mirror' if d['mirror'] else '', 'inverted' if d.get('inverted') else '')
        ctx = '--ctx' in sys.argv
        A = context(ia, ba, False) if ctx else ia[ba[1]:ba[3], ba[0]:ba[2]]; B = context(ib, bb, False) if ctx else ib[bb[1]:bb[3], bb[0]:bb[2]]
        compose(out, header, [context(ia, ba), context(ib, bb), register(A, B, d['mirror'], bool(d.get('inverted')))])
    else:
        fa, fb = sys.argv[4:6]; ia, ib = cv2.imread(fa), cv2.imread(fb)
        if len(sys.argv) > 7:
            ba, bb = [list(map(int, s.split(','))) for s in sys.argv[6:8]]
        else: ba, bb = [0, 0, ia.shape[1], ia.shape[0]], [0, 0, ib.shape[1], ib.shape[0]]
        A = ia[ba[1]:ba[3], ba[0]:ba[2]]; B = ib[bb[1]:bb[3], bb[0]:bb[2]]
        compose(out, header, [context(ia, ba), context(ib, bb), register(A, B)])
