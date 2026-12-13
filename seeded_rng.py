"""Seeded-RNG detector: numbers in a paper that are the output of a common pseudo-random generator with a guessable seed
(the idea comes from an anonymous PubPeer comment of October 2026; Blacklight scaled it to over a million papers'
source data, https://blacklight.science/posts/papers-report-rng-data/ ; Dan Elton's open-source detector is at
https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector ).

Rainbow table: for each generator below and each seed in SEEDS, the first STREAM values of the stream. Reported data are rescaled
and rounded (mean + sd * randn, then printed to d decimals), so a paper sequence x matches a stream window g when x = a*g + b
to within the rounding of the printed values. Lookup is by the ordinal pattern (rank order) of the first K values, which an
affine map with a > 0 keeps (a < 0 reverses it: queried too), then each candidate is fitted by least squares and accepted only
if every residual is within the printing tolerance and the sequence is long and precise enough for a chance fit to be negligible.

Generators (CPU, bit-exact):
  np_rand      numpy RandomState(s).random_sample; also MATLAB rand after rng(s,'twister') (MATLAB seed 0 = 5489)
  np_randn     numpy RandomState(s).standard_normal (legacy polar method)
  npg_random   numpy default_rng(s).random (PCG64)
  npg_normal   numpy default_rng(s).standard_normal (ziggurat)
  py_random    Python random.Random(s).random
  torch_rand   torch.manual_seed(s); torch.rand (CPU, float32)
  torch_randn  torch.manual_seed(s); torch.randn (CPU, float32)
Not covered: MATLAB randn/randi (own transforms), R set.seed (scrambled seeding), Excel RAND (unseeded). Integers from
randint/randi match rand up to a floor/ceil, handled by an integer tolerance of 1.

Sequences come from JATS XML tables: every column and row of a table grid with >= MINLEN numeric cells (the first number in
a cell, and separately the second, e.g. the SD in "12.3 ± 1.2").
Usage: seeded_rng.py build | test | scan <xml_dir> <out.json> [workers]
Out: $SA_DATA/rng/table.npz (SA_DATA defaults to ./data); scan results JSON (one record per hit, with generator, seed, offset, a, b, residual)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, re, json, math, random, pathlib, collections, concurrent.futures as cf
import numpy as np

OUT = pathlib.Path(os.environ.get('SA_DATA', 'data')).resolve() / 'rng'; OUT.mkdir(parents=True, exist_ok=True)
TABLE = OUT / 'table.npz'
STREAM = 128            # values kept per (generator, seed)
K = 7                   # ordinal-pattern length for the lookup key
MINLEN = 8              # shortest sequence tested
DEEP = 64               # start offsets indexed (0..DEEP-1) for the small seeds and the common seeds
SEEDS_ALL = range(0, 20001)
SEEDS_DEEP = sorted(set(range(0, 1001)) | {1234, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 4321, 9999, 12345, 31415, 54321,
                                            65536, 99999, 123456, 314159, 1234567, 12345678, 123456789, 2147483647, 4294967295})
GENS = ['np_rand', 'np_randn', 'npg_random', 'npg_normal', 'py_random', 'torch_rand', 'torch_randn']


def stream(gen, s, n=STREAM):
    if gen == 'np_rand': return np.random.RandomState(s).random_sample(n)
    if gen == 'np_randn': return np.random.RandomState(s).standard_normal(n)
    if gen == 'npg_random': return np.random.default_rng(s).random(n)
    if gen == 'npg_normal': return np.random.default_rng(s).standard_normal(n)
    if gen == 'py_random': r = random.Random(s); return np.array([r.random() for _ in range(n)])
    import torch
    torch.manual_seed(s)
    return (torch.rand(n) if gen == 'torch_rand' else torch.randn(n)).double().numpy()


def pattern(v):
    """Lehmer code of the rank order of v (len K): equal for any two sequences with the same ordering."""
    r = np.argsort(np.argsort(v, kind='stable'), kind='stable'); code = 0
    for i in range(len(r)):
        code = code * (len(r) - i) + int(sum(r[j] < r[i] for j in range(i + 1, len(r))))
    return code


def patterns(M):
    """Vectorised Lehmer codes for the rows of M (n x K)."""
    n, k = M.shape; code = np.zeros(n, np.int64)
    for i in range(k):
        code = code * (k - i) + (M[:, i + 1:] < M[:, i:i + 1]).sum(1)
    return code


def build():
    seeds = sorted(set(SEEDS_ALL) | set(SEEDS_DEEP)); deep = set(SEEDS_DEEP)
    S, meta = [], []
    for gi, g in enumerate(GENS):
        for s in seeds:
            S.append(stream(g, s)); meta.append((gi, s))
        print(g, len(S), flush=True)
    S = np.array(S); meta = np.array(meta, np.int64)
    sid, off = [], []
    for i, (gi, s) in enumerate(meta):
        for o in (range(DEEP) if s in deep else (0,)): sid.append(i); off.append(o)
    sid, off = np.array(sid, np.int32), np.array(off, np.int16)
    W = S[sid[:, None], off[:, None] + np.arange(K)]
    key = patterns(W); o = np.argsort(key, kind='stable')
    np.savez(TABLE, S=S, meta=meta, sid=sid[o], off=off[o], key=key[o])
    print('table', len(sid), 'windows,', S.shape, 'streams ->', TABLE)


_T = None
def table():
    global _T
    if _T is None:
        z = np.load(TABLE); _T = {k: z[k] for k in z.files}
    return _T


def decimals(cell):
    m = re.search(r'\.(\d+)', cell); return len(m.group(1)) if m else 0


def match(x, dec):
    """x: values as printed; dec: decimals per value. Returns hits (generator, seed, offset, a, b, max residual / tol)."""
    T = table(); x = np.asarray(x, float); n = len(x)
    if n < MINLEN or len(set(x)) < n - 1: return []
    integer = max(dec) == 0
    tol = 1.0 if integer else 10 ** -min(dec) * 1.0001 + 1e-12      # one printed unit: rounding plus the least-squares fit's own error
    span = x.max() - x.min()
    if span / tol < (100 if n >= 10 else 1000): return []          # too coarse for a chance fit to be negligible
    hits = []
    keys = set()
    for sign in (1, -1):
        y = sign * x[:K]; order = np.argsort(y, kind='stable')
        ties = [i for i in range(K - 1) if y[order[i + 1]] - y[order[i]] <= 2 * tol][:4]   # rounding can swap near-equal values
        for m in range(1 << len(ties)):
            o = order.copy()
            for t, i in enumerate(ties):
                if m >> t & 1: o[i], o[i + 1] = o[i + 1], o[i]
            r = np.empty(K); r[o] = np.arange(K); keys.add(pattern(r))
    for k in keys:
        lo, hi = np.searchsorted(T['key'], [k, k + 1])
        if hi == lo: continue
        sid, off = T['sid'][lo:hi], T['off'][lo:hi].astype(int)
        ok = off + n <= STREAM
        if not ok.any(): continue
        sid, off = sid[ok], off[ok]
        G = T['S'][sid[:, None], off[:, None] + np.arange(n)]          # candidates x n
        gm = G.mean(1, keepdims=True); xm = x.mean()
        a = ((G - gm) * (x - xm)).sum(1) / ((G - gm) ** 2).sum(1); b = xm - a * gm[:, 0]
        res = np.abs(a[:, None] * G + b[:, None] - x).max(1)
        for i in np.nonzero(res <= tol)[0]:
            gi, s = T['meta'][sid[i]]
            hits.append(dict(gen=GENS[gi], seed=int(s), offset=int(off[i]), a=float(a[i]), b=float(b[i]), res_over_tol=float(res[i] / tol), n=n))
    return hits


NUM = re.compile(r'[-−–]?\d+(?:\.\d+)?')


def sequences(path):
    """(where, values, decimals) for every table column/row with >= MINLEN numeric cells; first and second number per cell."""
    from lxml import etree
    sys.path.insert(0, str(pathlib.Path(__file__).parent)); from ad_screen import grid
    try: root = etree.parse(str(path), etree.XMLParser(recover=True, huge_tree=True)).getroot()
    except Exception: return
    for ti, tw in enumerate(root.iter('table-wrap')):
        tb = tw.find('.//table')
        if tb is None: continue
        g = grid(tb)
        if not g: continue
        lab = ' '.join(''.join(tw.find('label').itertext()).split()) if tw.find('label') is not None else f'table {ti + 1}'
        cells = [[NUM.findall(c.replace(',', '')) for c in row] for row in g]
        lines = [('col', j, [cells[i][j] if j < len(cells[i]) else [] for i in range(len(cells))]) for j in range(max(map(len, cells)))]
        lines += [('row', i, r) for i, r in enumerate(cells)]
        for kind, idx, line in lines:
            for p in (0, 1):
                v = [c[p] for c in line if len(c) > p]
                # longest run of consecutive numeric cells
                run, best = [], []
                for c in line:
                    if len(c) > p: run.append(c[p])
                    else: best = max(best, run, key=len); run = []
                best = max(best, run, key=len)
                if len(best) >= MINLEN:
                    vals = [float(t.replace('−', '-').replace('–', '-')) for t in best]
                    yield f'{lab} {kind} {idx}{" (2nd number)" if p else ""}', vals, [decimals(t) for t in best]


def scan_one(path):
    out = []
    for where, v, d in sequences(path):
        for h in match(v, d): out.append(dict(file=pathlib.Path(path).stem, where=where, values=v[:12], **h))
    return out


def scan(xml_dir, out, workers=2):
    files = sorted(pathlib.Path(xml_dir).glob('*.xml')); R = []; table()
    with cf.ProcessPoolExecutor(int(workers), initializer=table) as ex:
        for i, r in enumerate(ex.map(scan_one, files, chunksize=50)):
            R += r
            if i % 2000 == 0: print(i, len(files), 'hits', len(R), flush=True)
    json.dump(R, open(out, 'w'), indent=1)
    print('files', len(files), 'hits', len(R), 'papers', len({r['file'] for r in R}))


def test():
    """Planted sequences: each generator, seeds and offsets inside and outside the table, rescaled and rounded as a paper would."""
    rng = np.random.default_rng(7); found = missed = 0
    for g in GENS:
        for s, o in ((42, 0), (12345, 0), (17, 30), (19999, 0), (2024, 50)):
            v = stream(g, s)[o:o + 12]
            for scale, shift, d in ((10, 50, 2), (1, 0, 4), (-3.7, 120, 1)):
                x = np.round(shift + scale * v, d)
                h = [m for m in match(x, [d] * len(x)) if m['gen'] == g and m['seed'] == s and m['offset'] == o]
                found += bool(h); missed += not h
    # null: real-looking data that is not from a table stream
    rng = np.random.default_rng(987654321)                          # a seed that is not in the table
    fp = sum(bool(match(np.round(50 + 10 * rng.standard_normal(12), 2), [2] * 12)) for _ in range(2000))
    print(f'planted found {found}/{found + missed}; false hits on 2000 fresh unseeded sequences: {fp}')


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'build': build()
    elif c == 'test': test()
    elif c == 'scan': scan(sys.argv[2], sys.argv[3], *(sys.argv[4:5] or [2]))
