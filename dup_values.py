"""Duplicated-value screen for source-data spreadsheets (after the December 2026 Nature DNA-repair case, where
PubPeer commenters found 165 pairs of runs of 4+ identical consecutive values in cells that should be independent, some copied
with a constant offset such as +0.2).

For every sheet, each column and each row of numeric cells is a sequence. Two kinds of hit:
  exact  : a run of >= K consecutive values (as printed) that appears again elsewhere (another column/row/sheet, or the same
           one at another position);
  offset : a run of >= K consecutive values equal to another run plus a constant c != 0 (found as a repeated run of K-1
           consecutive differences, then checked).
Trivial runs are skipped: fewer than 3 distinct values, arithmetic progressions (doses, time points, indices), and runs whose
values carry fewer than MIN_DIGITS significant digits (coincidence is cheap there).

Chance: the same count on SHUF copies of the workbook with values shuffled within each column (keeps every column's value
distribution and precision, breaks order). Report observed vs the shuffled mean and max, and an empirical p. A handful of hits
in low-precision data is expected; dozens against a shuffled baseline near zero is not.

Usage: dup_values.py FILE.xlsx|FILE.csv [...] [-k 4] [--shuf 200] [--json out.json]
Downloads are untrusted data: run with python -I, and only on files in their own directory."""
import sys, re, json, random, pathlib, collections
from decimal import Decimal, InvalidOperation

K = 4; MIN_DIGITS = 3; SHUF = 200
NUM = re.compile(r'^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$')


def cell(v):
    """Printed numeric value -> Decimal (exact at printed precision), or None."""
    if v is None or isinstance(v, bool): return None
    if isinstance(v, (int, float)):
        if isinstance(v, float) and (v != v or v in (float('inf'), float('-inf'))): return None
        # 12 significant digits: drops binary noise from spreadsheet arithmetic (a copy + 0.2 stored as 49.279999999999994)
        s = f'{v:.12g}' if isinstance(v, float) else str(v)
    else:
        s = str(v).strip().replace(',', '')
        if not NUM.match(s): return None
    try: return Decimal(s)
    except InvalidOperation: return None


def sig_digits(d):
    t = d.as_tuple(); s = ''.join(map(str, t.digits)).lstrip('0')
    return len(s)


def load(path):
    """{sheet: 2-D list of Decimal|None}."""
    p = pathlib.Path(path); out = {}
    if p.suffix.lower() in ('.csv', '.tsv', '.txt'):
        import csv
        with open(p, newline='', encoding='utf-8', errors='replace') as f:
            out[p.name] = [[cell(x) for x in r] for r in csv.reader(f, delimiter='\t' if p.suffix.lower() == '.tsv' else ',')]
    else:
        import openpyxl
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        for ws in wb.worksheets:
            out[ws.title] = [[cell(x) for x in r] for r in ws.iter_rows(values_only=True)]
    return out


def sequences(book):
    """Maximal runs of consecutive numeric cells down columns and along rows: (label, [Decimal])."""
    S = []
    for sh, g in book.items():
        if not g: continue
        w = max(len(r) for r in g); G = [r + [None] * (w - len(r)) for r in g]
        lines = [(f'{sh}!col{j + 1}', [G[i][j] for i in range(len(G))], 'r') for j in range(w)] + \
                [(f'{sh}!row{i + 1}', G[i], 'c') for i in range(len(G))]
        for lab, v, ax in lines:
            i = 0
            while i < len(v):
                if v[i] is None: i += 1; continue
                j = i
                while j < len(v) and v[j] is not None: j += 1
                if j - i >= K: S.append((f'{lab}[{i + 1}:{j}]', v[i:j]))
                i = j
    return S


def trivial(run):
    if len(set(run)) < 3: return True
    d = [run[i + 1] - run[i] for i in range(len(run) - 1)]
    if len(set(d)) == 1: return True
    return max(sig_digits(x) for x in run) < MIN_DIGITS


def hits(S, k=K):
    """Exact and offset repeated runs of length k between different positions. One hit per pair of (sequence, start)."""
    ex, off = collections.defaultdict(list), collections.defaultdict(list)
    for si, (lab, v) in enumerate(S):
        for i in range(len(v) - k + 1):
            run = v[i:i + k]
            if trivial(run): continue
            ex[tuple(run)].append((si, i))
            off[tuple(run[t + 1] - run[t] for t in range(k - 1))].append((si, i))
    H = []; seen = set()
    for key, locs in ex.items():
        for a in range(len(locs)):
            for b in range(a + 1, len(locs)):
                (s1, i1), (s2, i2) = locs[a], locs[b]
                if s1 == s2 and abs(i1 - i2) < k: continue
                pr = (locs[a], locs[b]); seen.add(pr)
                H.append(dict(kind='exact', a=S[s1][0], a_at=i1 + 1, b=S[s2][0], b_at=i2 + 1, values=[str(x) for x in key]))
    for key, locs in off.items():
        for a in range(len(locs)):
            for b in range(a + 1, len(locs)):
                (s1, i1), (s2, i2) = locs[a], locs[b]
                if (locs[a], locs[b]) in seen or (s1 == s2 and abs(i1 - i2) < k): continue
                c = S[s2][1][i2] - S[s1][1][i1]
                if c == 0: continue
                H.append(dict(kind='offset', a=S[s1][0], a_at=i1 + 1, b=S[s2][0], b_at=i2 + 1, offset=str(c),
                              values=[str(x) for x in S[s1][1][i1:i1 + k]]))
    return H


def collapse(H):
    """Merge overlapping k-runs of the same pair of sequences into one longer run (a copied block of 10 is one finding)."""
    g = collections.defaultdict(list)
    for h in H: g[(h['kind'], h['a'], h['b'], h['b_at'] - h['a_at'], h.get('offset'))].append(h)
    out = []
    for (kind, a, b, d, c), L in g.items():
        L.sort(key=lambda h: h['a_at']); cur = None
        for h in L:
            if cur and h['a_at'] <= cur['a_end'] + 1: cur['a_end'] = h['a_at'] + len(h['values']) - 1; cur['values'] += h['values'][len(cur['values']) - (h['a_at'] - cur['a_at']):]
            else:
                cur = dict(h, a_end=h['a_at'] + len(h['values']) - 1, values=list(h['values'])); out.append(cur)
    for h in out: h['length'] = len(h['values'])
    return out


def shuffled(book, rng):
    B = {}
    for sh, g in book.items():
        if not g: B[sh] = g; continue
        w = max(len(r) for r in g); G = [r + [None] * (w - len(r)) for r in g]
        for j in range(w):
            idx = [i for i in range(len(G)) if G[i][j] is not None]; vals = [G[i][j] for i in idx]; rng.shuffle(vals)
            for i, x in zip(idx, vals): G[i][j] = x
        B[sh] = G
    return B


def screen(path, k=K, shuf=SHUF, seed=0):
    book = load(path); S = sequences(book); H = collapse(hits(S, k))
    n = lambda H, t: sum(h['kind'] == t for h in H)
    obs = dict(exact=n(H, 'exact'), offset=n(H, 'offset'))
    rng = random.Random(seed); null = []
    for _ in range(shuf):
        Hs = collapse(hits(sequences(shuffled(book, rng)), k)); null.append(dict(exact=n(Hs, 'exact'), offset=n(Hs, 'offset')))
    st = {t: dict(observed=obs[t], shuffled_mean=round(sum(z[t] for z in null) / max(1, shuf), 2), shuffled_max=max((z[t] for z in null), default=0),
                  p=round((1 + sum(z[t] >= obs[t] for z in null)) / (1 + shuf), 4)) for t in ('exact', 'offset')}
    ncell = sum(x is not None for g in book.values() for r in g for x in r)
    return dict(file=str(path), numeric_cells=ncell, k=k, stats=st, hits=sorted(H, key=lambda h: -h['length']))


if __name__ == '__main__':
    a = sys.argv[1:]; g = lambda f, d: type(d)(a[a.index(f) + 1]) if f in a else d
    k, shuf, js = g('-k', K), g('--shuf', SHUF), g('--json', '')
    files = [x for i, x in enumerate(a) if not x.startswith('-') and (i == 0 or a[i - 1] not in ('-k', '--shuf', '--json'))]
    R = [screen(f, k, shuf) for f in files]
    for r in R:
        print(r['file'], r['numeric_cells'], 'numeric cells;', '; '.join(f"{t}: {s['observed']} runs (shuffled mean {s['shuffled_mean']}, max {s['shuffled_max']}, p = {s['p']})" for t, s in r['stats'].items()))
        for h in r['hits'][:20]:
            print(' ', h['kind'], h['length'], h['a'], '@', h['a_at'], '<->', h['b'], '@', h['b_at'], ('offset ' + h['offset']) if h.get('offset') else '', ' '.join(h['values'][:8]))
    if js: json.dump(R, open(js, 'w'), indent=1)
