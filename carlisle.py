"""Carlisle baseline test on randomised trials (PMC JATS XML).
Randomisation makes baseline differences between arms random: per-variable p-values should be uniform.
Fabricated trials tend to have arms that are too similar (p-values bunched near 1) or impossibly different.
score_one(xml_path): parse the baseline table, recompute a p-value per row from summary statistics, combine per trial."""
import re, math, numpy as np
from lxml import etree
from scipy import stats
def log(*a): print(*a, flush=True)
NUM = r'(-?\d+(?:\.\d+)?)'
MSD = re.compile(rf'^\s*{NUM}\s*(?:\(|±|\+/-|\+-)\s*{NUM}\s*\)?\s*$')     # 34.5 (10.2) | 34.5 ± 10.2
CNT = re.compile(rf'^\s*(\d+)\s*(?:/\s*\d+\s*)?\(\s*{NUM}\s*%?\s*\)\s*$')  # 12 (34.5%) | 12/40 (30)
NHDR = re.compile(r'\b[nN]\s*[=:]\s*(\d+)')
def txt(e): return re.sub(r'\s+', ' ', ''.join(e.itertext())).replace(' ', ' ').replace(' ', ' ').replace('−', '-').replace('–', '-').strip()

def grid(tbl):
    """Expand a JATS/XHTML table into rows of cell strings (colspan/rowspan honoured)."""
    out, span = [], {}
    for tr in tbl.iter('tr'):
        row, col = [], 0
        cells = [c for c in tr if c.tag in ('td', 'th')]
        while cells or col in span:
            if col in span:
                t, left = span[col]; row.append(t); span[col] = (t, left - 1)
                if left - 1 == 0: del span[col]
                col += 1; continue
            if not cells: break
            cell = cells.pop(0); t = txt(cell)
            cs, rs = int(cell.get('colspan', 1) or 1), int(cell.get('rowspan', 1) or 1)
            for k in range(cs):
                row.append(t)
                if rs > 1: span[col] = (t, rs - 1)
                col += 1
        out.append(row)
    return out

def baseline_table(root):
    for tw in root.iter('table-wrap'):
        cap = txt(tw.find('caption')) if tw.find('caption') is not None else ''
        lab = txt(tw.find('label')) if tw.find('label') is not None else ''
        if re.search(r'baseline|demographic|characteristics', cap, re.I) and tw.find('.//table') is not None:
            return lab, cap, tw.find('.//table')
    return None

def arms(g):
    """Columns that are randomised arms: header has an n, and is not a total / p / effect column."""
    nh = next((i for i, r in enumerate(g) if any(MSD.match(c) or CNT.match(c) for c in r[1:])), 0)
    if not 1 <= nh <= 4: return []
    hdr = [' '.join(dict.fromkeys(r[j] for r in g[:nh] if j < len(r))) for j in range(max(map(len, g)))]
    cols = []
    for j, h in enumerate(hdr):
        if j == 0 or re.search(r'\btotal\b|\boverall\b|\ball\b|p.?value|^p$|\bp\b|statistic|difference|\bwhole\b|global|full sample|entire|'
                               r'drop.?outs?|completers?|retained|follow.?up|analy[sz]ed|excluded|withdr|lost|\bweeks?\b|\bmonths?\b|post|pre-', h, re.I): continue
        m = NHDR.search(h) or re.search(r'\((\d+)\)\s*$', h)
        if m and int(m.group(1)) >= 3: cols.append((j, int(m.group(1)), h))
    seen, uniq = set(), []
    for j, n, h in cols:                       # colspanned header copies repeat the same text
        if (h, n) not in seen: seen.add((h, n)); uniq.append((j, n, h))
    ns = [n for _, n, _ in uniq]
    if len(ns) >= 3 and any(abs(n - (sum(ns) - n)) <= 1 for n in ns): return []   # one column is the pooled sample
    return uniq

def dec(t): return len(t.split('.')[1]) if '.' in t else 0

def row_p(cells, ns):
    ms = [MSD.match(c) for c in cells]; cs = [CNT.match(c) for c in cells]
    if all(cs):
        k = [int(m.group(1)) for m in cs]; pc = [float(m.group(2)) for m in cs]
        if all(abs(100 * k[i] / ns[i] - pc[i]) <= 1.0 for i in range(len(k))) and all(ki <= ni for ki, ni in zip(k, ns)):
            tab = [[k[i], ns[i] - k[i]] for i in range(len(k))]
            if min(sum(r[0] for r in tab), sum(r[1] for r in tab)) == 0: return None
            return 'cat', float(stats.chi2_contingency(tab, correction=False)[1])
    if all(ms):
        mu = [float(m.group(1)) for m in ms]; sd = [float(m.group(2)) for m in ms]
        if all('.' not in m.group(2) for m in ms) and all(abs(u / 100 * n - s) <= 1.5 for u, s, n in zip(mu, sd, ns)): return None   # '% (n)', not mean (SD)
        if min(sd) <= 0 or any(s > 10 * (abs(u) + 1) for u, s in zip(mu, sd)): return None
        N = sum(ns); grand = sum(n * u for n, u in zip(ns, mu)) / N
        ssb = sum(n * (u - grand) ** 2 for n, u in zip(ns, mu)); ssw = sum((n - 1) * s * s for n, s in zip(ns, sd))
        dfb, dfw = len(ns) - 1, N - len(ns)
        if ssw <= 0 or dfw <= 0: return None
        # means are rounded: average the p-value over the rounding interval so identical rounded means do not give p = 1
        h = 0.5 * 10 ** -max(dec(m.group(1)) for m in ms); rng = np.random.default_rng(0)
        mu_s = np.array(mu)[None, :] + rng.uniform(-h, h, (400, len(mu))); nn = np.array(ns)
        grand = (mu_s * nn).sum(1, keepdims=True) / N
        F = ((nn * (mu_s - grand) ** 2).sum(1) / dfb) / (ssw / dfw)
        return 'cont', float(stats.f.sf(F, dfb, dfw).mean())
    return None

def score_one(f):
    try: root = etree.parse(str(f), etree.XMLParser(recover=True, huge_tree=True)).getroot()
    except Exception: return None
    bt = baseline_table(root)
    if not bt: return None
    lab, cap, tbl = bt; g = grid(tbl)
    if len(g) < 4: return None
    A = arms(g)
    if not 2 <= len(A) <= 4: return None
    ns = [n for _, n, _ in A]; res = []
    for r in g:
        if len(r) <= max(j for j, _, _ in A): continue
        p = row_p([r[j] for j, _, _ in A], ns)
        if p: res.append({'var': r[0][:80], 'kind': p[0], 'p': p[1], 'cells': [r[j] for j, _, _ in A]})
    seen, uniq = set(), []
    for x in res:
        key = tuple(x['cells'])
        if key not in seen: seen.add(key); uniq.append(x)
    title = root.find('.//article-title'); doi = root.find(".//article-id[@pub-id-type='doi']")
    ttl = txt(title) if title is not None else ''
    if re.search(r'cross-?over|within-subject', ttl + ' ' + cap, re.I): return None   # same people in every arm
    if len({tuple(x['cells']) for x in uniq if x['cells'][0] == x['cells'][1]}) == len(uniq): return None  # a column copied by a span
    cont = [x for x in uniq if x['kind'] == 'cont']
    if len(cont) < 5: return None                              # Carlisle: continuous variables only; categorical p-values are too discrete
    ps = [min(max(x['p'], 1e-12), 1 - 1e-12) for x in cont]
    z = [stats.norm.isf(p) for p in ps]                       # large p -> very negative z
    stouffer = sum(z) / math.sqrt(len(z))
    p_similar = float(stats.norm.cdf(stouffer))               # small = arms too alike
    p_diff = float(stats.norm.sf(stouffer))                   # small = arms too different
    ks = float(stats.kstest(ps, 'uniform').pvalue)
    return {'pmcid': f.stem, 'title': ttl, 'doi': doi.text.lower() if doi is not None and doi.text else None,
            'table': f'{lab} {cap}'[:200], 'arms': [h[:60] for _, _, h in A], 'ns': ns, 'k': len(uniq), 'n_cont': len(cont),
            'mean_p': sum(ps) / len(ps), 'share_p_gt_0_9': sum(p > 0.9 for p in ps) / len(ps), 'stouffer_z': stouffer,
            'p_similar': p_similar, 'p_diff': p_diff, 'ks': ks, 'rows': uniq}
