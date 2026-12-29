"""statcheck-style recomputation of p-values from reported test statistics in JATS full text (after Nuijten et al. 2016).
Patterns: t(df) = x, F(d1, d2) = x, chi2(df) = x / χ2(df, N = n) = x, r(df) = x, z = x, each followed by p =/</> y.
A result is inconsistent when no value of the statistic within its rounding interval gives the reported p (two-tailed;
a one-tailed reading is accepted when the paper says one-tailed / one-sided). It is a gross inconsistency when the
recomputed p and the reported p fall on different sides of 0.05.
Usable as a library: check_text(text) -> list of results; check_xml(path) -> dict per paper."""
import re, math
from scipy import stats
from lxml import etree

DASH = str.maketrans({'−': '-', '–': '-', ' ': ' ', ' ': ' ', ' ': ' ', '﹤': '<', '＜': '<', '﹥': '>', '＝': '='})
NUM = r'(-?\s?\d*\.?\d+)'
# A period can end the sentence. Reject a decimal prefix only if another digit or .digit follows.
P = r'[,;]\s*(?:<i>)?p(?:</i>)?\s*([<>=≤≥])\s*(\d(?:\.\d+)?\s*[x×]\s*10\s*-\s*\d+|\d(?:\.\d+)?[eE]-\d+|(?:0?\.\d+|1(?:\.0+)?)(?!\d|\.\d))'
PATS = [
    ('t', re.compile(rf'\bt\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*{NUM}\s*{P}', re.I)),
    ('F', re.compile(rf'\bF\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*{NUM}\s*{P}')),
    ('chi2', re.compile(rf'(?:χ2|χ²|chi-?square[d]?|X2|Χ2)\s*\(\s*(\d+)\s*(?:,\s*N\s*=\s*\d+\s*)?\)\s*=\s*{NUM}\s*{P}', re.I)),
    ('r', re.compile(rf'\br\s*\(\s*(\d+)\s*\)\s*=\s*{NUM}\s*{P}')),
    ('z', re.compile(rf'\b[zZ]\s*=\s*{NUM}\s*{P}')),
]

def _p(kind, df, x):
    x = abs(x)
    if kind == 't': return 2 * stats.t.sf(x, df[0])
    if kind == 'F': return stats.f.sf(x, df[0], df[1])
    if kind == 'chi2': return stats.chi2.sf(x, df[0])
    if kind == 'z': return 2 * stats.norm.sf(x)
    if kind == 'r':
        if x >= 1: return 0.0
        t = x * (df[0] / (1 - x * x)) ** 0.5; return 2 * stats.t.sf(t, df[0])

def _pval(s):
    s = s.replace(' ', '')
    m = re.match(r'(\d(?:\.\d+)?)[x×]10-?(\d+)', s)
    return float(m.group(1)) * 10 ** -int(m.group(2)) if m else float(s)

def check_text(text, one_tailed_ok=False):
    text = text.translate(DASH); out = []
    for kind, pat in PATS:
        for m in pat.finditer(text):
            g = m.groups(); nd = {'t': 1, 'F': 2, 'chi2': 1, 'r': 1, 'z': 0}[kind]
            df = [float(v) for v in g[:nd]]; xs = g[nd].replace(' ', ''); op = g[nd + 1].replace('≤', '<').replace('≥', '>'); pr = _pval(g[nd + 2])
            x = float(xs); dp = len(xs.split('.')[1]) if '.' in xs else 0; h = 0.5 * 10 ** -dp
            if kind == 'r' and abs(x) > 1: continue
            lo, hi = sorted((_p(kind, df, abs(x) + h), _p(kind, df, max(0, abs(x) - h))))   # p falls as the statistic grows
            pc = _p(kind, df, x)
            praw = g[nd + 2].replace(' ', '')
            if re.search(r'[x×eE]', praw):                                  # scientific: rounding is relative to the mantissa
                mant = re.split(r'[x×eE]', praw)[0]; ph = 0.5 * 10 ** -(len(mant.split('.')[1]) if '.' in mant else 0) * pr / float(mant)
            else: ph = 0.5 * 10 ** -(len(praw.split('.')[1]) if '.' in praw else 0)
            def ok(lo, hi):
                if op == '=': return lo - ph <= pr <= hi + ph
                if op == '<': return lo < pr
                return hi > pr
            cons = ok(lo, hi) or (one_tailed_ok and kind in ('t', 'z') and ok(lo / 2, hi / 2))
            sig_rep = pr <= 0.05 if op == '<' else pr < 0.05 if op == '=' else False
            gross = (not cons) and ((pc < 0.05) != sig_rep) and not (op == '>' and pr >= 0.05 and pc >= 0.05)
            # material: off by more than a factor of 2 (or the inequality is wrong by that much), not just a last-digit rounding slip
            material = (not cons) and (gross or (op == '=' and pr > 0 and (pc <= 0 or abs(math.log10(max(pr, 1e-300)) - math.log10(max(pc, 1e-300))) > 0.301))
                                       or (op == '<' and lo > 2 * pr) or (op == '>' and hi < pr / 2))
            anti = (not cons) and ((op == '=' and pr < lo - ph) or (op == '<' and pr <= lo))
            out.append({'kind': kind, 'material': bool(material), 'anti': bool(anti), 'df': df, 'stat': x, 'op': op, 'p_rep': pr, 'p_calc': pc, 'consistent': bool(cons), 'gross': bool(gross),
                        'text': text[max(0, m.start() - 60): m.end() + 10]})
    return out

def body_text(root):
    body = root.find('.//body')
    return ' '.join(''.join(body.itertext()).split()) if body is not None else ''

def check_xml(path):
    try: root = etree.parse(str(path), etree.XMLParser(recover=True, huge_tree=True)).getroot()
    except Exception: return None
    t = body_text(root)
    if not t: return None
    one = bool(re.search(r'one-?tailed|one-?sided|directional hypothes', t, re.I))
    res = check_text(t, one)
    corrected = bool(re.search(r'bonferroni|holm|fdr|false discovery|benjamini|tukey|sidak|šidák|corrected|permutation|adjusted p', t, re.I))
    for r in res:    # a conservative p in a paper that corrects for multiple comparisons is expected, not an error
        if corrected and not r['anti'] and not r['gross']: r['material'] = False
    return {'n': len(res), 'n_inconsistent': sum(not r['consistent'] for r in res), 'n_gross': sum(r['gross'] for r in res), 'n_material': sum(r['material'] for r in res),
            'n_anti_material': sum(r['material'] and r['anti'] for r in res), 'n_anti_gross': sum(r['gross'] and r['anti'] for r in res), 'corrected': corrected, 'results': res}

if __name__ == '__main__':
    tests = ['t(28) = 2.20, p = .036', 't(28) = 2.20, p = .36', 'F(1, 56) = 4.10, p < .05', 'F(2, 120) = 2.10, p < .05', 'χ2(1) = 3.84, p = .05', 'r(48) = .30, p = .034', 'z = 1.50, p = .01']
    for s in tests: print(s, '->', [(r['consistent'], r['gross'], round(r['p_calc'], 4)) for r in check_text(s)])
