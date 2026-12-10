"""Internal-consistency check of SEM measurement-model tables (PMC JATS XML).
Standardised loadings determine composite reliability and AVE exactly:
  CR = (sum l)^2 / ((sum l)^2 + sum(1 - l^2)),  AVE = mean(l^2)
Reported CR/AVE that cannot come from the reported loadings (beyond rounding) mean the numbers were not computed from one model.
score_one(xml_path) -> blocks found and the inconsistent ones."""
import sys, re, json, pathlib, concurrent.futures as cf
from lxml import etree
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import carlisle
txt, grid, log = carlisle.txt, carlisle.grid, carlisle.log
NUM = re.compile(r'^\s*(0?\.\d{2,4}|1\.000?)\s*[*†‡a-z]*\s*$')

def cols(hdr):
    """Index of the loading, CR and AVE columns in a header row."""
    f = lambda pat: next((j for j, h in enumerate(hdr) if re.search(pat, h, re.I)), None)
    return f(r'loading|^λ|factor load|outer load|std\.? ?est|standardi[sz]ed'), f(r'\bCR\b|composite reliab|\bC\.R\.|rho_?c|ρc'), f(r'\bAVE\b|average variance')

def check(g):
    """Walk rows; a construct block is the rows from one CR/AVE value to the next. Returns per-construct comparisons."""
    for hi in range(min(4, len(g))):
        L, C, A = cols(g[hi])
        if L is not None and (C is not None or A is not None): break
    else: return []
    out, cur, name, dp = [], None, '', [0]
    def num(r, j):
        if j is None or j >= len(r): return None
        m = NUM.match(r[j])
        if not m: return None
        dp[0] = max(dp[0], len(m.group(1).split('.')[1])) if j == L else dp[0]; return float(m.group(1))
    for r in g[hi + 1:]:
        l, cr, ave = num(r, L), num(r, C), num(r, A)
        if cr is not None or ave is not None:
            if cur and (cur['cr'] is not None or cur['ave'] is not None) and cur['l'] and (cr, ave) != (cur['cr'], cur['ave']): out.append(cur)
            if not cur or (cr, ave) != (cur['cr'], cur['ave']): cur = {'construct': (r[0] or name)[:60], 'l': [], 'cr': cr, 'ave': ave}
        elif l is None and r and r[0] and not any(num(r, j) for j in range(len(r))): name = r[0]
        if l is not None and cur is not None and 0.2 <= l <= 1: cur['l'].append(l)
    if cur and cur['l']: out.append(cur)
    res = []
    for b in out:
        ls = b['l']
        if len(ls) < 2: continue
        # CR and AVE rise with every loading, so rounding every loading down/up by half a unit bounds them; the reported value also has rounding
        h = 0.5 * 10 ** -max(2, dp[0]); lo, hi = [max(0, x - h) for x in ls], [min(1, x + h) for x in ls]
        CR = lambda v: sum(v) ** 2 / (sum(v) ** 2 + sum(1 - x * x for x in v)); AV = lambda v: sum(x * x for x in v) / len(v)
        slack = 0.0051
        b.update(cr_calc=round(CR(ls), 4), ave_calc=round(AV(ls), 4), cr_range=[round(CR(lo), 4), round(CR(hi), 4)], ave_range=[round(AV(lo), 4), round(AV(hi), 4)],
                 cr_bad=b['cr'] is not None and not CR(lo) - slack <= b['cr'] <= CR(hi) + slack,
                 ave_bad=b['ave'] is not None and not AV(lo) - slack <= b['ave'] <= AV(hi) + slack)
        res.append(b)
    return res

def score_one(f):
    try: root = etree.parse(str(f), etree.XMLParser(recover=True, huge_tree=True)).getroot()
    except Exception: return None
    blocks = []
    for tw in root.iter('table-wrap'):
        t = tw.find('.//table')
        if t is None: continue
        head = ' '.join(txt(c) for c in list(t.iter('th', 'td'))[:30])
        if not (re.search(r'\bAVE\b|average variance', head, re.I) and re.search(r'load', head, re.I)): continue
        lab = tw.find('label'); b = check(grid(t))
        for x in b: x['table'] = txt(lab) if lab is not None else ''
        blocks += b
    if not blocks: return None
    title = root.find('.//article-title'); doi = root.find(".//article-id[@pub-id-type='doi']"); j = root.find('.//journal-title')
    nb = sum(b['cr_bad'] or b['ave_bad'] for b in blocks)
    return {'pmcid': f.stem, 'title': txt(title) if title is not None else '', 'doi': doi.text.lower() if doi is not None and doi.text else None,
            'journal': txt(j) if j is not None else '', 'n_blocks': len(blocks), 'n_bad': nb, 'blocks': blocks}
