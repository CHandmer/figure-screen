"""Deterministic consistency battery over a directory of PMC JATS XML: statcheck p-values, SEM CR/AVE, Carlisle baselines.
  python scripts/battery.py <xml_dir> <out.json>
Per paper: statcheck counts and the inconsistent results, SEM blocks (only if a loading/AVE table exists), Carlisle score (only if a baseline table parses)."""
import sys, json, pathlib, concurrent.futures as cf
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import statcheck, sem_check, carlisle

def one(f):
    out = {'pmcid': f.stem}
    s = statcheck.check_xml(f)
    if s: out['stat'] = {'n': s['n'], 'n_inconsistent': s['n_inconsistent'], 'n_gross': s['n_gross'], 'n_material': s['n_material'], 'n_anti_material': s['n_anti_material'], 'n_anti_gross': s['n_anti_gross'], 'bad': [r for r in s['results'] if not r['consistent']]}
    m = sem_check.score_one(f)
    if m: out['sem'] = {'n_blocks': m['n_blocks'], 'n_bad': m['n_bad'], 'blocks': m['blocks']}
    try: k = carlisle.score_one(f)
    except Exception: k = None
    if k: out['carlisle'] = {kk: k[kk] for kk in ('k', 'n_cont', 'mean_p', 'p_similar', 'p_diff', 'table', 'arms', 'ns')}
    return out

def summarise(R, label):
    S = [r for r in R if r.get('stat', {}).get('n')]
    n = sum(r['stat']['n'] for r in S); inc = sum(r['stat']['n_inconsistent'] for r in S); gr = sum(r['stat']['n_gross'] for r in S)
    mat = sum(r['stat']['n_material'] for r in S); am = sum(r['stat']['n_anti_material'] for r in S); ag = sum(r['stat']['n_anti_gross'] for r in S)
    print(f'   anti-conservative material {am} ({100 * am / max(1, n):.2f}%) in {sum(r["stat"]["n_anti_material"] > 0 for r in S)} papers '
          f'({100 * sum(r["stat"]["n_anti_material"] > 0 for r in S) / max(1, len(S)):.1f}%); anti-conservative gross (non-sig reported as sig) {ag} ({100 * ag / max(1, n):.2f}%) in {sum(r["stat"]["n_anti_gross"] > 0 for r in S)} papers')
    print(f'   material (>2x off or gross) {mat} ({100 * mat / max(1, n):.1f}%) in {sum(r["stat"]["n_material"] > 0 for r in S)} papers')
    print(f'{label}: papers {len(R)}; with test statistics {len(S)}; results {n}; inconsistent {inc} ({100 * inc / max(1, n):.1f}%); gross {gr} ({100 * gr / max(1, n):.2f}%);'
          f' papers with >=1 inconsistency {sum(r["stat"]["n_inconsistent"] > 0 for r in S)} ({100 * sum(r["stat"]["n_inconsistent"] > 0 for r in S) / max(1, len(S)):.0f}%),'
          f' with >=1 gross {sum(r["stat"]["n_gross"] > 0 for r in S)}')
    sem = [r for r in R if 'sem' in r]; car = [r for r in R if 'carlisle' in r]
    print(f'   SEM papers {len(sem)} (inconsistent blocks {sum(r["sem"]["n_bad"] for r in sem)}/{sum(r["sem"]["n_blocks"] for r in sem)}); '
          f'Carlisle trials {len(car)} (p_similar<0.01: {sum(r["carlisle"]["p_similar"] < 0.01 for r in car)})')

if __name__ == '__main__':
    d, out = pathlib.Path(sys.argv[1]), sys.argv[2]
    files = sorted(d.glob('PMC*.xml'))
    with cf.ProcessPoolExecutor(6) as ex: R = list(ex.map(one, files, chunksize=20))
    json.dump(R, open(out, 'w'), default=float)
    summarise(R, d.name)
