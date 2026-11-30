# DEMO RESULTS (full pipeline) + LIVE predictor (fast CPU stage of the same pipeline + our C1 rules)
import re, sys
sys.path.insert(0, os.getcwd())
from ntl660_readout import core_votes
LABELS18 = sorted(pd.read_csv(os.path.join(DATA, 'train.csv')).model.unique())
_R = json.load(open(os.path.join(os.environ.get('NTL_OURS', ''), 'typo_rules.json'), encoding='utf-8'))
RULES = _R['rules'] + _R['hand']

def predict_fast(text, show=True):
    """Seconds, CPU only: the pipeline's pool-trained SVC / TF-IDF / distortion readouts, then our typography rules."""
    z = sum(core_votes(PREFIT, [text]).values())[0]
    p = np.exp(z - z.max()); p /= p.sum()
    fired = [r['name'] for r in RULES if (r['pattern'] in text if r['kind'] == 'literal' else re.search(r['pattern'], text))]
    bad = np.zeros(len(LABELS18), bool)
    for r in RULES:
        if r['name'] in fired: bad |= np.isin(LABELS18, r['forbid'])
    if (~bad).any(): p = np.where(bad, 0.0, p); p /= p.sum()
    top = np.argsort(-p)[:3]
    if show:
        print('Prediction :', LABELS18[top[0]])
        print('Top 3      :', ', '.join(f'{LABELS18[i]} ({p[i]:.0%})' for i in top))
        print('Family     :', LABELS18[top[0]].split('-')[0])
        print('Rules fired:', ', '.join(sorted(set(fired))) or 'none')
    return LABELS18[top[0]], [LABELS18[i] for i in top]

if 'OUT' in globals() and 'V1_TEST_CSV' in globals() and os.path.exists('/kaggle/working/demo_truth.csv') and os.path.exists(OUT):
    _t = pd.read_csv('/kaggle/working/demo_truth.csv')
    _s = pd.read_parquet(OUT).set_index('id')
    _t['full_pipeline'] = _s.loc[_t.id, 'model'].values
    if 'P_final' in globals() and len(P_final) == len(_s):
        _pos = {i: k for k, i in enumerate(pd.read_csv(V1_TEST_CSV, dtype={'id': str}).id)}
        _t['full_top3'] = [', '.join(f'{labels[j]} ({P_final[_pos[i], j]:.0%})' for j in np.argsort(-P_final[_pos[i]])[:3]) for i in _t.id]
    _t['fast_stage'] = [predict_fast(x, show=False)[0] for x in _t.text]
    for c in ('full_pipeline', 'fast_stage'):
        _t[c + '_correct'] = _t[c] == _t.source
        _t[c + '_family_correct'] = _t[c].str.split('-').str[0] == _t.source.str.split('-').str[0]
    _t.drop(columns='text').to_csv('/kaggle/working/demo_results.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_colwidth', 80)
    print(_t.drop(columns='text').to_string(index=False))
    print(f"\nFull pipeline: {_t.full_pipeline_correct.sum()}/{len(_t)} exact, {_t.full_pipeline_family_correct.sum()}/{len(_t)} family")
    print(f"Fast stage   : {_t.fast_stage_correct.sum()}/{len(_t)} exact, {_t.fast_stage_family_correct.sum()}/{len(_t)} family")

# LIVE in class: paste a fresh paragraph below and run only this cell (after the setup cells).
LIVE_TEXT = r""""""
if LIVE_TEXT.strip():
    predict_fast(LIVE_TEXT.strip())
