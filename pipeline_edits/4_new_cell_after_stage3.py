# OUR C1: mined typography rules, applied after Stage 3. If anything fails the submission stays exactly as Stage 3 left it.
import re as _re

def ours_typo(texts, preds, P, labels, rules):
    """Switch a prediction only when it breaks a rule; the new label is the most likely allowed one under P."""
    lab = np.asarray(labels); preds = np.asarray(preds, dtype=object).copy(); changed = []
    tests = []
    for r in rules:
        m = np.isin(lab, r['forbid'])
        if r['kind'] == 'literal':
            tests.append((lambda t, p=r['pattern']: p in t, m))
        else:
            tests.append((lambda t, rg=_re.compile(r['pattern']): rg.search(t) is not None, m))
    pos = {l: i for i, l in enumerate(labels)}
    for i, t in enumerate(texts):
        bad = np.zeros(len(lab), bool)
        for f, m in tests:
            if f(t):
                bad |= m
        if bad[pos[preds[i]]] and (~bad).any():
            q = np.where(bad, 0.0, P[i])
            if q.sum() > 0:
                preds[i] = lab[q.argmax()]; changed.append(i)
    return preds, changed

try:
    _R = json.load(open(os.path.join(os.environ.get('NTL_OURS', ''), 'typo_rules.json'), encoding='utf-8'))
    _rules = _R['rules'] + _R['hand']
    _q = pd.read_csv(V1_TEST_CSV, dtype={'id': str})
    _texts = _q.text.fillna('').astype(str).tolist()
    _sub = pd.read_parquet(OUT)
    assert _sub.id.astype(str).tolist() == _q.id.tolist()
    _labels = sorted(pd.read_csv(os.path.join(DATA, 'train.csv')).model.unique())
    if FAST_COMMIT:
        _P = np.full((len(_q), len(_labels)), 1.0 / len(_labels))
        _new, _changed = ours_typo(_texts, _sub.model.values, _P, _labels, _rules)
        print(f'C1 smoke ok: {len(_R["rules"])} mined + {len(_R["hand"])} hand rules, {len(_changed)} of {len(_q)} smoke rows would change')
    elif 'P_final' in globals() and len(P_final) == len(_q):
        _new, _changed = ours_typo(_texts, _sub.model.values, P_final, _labels, _rules)
        _sub['model'] = _new
        assert _sub.model.isin(_labels).all() and _sub.id.is_unique and len(_sub) == len(_q)
        _sub.to_parquet(OUT, index=False)
        print(f'C1: {len(_R["rules"])} mined + {len(_R["hand"])} hand rules changed {len(_changed)} predictions')
        print(_sub.model.value_counts().to_string())
    else:
        print('C1 skipped: Stage-3 probabilities not available, submission unchanged')
except Exception as _e:
    print('C1 skipped, submission unchanged:', repr(_e))

_final = pd.read_parquet(OUT)
assert _final.columns.tolist() == ['id', 'model'] and _final.id.is_unique and len(_final) == len(pd.read_csv(V1_TEST_CSV))
