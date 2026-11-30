# OUR C3: patch the Stage-2 PB-115 head to use the CV-fitted blend weights (falls back to the hand weights 28/14/34/24)
_p = Path('/kaggle/temp/v1/v1_stage.py')
_s = _p.read_text()
_old = "p18 = np.clip(0.28 * p18_lr + 0.14 * p18_lda + 0.34 * np.mean(p18_lgb_list, axis=0) + 0.24 * p18_svc, 1e-8, 1.0)"
_new = """_w = dict(lr=0.28, lda=0.14, lgb=0.34, svc=0.24)
    try:
        _j = json.load(open(os.path.join(os.environ.get('NTL_OURS', ''), 'pb115_weights.json')))
        if _j.get('adopted'):
            _w = {k: float(_j['weights'][k]) for k in _w}
    except Exception as _e:
        print('C3: fitted weights not used:', repr(_e), flush=True)
    print('C3: PB115 blend weights', _w, flush=True)
    p18 = np.clip(_w['lr'] * p18_lr + _w['lda'] * p18_lda + _w['lgb'] * np.mean(p18_lgb_list, axis=0) + _w['svc'] * p18_svc, 1e-8, 1.0)"""
assert _s.count(_old) == 1, 'v1_stage.py changed: C3 patch anchor not found'
_s = _s.replace(_old, _new)
compile(_s, str(_p), 'exec')
_p.write_text(_s)
print('C3 patch applied to', _p)
