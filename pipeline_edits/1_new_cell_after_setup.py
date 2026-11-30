# OUR CONTRIBUTIONS: find the lab-notebook output (ntl_ours/) and share its folder with every stage via $NTL_OURS
import sklearn
_hits = sorted(glob.glob('/kaggle/input/**/ntl_ours/typo_rules.json', recursive=True))
os.environ['NTL_OURS'] = os.path.dirname(_hits[0]) if _hits else ''
print('NTL_OURS =', os.environ['NTL_OURS'] or 'NOT FOUND (original pipeline behaviour)', '| sklearn', sklearn.__version__)
if _hits:
    print(sorted(os.listdir(os.environ['NTL_OURS'])))
