"""Every saved flip version on 30 unseen starts: flipscore.py [run-folder prefix]"""
import collections, json, multiprocessing as mp, re, sys
from flip import *
from evaluate import load_py
_s = {}
def job(a):
    p, seed = a; h = int(re.search(r"flip(\d+)_", p).group(1)) / 100
    if h not in _s: _s[h] = FlipSim(h)
    try: return p, episode(_s[h], seed, load_py(open(p).read()))
    except Exception as e: return p, dict(success=False, clean=False, error=repr(e))
if __name__ == "__main__":
    ps = [str(p.relative_to(HERE)) for p in sorted((HERE / "runs").glob((sys.argv[1] if len(sys.argv) > 1 else "flip") + "*/v*.py"))]; ps = ps if len(sys.argv) < 3 else [p for p in ps if p[-6:-3] in sys.argv[2:]]
    R = collections.defaultdict(list)
    with mp.get_context("spawn").Pool(6) as pool:
        for p, r in pool.imap_unordered(job, [(p, s) for p in ps for s in EVAL_SEEDS]): R[p].append(r)
    for p in ps:
        v = R[p]; f = lambda k: sum(bool(r.get(k)) for r in v)
        print(p[5:], "success", f("success"), "clean", f("clean"), "| inverted in air", f("airborne_inverted"), "feet first", sum(r.get("first_touch") == ["foot"] for r in v), "peak g", round(np.median([r.get("peak_g", 0) for r in v])), "errors", f("error"), "| takeoff deg", np.median([r.get("takeoff_rot") or 0 for r in v]), "touched platform upside down", f("bad_inversion"), "non-foot on platform", dict(collections.Counter(x for r in v for x in r.get("platform_other", []))))
    json.dump(R, open(HERE / "runs/flip_scores.json", "w"))
