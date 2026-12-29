"""Score any contestant on the same held-out starts with the rendered camera.

    evaluate.py soccer | py:<controller.py> | ppo:<checkpoint.pt> ...
"""
import ast, json, math, multiprocessing as mp, sys
from bench import EVAL_SEEDS, ROOT, BenchSim, episode

SOCCER = str(ROOT / "microduck-mcp/machines/soccer.toml")
SAFE = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n) for n in
        "abs min max round float int bool str len range sum sorted list dict tuple set enumerate zip isinstance any all map filter reversed".split()}


def load_py(src):
    """Model-written controller: math only, no imports, dunders or builtins beyond SAFE."""
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)) and not (
                isinstance(n, ast.Import) and all(a.name == "math" for a in n.names)):
            raise ValueError("only `import math` is allowed")
        if isinstance(n, ast.Attribute) and n.attr.startswith("_") or isinstance(n, ast.Name) and n.id.startswith("__"):
            raise ValueError("underscore names are not allowed")
    tree.body = [n for n in tree.body if not isinstance(n, ast.Import)]
    ns = {"__builtins__": SAFE, "math": math}
    exec(compile(tree, "controller", "exec"), ns)
    return ns["act"]


def make(spec, seed=0):
    kind, _, arg = spec.partition(":")
    if kind == "soccer":
        return dict(machine=SOCCER)
    if kind == "py":
        return dict(controller=load_py(open(arg).read()))
    if kind in ("ppo", "rl"):
        from importlib import import_module
        load_controller = import_module("ppo" if kind == "ppo" else "mbrl").load_controller
        return dict(controller=load_controller(arg, seed))      # seed: the policy's own action noise
    raise ValueError(spec)


_sim = None
def _job(job):
    global _sim
    spec, seed = job
    if _sim is None:
        _sim = BenchSim(camera=True)
    return spec, episode(_sim, seed, **make(spec, seed))


def evaluate(specs, seeds=EVAL_SEEDS, procs=10):
    jobs = [(s, k) for s in specs for k in seeds]
    out = {s: [] for s in specs}
    with mp.get_context("spawn").Pool(min(procs, len(jobs))) as pool:
        for spec, r in pool.imap_unordered(_job, jobs):
            out[spec].append(r)
    return {s: sorted(v, key=lambda r: r["seed"]) for s, v in out.items()}


def summary(rs):
    ok = [r for r in rs if r["success"]]
    return dict(n=len(rs), success=len(ok), fell=sum(r["reason"] == "fell" for r in rs),
                timeout=sum(r["reason"] == "out of time" for r in rs),
                errors=sum("error" in r["reason"] for r in rs),
                median_s=round(sorted(r["sim_s"] for r in ok)[len(ok) // 2], 1) if ok else None)


if __name__ == "__main__":
    res = evaluate(sys.argv[1:])
    for s, rs in res.items():
        print(s, json.dumps(summary(rs)))
