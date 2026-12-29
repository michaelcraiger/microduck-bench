"""Load any contestant from its file: code (.py), a trained network (.pt) or a hand-written machine (.toml)."""

import ast
import builtins
import math
from pathlib import Path

SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs",
        "min",
        "max",
        "round",
        "float",
        "int",
        "bool",
        "str",
        "len",
        "range",
        "sum",
        "sorted",
        "list",
        "dict",
        "tuple",
        "set",
        "enumerate",
        "zip",
        "isinstance",
        "any",
        "all",
        "map",
        "filter",
        "reversed",
    )
}


def load_code(source):
    """Model-written controller: only `math` and basic builtins, no other imports, no underscore names."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) or (
            isinstance(node, ast.Import) and any(alias.name != "math" for alias in node.names)
        ):
            raise ValueError("only `import math` is allowed")
        if (isinstance(node, ast.Attribute) and node.attr.startswith("_")) or (
            isinstance(node, ast.Name) and node.id.startswith("__")
        ):
            raise ValueError("underscore names are not allowed")
    tree.body = [node for node in tree.body if not isinstance(node, ast.Import)]
    namespace = {"__builtins__": SAFE_BUILTINS, "math": math}
    exec(compile(tree, "controller", "exec"), namespace)
    return namespace["act"]


def load_controller(path, task, seed=0):
    """`seed` sets a network's own action noise, so give every attempt a different one."""
    path = Path(path)
    if path.suffix == ".py":
        return load_code(path.read_text())
    if path.suffix == ".pt":
        from duckbench.learners.policy import load_policy

        return load_policy(path, task.interface, seed)
    if path.suffix == ".toml":
        from microduck_mcp.behavior.machine import Machine

        return Machine.load(str(path))
    raise ValueError(f"not a controller: {path}")
