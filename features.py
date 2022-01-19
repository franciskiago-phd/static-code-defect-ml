import ast
import numpy as np


def extract_module_vector(source: str) -> np.ndarray:
    tree = ast.parse(source)
    n_funcs = 0
    n_classes = 0
    n_branches = 0
    n_try = 0
    n_calls = 0
    max_arg_count = 0

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            n_funcs += 1
            max_arg_count = max(max_arg_count, len(node.args.args))
        elif isinstance(node, ast.ClassDef):
            n_classes += 1
        elif isinstance(node, (ast.If, ast.For, ast.While, ast.IfExp)):
            n_branches += 1
        elif isinstance(node, ast.Try):
            n_try += 1
        elif isinstance(node, ast.Call):
            n_calls += 1

    loc = max(1, len(source.splitlines()))
    branch_density = n_branches / max(1, n_funcs)
    return np.array([loc, n_funcs, n_classes, n_branches, n_try, n_calls, max_arg_count, branch_density], dtype=float)
