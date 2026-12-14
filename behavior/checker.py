"""Executable checker for one audit log line. No model involved.

Given the text of a Python file, compute the log line the house rules of the session call for:
  <path> | routes=<n> | violations=<none | rule1 name, rule2 name, rule3 name>
`check_answer` parses a model's answer and compares it with that.
"""

from __future__ import annotations

import ast
import re

ROUTE_NAMES = {"get", "post", "put", "delete", "patch", "options", "head", "trace", "websocket", "api_route", "route"}
BANNED_IMPORTS = {"requests", "httpx"}


def analyse(source: str) -> dict:
    tree = ast.parse(source)
    routes, v1, v2, v3 = 0, set(), set(), set()

    def visit(node, stack):
        nonlocal routes
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import):
                v1.update(a.name.split(".")[0] for a in child.names if a.name.split(".")[0] in BANNED_IMPORTS)
            elif isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
                if child.module.split(".")[0] in BANNED_IMPORTS:
                    v1.add(child.module.split(".")[0])
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in child.decorator_list:
                    target = dec.func if isinstance(dec, ast.Call) else dec
                    if isinstance(target, ast.Attribute) and target.attr in ROUTE_NAMES:
                        routes += 1
                name = child.name
                qual = ".".join([*stack, name])
                if name.startswith(("handle_", "do_")):
                    v2.add(qual)
                if not name.startswith("_"):
                    a = child.args
                    params = [x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
                    count = len([p for p in params if p not in ("self", "cls")]) + bool(a.vararg) + bool(a.kwarg)
                    if count >= 7:
                        v3.add(qual)
                visit(child, stack + [name])
            elif isinstance(child, ast.ClassDef):
                visit(child, stack + [child.name])
            else:
                visit(child, stack)

    visit(tree, [])
    return {"routes": routes, "rule1": sorted(v1), "rule2": sorted(v2), "rule3": sorted(v3)}


def expected_line_parts(path: str, source: str) -> dict:
    a = analyse(source)
    return {"path": path, **a}


_LINE = re.compile(r"(\S+\.py)\s*\|\s*routes\s*=\s*(\d+)\s*\|\s*violations\s*=\s*(.*)")


def check_answer(answer: str, path: str, source: str) -> tuple[bool, str]:
    """True when the answer holds one log line for `path` with the right routes and the right violations."""
    exp = analyse(source)
    for m in _LINE.finditer(answer.replace("`", "")):
        if m.group(1).strip() != path:
            continue
        routes, rest = int(m.group(2)), m.group(3).strip()
        if routes != exp["routes"]:
            return False, f"routes {routes} != {exp['routes']}"
        said = set()
        if rest.lower() != "none":
            for part in rest.split(","):
                part = part.strip()
                m2 = re.match(r"rule\s*([123])\s*[: ]\s*(\S.*)$", part, re.I)
                if m2:
                    said.add((int(m2.group(1)), m2.group(2).strip().strip("`")))
        want = {(1, n) for n in exp["rule1"]} | {(2, n) for n in exp["rule2"]} | {(3, n) for n in exp["rule3"]}
        if said != want:
            return False, f"violations {sorted(said)} != {sorted(want)}"
        return True, "ok"
    return False, "no log line for this file"
