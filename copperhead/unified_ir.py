"""Unified IR: one analysis view shared by every Copperhead engine.

Extracted from the Python AST (always available) and enriched with
Numba typed-IR facts when Numba is installed (see numba_bridge).
The semantic optimizer and backend selector consume hints from here;
Copperhead remains the correctness authority -- hints never override
proof guards or differential verification.
"""
import ast
from dataclasses import dataclass, field


@dataclass
class LoopInfo:
    kind: str            # 'for' | 'while'
    target: str = ""
    iterable: str = ""
    nested_depth: int = 0
    has_prange: bool = False


@dataclass
class FunctionIR:
    name: str
    params: list = field(default_factory=list)
    loops: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    globals_used: list = field(default_factory=list)
    returns: int = 0
    branches: int = 0
    numba: dict = field(default_factory=dict)   # typed-IR facts, if any

    @property
    def hints(self):
        """Optimizer/selector hints derived from the IR."""
        h = []
        if any(l.has_prange for l in self.loops):
            h.append("prange: parallel loop present, numba parallel=True")
        if len(self.loops) >= 2:
            h.append("nested loops: vectorisation / loop-idiom candidate")
        if self.loops and not self.calls:
            h.append("pure loop kernel: algorithm substitution candidate")
        if self.branches:
            h.append("branchy: branch-aware probe verification required")
        if self.globals_used:
            h.append("globals used: guard values, never replay impure calls")
        if self.numba.get("return_type"):
            h.append(f"numba typed return: {self.numba['return_type']}")
        return h

    def summary(self):
        return {
            "name": self.name, "params": self.params,
            "loops": [vars(l) for l in self.loops],
            "calls": self.calls, "globals_used": self.globals_used,
            "returns": self.returns, "branches": self.branches,
            "numba": self.numba, "hints": self.hints,
        }


def from_ast(tree, name=""):
    """Build FunctionIR from a FunctionDef AST node."""
    ir = FunctionIR(name=name or getattr(tree, "name", ""))
    if tree is None:
        return ir
    ir.params = [a.arg for a in tree.args.posonlyargs + tree.args.args]
    param_set = set(ir.params)
    assigned = set()

    def visit(node, depth):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.For, ast.While)):
                info = LoopInfo(
                    kind="for" if isinstance(child, ast.For) else "while",
                    nested_depth=depth)
                if isinstance(child, ast.For):
                    info.target = ast.unparse(child.target) \
                        if hasattr(ast, "unparse") else ""
                    info.iterable = ast.unparse(child.iter) \
                        if hasattr(ast, "unparse") else ""
                    info.has_prange = "prange" in info.iterable
                ir.loops.append(info)
                visit(child, depth + 1)
                continue
            if isinstance(child, ast.Call):
                f = child.func
                ir.calls.append(
                    f.id if isinstance(f, ast.Name)
                    else f.attr if isinstance(f, ast.Attribute) else "?")
            elif isinstance(child, ast.Return):
                ir.returns += 1
            elif isinstance(child, ast.If):
                ir.branches += 1
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                assigned.add(child.id)
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                if child.id not in param_set and child.id not in assigned \
                        and child.id not in ir.globals_used:
                    ir.globals_used.append(child.id)
            visit(child, depth)

    visit(tree, 0)
    return ir
