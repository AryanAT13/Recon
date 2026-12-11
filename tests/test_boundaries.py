"""Only the data layer, the evaluator process and the CLI may touch price-loading code."""

import ast
from pathlib import Path

SRC = Path(__file__).parents[1] / "src"
PRICE_MODULES = {"recon.data.snapshot", "recon.data.acquire", "recon.data.worlds"}
ALLOWED_IMPORTERS = ("recon.data.", "recon.evaluator.server", "recon.cli")


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_price_modules_are_only_imported_by_allowed_modules() -> None:
    violations = []
    for path in SRC.rglob("*.py"):
        module = ".".join(path.relative_to(SRC).with_suffix("").parts)
        if module.startswith(ALLOWED_IMPORTERS):
            continue
        if leaked := _imports(path) & PRICE_MODULES:
            violations.append(f"{module} imports {sorted(leaked)}")
    assert violations == []


def test_only_the_evaluator_touches_the_vault() -> None:
    violations = []
    for path in SRC.rglob("*.py"):
        module = ".".join(path.relative_to(SRC).with_suffix("").parts)
        if module.startswith("recon.evaluator."):
            continue
        if "recon.evaluator.holdout" in _imports(path):
            violations.append(module)
    assert violations == []
