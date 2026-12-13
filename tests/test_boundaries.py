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


def test_model_facing_code_cannot_reach_evaluator_internals() -> None:
    allowed = {"recon.evaluator.client", "recon.evaluator.stats"}
    violations = []
    for package in ("agents", "llm", "orchestrator"):
        for path in (SRC / "recon" / package).rglob("*.py"):
            internal = {
                name
                for name in _imports(path)
                if name.startswith("recon.evaluator.")
                and name.rsplit(".", 1)[0] not in allowed
                and name not in allowed
            }
            if internal:
                violations.append(f"{path.name} imports {sorted(internal)}")
    assert violations == []


def _module_path(name: str) -> Path | None:
    base = SRC / Path(*name.split("."))
    return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.exists()), None)


def _reachable(root: str) -> set[str]:
    seen: set[str] = set()
    todo = [root]
    while todo:
        name = todo.pop()
        path = _module_path(name)
        if name in seen or path is None:
            continue
        seen.add(name)
        todo += [n for n in _imports(path) if n.startswith("recon.")]
    return seen


def test_the_dashboard_cannot_reach_prices_the_evaluator_the_vault_or_models() -> None:
    reached = _reachable("recon.dashboard.app")
    blocked = ("recon.evaluator", "recon.llm", "recon.orchestrator.graph", *PRICE_MODULES)
    assert "recon.orchestrator.progress" in reached
    assert sorted(m for m in reached if m.startswith(blocked)) == []
    for module in reached:
        tree = ast.parse(_module_path(module).read_text())  # type: ignore[union-attr]
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Ledger":
                readonly = {k.arg: k.value for k in node.keywords}.get("readonly")
                assert isinstance(readonly, ast.Constant) and readonly.value is True, module
