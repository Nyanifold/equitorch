"""Check the frozen Phase 4 test inventory without importing test modules."""

import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
NODE_SHA256 = "b6d0aed1c8a3949a5810c3c79edfb6405890ffdbf2767a08179fa9dfaf125153"


def definitions(tree, prefix=""):
    """Yield inventory names, preserving class qualification."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield from definitions(node, prefix + node.name + ".")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                yield prefix + node.name


def main():
    """Validate the inventory and optionally a full pytest collection log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-log", type=Path)
    args = parser.parse_args()
    raw = (ROOT / "dev-docs/53-test-inventory-raw-2026-11-24.md").read_text()
    annotated = (ROOT / "dev-docs/54-test-reorg-annotated-2026-11-24.md").read_text()
    source = re.findall(r"^- `([^`]+::[^`]+)`$", raw, re.M)
    rows = re.findall(
        r"^- `([^`]+)::([^`]+)` \| action=`[^`]+` \| target=`([^`]+)`",
        annotated, re.M,
    )
    expected = Counter(f"{target}::{name}" for _, name, target in rows)
    targets = {target for _, _, target in rows}
    tests = ROOT / "equitorch/tests"
    files = {str(p.relative_to(ROOT)) for p in tests.rglob("test_*.py")}
    actual = Counter()
    imports = []
    helpers = []
    for path in sorted(tests.rglob("*.py")):
        relative = str(path.relative_to(ROOT))
        tree = ast.parse(path.read_text(), filename=relative)
        if relative in files:
            actual.update(f"{relative}::{name}" for name in definitions(tree))
        if "utils" in path.relative_to(tests).parts or path.name == "_helpers.py":
            for node in ast.walk(tree):
                if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and node.name.startswith("test")) or (
                    isinstance(node, ast.ClassDef) and node.name.startswith("Test")
                ):
                    helpers.append(f"{relative}:{node.lineno}:{node.name}")
        package = ".".join(path.relative_to(ROOT).with_suffix("").parts[:-1])
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = importlib.util.resolve_name("." * node.level + module, package)
                modules = [module, *(module + "." + alias.name for alias in node.names)]
            elif isinstance(node, ast.Call) and node.args:
                function = node.func
                name = function.id if isinstance(function, ast.Name) else getattr(function, "attr", "")
                if name in {"import_module", "__import__"} and isinstance(node.args[0], ast.Constant):
                    value = node.args[0].value
                    if isinstance(value, str):
                        modules = [value]
            if any(any(part.startswith("test_") for part in module.split(".")) for module in modules):
                imports.append(f"{relative}:{node.lineno}")
    missing, extra = expected - actual, actual - expected
    result = {
        "root_test_files": len(list(tests.glob("test_*.py"))),
        "markdown_reports": len(list(tests.rglob("*.md"))),
        "test_files": len(files),
        "target_directories": len({str(Path(p).parent) for p in targets}),
        "inventory_definitions": len(source),
        "ast_definitions": actual.total(),
        "missing": missing.total(), "extra": extra.total(),
        "duplicates": sum(count - 1 for count in actual.values()),
        "cross_test_imports": imports, "helper_collectible_definitions": helpers,
    }
    valid = (
        len(source) == len(rows) == actual.total() == 1687
        and Counter(source) == Counter(f"{old}::{name}" for old, name, _ in rows)
        and files == targets and len(files) == 284
        and result["target_directories"] == 27
        and not any([result["root_test_files"], result["markdown_reports"],
                     missing, extra, result["duplicates"], imports, helpers])
    )
    if args.collection_log:
        log = args.collection_log.read_text()
        nodes = sorted(line for line in log.splitlines() if line.startswith("equitorch/tests/") and "::" in line)
        checksum = hashlib.sha256("\n".join(nodes).encode()).hexdigest()
        result.update(node_ids=len(nodes), unique_node_ids=len(set(nodes)), node_sha256=checksum)
        valid &= len(nodes) == len(set(nodes)) == 13246 and checksum == NODE_SHA256
        valid &= bool(re.search(r"13246 tests collected", log))
    result["passed"] = bool(valid)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
