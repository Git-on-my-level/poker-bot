#!/usr/bin/env python3
"""Config Linter v1.0 — AST-based static analysis for poker bot config/code hygiene.

Checks implemented:
  A1: Dead YAML Keys      — YAML keys never referenced in code
  A2: Orphaned Code Reads  — Code reads config keys that don't exist in YAML
  A3: Value Divergence     — Same key has different values in YAML vs code defaults
  A4: Dead Functions       — Functions with zero external callsites
  A5: Unused Imports       — Imports never referenced in file body
  A6: Unreachable Code     — Lines after return/raise/break/continue
  A7: Silent Except Handlers — except blocks with only pass/empty body
  A8: Commented-out Blocks — 5+ consecutive comment-only lines

Usage:
  python3 tools/config_linter.py                  # warnings-only (exit 0)
  python3 tools/config_linter.py --strict          # any finding → exit 1
  python3 tools/config_linter.py --json            # JSON output
  python3 tools/config_linter.py --check dead-yaml,dead-functions
  python3 tools/config_linter.py --fix             # interactive fix mode
  python3 tools/config_linter.py --gen-config-map  # generate CONFIG_MAP.md

Standalone: uses only ast + yaml + stdlib. No bot imports.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import textwrap
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BOT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = BOT_ROOT / "src"
YAML_FILES: List[Path] = sorted(BOT_ROOT.glob("*.yaml"))
PY_FILES: List[Path] = sorted(SRC_DIR.glob("**/*.py")) if SRC_DIR.exists() else []

# Patterns for detecting config key usage in source code
CONFIG_GET_PATTERNS = [
    r'profile\.get\(\s*["\']({key})["\']',
    r'profile\[["\']({key})["\']',
    r'\.get\(\s*["\']([a-z_]+(?:\.[a-z_]+)*)["\'].*{key}',
    r'["\']({key})["\']',
]

CATEGORY_ALIASES = {
    "dead-yaml": "A1",
    "orphaned-reads": "A2",
    "value-divergence": "A3",
    "dead-functions": "A4",
    "unused-imports": "A5",
    "unreachable-code": "A6",
    "silent-except": "A7",
    "commented-blocks": "A8",
}

ALL_CATEGORIES = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class Finding:
    """One lint finding."""
    def __init__(self, category: str, file: str, line: int,
                 message: str, severity: str = "warning",
                 detail: str = "", yaml_key: str = "",
                 code_value: Any = None, yaml_value: Any = None):
        self.category = category
        self.file = file
        self.line = line
        self.message = message
        self.severity = severity  # "warning" or "error"
        self.detail = detail
        self.yaml_key = yaml_key
        self.code_value = code_value
        self.yaml_value = yaml_value

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "file": self.file,
            "line": self.line,
            "message": self.message,
            "severity": self.severity,
            "detail": self.detail,
            "yaml_key": self.yaml_key,
            "code_value": repr(self.code_value) if self.code_value is not None else None,
            "yaml_value": repr(self.yaml_value) if self.yaml_value is not None else None,
        }


class LintReport:
    """Collection of findings from a linter run."""
    def __init__(self):
        self.findings: List[Finding] = []
        self.start_time = time.time()
        self.yaml_file_count = 0
        self.py_file_count = 0
        self.func_count = 0

    @property
    def duration(self) -> float:
        return time.time() - self.start_time

    def add(self, finding: Finding) -> None:
        self.findings.append(finding)

    def by_category(self, cat: str) -> List[Finding]:
        return [f for f in self.findings if f.category == cat]

    def count(self, cat: Optional[str] = None) -> int:
        if cat:
            return len(self.by_category(cat))
        return len(self.findings)


# ---------------------------------------------------------------------------
# YAML Parsing
# ---------------------------------------------------------------------------

def parse_yaml_files() -> Dict[Path, Any]:
    """Parse all YAML files, returning {path: parsed_dict}."""
    import yaml
    result = {}
    for ypath in YAML_FILES:
        try:
            raw = ypath.read_text(encoding="utf-8")
            data = yaml.safe_load(raw)
            if isinstance(data, dict):
                result[ypath] = data
            else:
                result[ypath] = {}
        except Exception as e:
            print(f"⚠️  Failed to parse {ypath}: {e}", file=sys.stderr)
            result[ypath] = {}
    return result


def flatten_yaml_keys(data: Dict, prefix: str = "", depth: int = 0) -> List[Tuple[str, Any, int]]:
    """Flatten nested YAML dict into (dotted_path, value, depth) tuples.

    Only scalar values are yielded (not dicts or lists).
    """
    MAX_DEPTH = 20
    results = []
    if not isinstance(data, dict) or depth > MAX_DEPTH:
        return results
    for key, val in sorted(data.items()):
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            results.extend(flatten_yaml_keys(val, full_key, depth + 1))
        elif isinstance(val, list):
            # Lists are structural; record the key but don't recurse into items
            results.append((full_key, val, prefix.count(".") + 1))
        else:
            results.append((full_key, val, prefix.count(".") + 1))
    return results


def get_all_yaml_keys(yaml_data: Dict[Path, Any]) -> Dict[str, Tuple[Path, Any]]:
    """Get all scalar YAML keys across all files as {dotted_key: (source_file, value)}.

    Later files override earlier ones for same key.
    """
    all_keys: Dict[str, Tuple[Path, Any]] = {}
    for ypath, data in yaml_data.items():
        for key_path, value, _depth in flatten_yaml_keys(data):
            all_keys[key_path] = (ypath, value)
    return all_keys


# ---------------------------------------------------------------------------
# Source code scanning (text-based for key references)
# ---------------------------------------------------------------------------

def load_py_sources() -> Dict[Path, str]:
    """Load all Python source files as {path: source_text}."""
    sources = {}
    for pypath in PY_FILES:
        try:
            sources[pypath] = pypath.read_text(encoding="utf-8")
        except Exception:
            pass
    return sources


def find_key_in_sources(sources: Dict[Path, str], key_name: str) -> List[Tuple[Path, int]]:
    """Search all Python sources for references to a config key name.

    Returns list of (file, line_number) where found.
    Uses multiple patterns to catch different access styles.
    """
    matches = []
    # The leaf name is most important for matching
    leaf = key_name.split(".")[-1]
    # Also check full dotted path
    dotted = key_name.replace(".", r"\.")

    patterns_to_try = [
        # profile.get("leaf_key") or profile.get('leaf_key')
        rf'\.get\(\s*["\']({re.escape(leaf)})["\']',
        # profile.get("section.sub.key") or full path
        rf'\.get\(\s*["\']({re.escape(key_name)})["\']',
        # profile["key"] or profile['key']
        rf'[\'"\[]\s*({re.escape(leaf)})\s*[\'"\]]',
        # Attribute-style: config.leaf_key or profile.leaf_key
        rf'(?:profile|config)\.{re.escape(leaf)}\b',
        # String literal containing the key name in any context
        rf'["\']({re.escape(key_name)})["\']',
        # In from_profile / constructor calls as keyword arg
        rf'{re.escape(leaf)}\s*=',
    ]

    for pypath, src in sources.items():
        lines = src.split("\n")
        for lineno, line in enumerate(lines, 1):
            # Skip comment lines
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pat in patterns_to_try:
                if re.search(pat, line):
                    matches.append((pypath, lineno))
                    break  # count each line once per key

    return matches


def find_config_reads_ast(sources: Dict[Path, str]) -> List[Tuple[Path, int, str]]:
    """Find all config.get("key") / profile["key"] style reads via AST.

    Returns list of (file, line, key_string).
    Only catches patterns that look like actual config/profile access,
    not generic dict access or JSON field extraction.
    """
    reads = []
    # Config-like object names that indicate strategy config access
    CONFIG_OBJECT_NAMES = {"profile", "config", "strategy", "settings",
                           "section", "cfg", "params", "options"}
    # Keys that look like config parameters (lowercase_with_underscores or dotted)
    def looks_like_config_key(key: str) -> bool:
        if len(key) < 3:
            return False
        # Must be lowercase alphanumeric with underscores or dots
        if not re.match(r'^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$', key):
            return False
        # Exclude common non-config keys
        exclude = {
            # Common non-config attribute names that look like config keys
            "error", "data", "type", "amount", "none", "hand", "score",
            "status", "name", "value", "result", "message", "response",
            "content", "text", "path", "file", "line", "code", "count",
            "total", "index", "key", "item", "field", "table_id", "hand_id",
            "chips_won", "outcome", "reasoning", "store_true",
            "folding_winners", "calling_losers", "missing_value",
            "bad_bluff_spots", "sizing_wrong",
            "ready", "playing", "completed", "busted",
            # Data structure methods/attributes on config-like objects
            "items", "keys", "values", "update", "setdefault",
            "to_dict", "from_dict", "as_dict",
            "stats", "summary", "info", "meta", "extra", "raw",
            "bot_type", "player_type", "opponent_type", "hand_type",
            "version", "id", "timestamp", "created", "updated",
            # Common method names misidentified as config keys
            "copy", "pop", "clear", "encode", "decode",
            "validate", "check", "test", "build", "parse", "format",
            "apply", "process", "handle", "execute", "run", "init",
            "debug", "verbose", "log_level",
        }
        leaf = key.split(".")[-1]
        if leaf in exclude:
            return False
        return True

    for pypath, src in sources.items():
        try:
            tree = ast.parse(src, filename=str(pypath))
        except SyntaxError:
            continue

        class ConfigReadVisitor(ast.NodeVisitor):
            def __init__(self):
                self.reads = []

            def visit_Call(self, node):
                # Look for .get("key") calls on config-like objects
                if isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                    obj_name = None
                    if isinstance(node.func.value, ast.Name):
                        obj_name = node.func.value.id
                    elif isinstance(node.func.value, ast.Attribute):
                        obj_name = node.func.value.attr
                    # Only treat as config read if on a config-like object
                    if obj_name and obj_name in CONFIG_OBJECT_NAMES:
                        if node.args and isinstance(node.args[0], ast.Constant):
                            key = node.args[0].value
                            if isinstance(key, str) and looks_like_config_key(key):
                                self.reads.append((pypath, node.lineno, key))
                    # Also check keyword args for any .get() call
                    for kw in node.keywords:
                        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            key = kw.value.value
                            if looks_like_config_key(key):
                                self.reads.append((pypath, kw.value.lineno, key))
                self.generic_visit(node)

            def visit_Subscript(self, node):
                # profile["key"] or profile['key'] — only for config objects
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    key = node.slice.value
                    obj_name = None
                    if isinstance(node.value, ast.Name):
                        obj_name = node.value.id
                    elif isinstance(node.value, ast.Attribute):
                        obj_name = node.value.attr
                    if obj_name and obj_name in CONFIG_OBJECT_NAMES:
                        if looks_like_config_key(key):
                            self.reads.append((pypath, node.lineno, key))
                self.generic_visit(node)

            def visit_Attribute(self, node):
                # profile.key_name attribute-style access
                if isinstance(node.value, ast.Name) and node.value.id in CONFIG_OBJECT_NAMES:
                    key = node.attr
                    if looks_like_config_key(key):
                        self.reads.append((pypath, node.lineno, key))
                self.generic_visit(node)

        visitor = ConfigReadVisitor()
        visitor.visit(tree)
        reads.extend(visitor.reads)

    return reads


# ---------------------------------------------------------------------------
# Check A1: Dead YAML Keys
# ---------------------------------------------------------------------------

def check_dead_yaml_keys(yaml_data: Dict[Path, Any],
                         sources: Dict[Path, str],
                         report: LintReport) -> None:
    """Find YAML keys that no code references."""
    all_keys = get_all_yaml_keys(yaml_data)
    for key_path, (ypath, value) in sorted(all_keys.items()):
        leaf = key_path.split(".")[-1]
        # Skip metadata keys that aren't really config params
        if key_path in ("description", "version"):
            continue
        # Skip boolean flags and description fields
        if leaf == "description":
            continue

        matches = find_key_in_sources(sources, key_path)
        if not matches:
            # Also try broader search with just the leaf name
            broad_matches = find_key_in_sources(sources, leaf)
            if not broad_matches:
                report.add(Finding(
                    category="A1",
                    file=str(ypath.relative_to(BOT_ROOT)),
                    line=0,
                    message=f"Dead YAML key: `{key_path}` = {repr(value)}",
                    detail=f"No code references '{key_path}' or '{leaf}' in any .py file under src/",
                    yaml_key=key_path,
                    yaml_value=value,
                ))


# ---------------------------------------------------------------------------
# Check A2: Orphaned Code Reads
# ---------------------------------------------------------------------------

def check_orphaned_reads(yaml_data: Dict[Path, Any],
                          sources: Dict[Path, str],
                          report: LintReport) -> None:
    """Find code reads for keys that don't exist in any YAML file."""
    all_keys = get_all_yaml_keys(yaml_data)
    all_key_names = set(all_keys.keys())

    # Also collect all possible partial paths (for nested key checking)
    all_key_leaves = {k.split(".")[-1]: k for k in all_key_names}

    reads = find_config_reads_ast(sources)
    for pypath, lineno, key_str in reads:
        # Skip built-in/non-config strings
        if key_str in ("__class__", "__doc__", "__name__", "__file__", "utf-8"):
            continue
        if len(key_str) < 3:
            continue
        # Skip obvious non-config keys (file paths, URLs, etc.)
        if "/" in key_str or ":" in key_str or key_str.startswith(("http", ".")):
            continue

        # Check if this exact key exists in YAML
        if key_str not in all_key_names:
            # Check if leaf exists under any section
            leaf = key_str.split(".")[-1]
            leaf_match = all_key_leaves.get(leaf)

            # If it's a simple key that doesn't match anything at all
            if not leaf_match and not any(key_str in k for k in all_key_names):
                # Only flag if it looks like a config key (contains underscore, lowercase)
                if re.match(r'^[a-z][a-z0-9_]*$', key_str) or (
                    "." in key_str and re.match(r'^[a-z]', key_str)):
                    rel_path = str(pypath.relative_to(BOT_ROOT))
                    report.add(Finding(
                        category="A2",
                        file=rel_path,
                        line=lineno,
                        message=f"Orphaned config read: `{key_str}`",
                        detail=f"Code reads '{key_str}' but no YAML key matches",
                        yaml_key=key_str,
                    ))


# ---------------------------------------------------------------------------
# Check A3: Value Divergence
# ---------------------------------------------------------------------------

def check_value_divergence(yaml_data: Dict[Path, Any],
                            sources: Dict[Path, str],
                            report: LintReport) -> None:
    """Find where YAML value differs from code default for the same key."""
    all_keys = get_all_yaml_keys(yaml_data)

    # Extract default values from strategy_profile.py DEFAULTS dict
    for key_path, (ypath, yaml_val) in sorted(all_keys.items()):
        if key_path in ("description", "version"):
            continue
        leaf = key_path.split(".")[-1]
        if leaf == "description":
            continue

        # Search for this exact dotted key in the DEFAULTS dict of strategy_profile.py
        sp_path = BOT_ROOT / "src" / "strategy_profile.py"
        if sp_path.exists():
            sp_src = sp_path.read_text(encoding="utf-8")
            # Look for the key in a DEFAULTS dict literal: "key": value
            # Match the specific nested path
            escaped_leaf = re.escape(leaf)
            pattern = rf'"{escaped_leaf}"\s*:\s*(.+?)(?:\s*,\s*(?:$|#))'
            for lineno, line in enumerate(sp_src.split("\n"), 1):
                m = re.search(pattern, line)
                if m:
                    val_str = m.group(1).strip()
                    code_val = _parse_value(val_str)
                    if code_val is not None and _values_differ(code_val, yaml_val):
                        rel_path = str(sp_path.relative_to(BOT_ROOT))
                        report.add(Finding(
                            category="A3",
                            file=rel_path,
                            line=lineno,
                            message=f"Value divergence for `{key_path}`: "
                                    f"YAML={repr(yaml_val)}, code default={repr(code_val)}",
                            detail=f"YAML value in {ypath.name} differs from code default in {rel_path}:{lineno}",
                            yaml_key=key_path,
                            yaml_value=yaml_val,
                            code_value=code_val,
                        ))
                    break  # one match per key is enough


def _parse_value(val_str: str) -> Any:
    """Parse a string value to Python object."""
    val_str = val_str.strip()
    if not val_str:
        return None
    # Handle quoted strings
    if (val_str.startswith('"') and val_str.endswith('"')) or \
       (val_str.startswith("'") and val_str.endswith("'")):
        return val_str[1:-1]
    # Handle bool
    if val_str in ("True", "False"):
        return val_str == "True"
    if val_str in ("None", "none", "null"):
        return None
    # Handle numbers
    try:
        if "." in val_str:
            return float(val_str)
        return int(val_str)
    except ValueError:
        return None


def _values_differ(a: Any, b: Any) -> bool:
    """Compare two values with type-aware comparison."""
    if type(a) != type(b):
        # Allow int/float comparison
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(float(a) - float(b)) > 0.001
        return True
    if isinstance(a, float):
        return abs(a - b) > 0.001
    return a != b


# ---------------------------------------------------------------------------
# Check A4: Dead Functions
# ---------------------------------------------------------------------------

def check_dead_functions(sources: Dict[Path, str],
                          report: LintReport) -> None:
    """Find functions with zero external callsites.

    Skips:
    - Dunder methods (called via dispatch)
    - Methods inside classes (likely part of public API)
    - Entry points: main, run, decide, handle*
    - Accessor methods (get_*, set_*, is_*, has_* patterns)
    """
    # Collect all function definitions with their locations
    func_defs: Dict[str, List[Tuple[Path, int, bool]]] = {}  # name -> [(path, line, is_method)]
    all_source_text = "\n".join(sources.values())

    for pypath, src in sources.items():
        rel = str(pypath.relative_to(BOT_ROOT))
        # Skip test files
        if "test" in rel.lower():
            continue
        try:
            tree = ast.parse(src, filename=str(pypath))
        except SyntaxError:
            continue

        class FuncDefCollector(ast.NodeVisitor):
            def __init__(self):
                self.funcs = []

            def visit_FunctionDef(self, node):
                name = node.name
                # Skip dunder methods (called via dispatch)
                if name.startswith("__") and name.endswith("__"):
                    self.generic_visit(node)
                    return
                # Check if it's inside a class
                is_method = False
                for parent in ast.walk(tree):
                    if isinstance(parent, ast.ClassDef):
                        for item in parent.body:
                            if item is node:
                                is_method = True
                                break
                # Skip methods entirely (conservative — public API)
                if is_method:
                    self.generic_visit(node)
                    return
                self.funcs.append((name, node.lineno, is_method))
                self.generic_visit(node)

        collector = FuncDefCollector()
        collector.visit(tree)
        for name, lineno, is_method in collector.funcs:
            func_defs.setdefault(name, []).append((pypath, lineno, is_method))

    # Now check callsites for each function
    entry_points = {"main", "run", "decide", "handle_signal", "analyze_log",
                     "handle", "__init__"}
    api_patterns = ("get_", "set_", "is_", "has_", "to_", "de_", "make_",
                   "create_", "build_", "format_", "display_",
                   "_adjust", "_heuristic", "_latest", "_normalize")

    for func_name, defs in sorted(func_defs.items()):
        # Skip entry points and API-style functions
        if func_name in entry_points:
            continue
        if func_name.startswith(api_patterns):
            continue

        total_callsites = 0

        for pypath, src in sources.items():
            lines = src.split("\n")
            defs_in_this_file = [d for d in defs if d[0] == pypath]

            for lineno, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if re.search(rf'\b{re.escape(func_name)}\s*\(', line):
                    is_def_line = any(d[1] == lineno for d in defs_in_this_file)
                    if not is_def_line:
                        total_callsites += 1

        broad_count = len(re.findall(rf'\b{re.escape(func_name)}\s*\(', all_source_text))
        def_count = len(defs)

        if total_callsites == 0 and broad_count <= def_count + 1:
            for def_pypath, def_lineno, is_method in defs:
                rel_path = str(def_pypath.relative_to(BOT_ROOT))
                report.func_count += 1
                report.add(Finding(
                    category="A4",
                    file=rel_path,
                    line=def_lineno,
                    message=f"Dead function: `{func_name}()`",
                    detail=f"Zero external callsites found across all {len(sources)} source files",
                ))


# ---------------------------------------------------------------------------
# Check A5: Unused Imports
# ---------------------------------------------------------------------------

def check_unused_imports(sources: Dict[Path, str],
                           report: LintReport) -> None:
    """Find imports that are never referenced in the file body."""
    for pypath, src in sources.items():
        rel = str(pypath.relative_to(BOT_ROOT))
        try:
            tree = ast.parse(src, filename=str(pypath))
        except SyntaxError:
            continue

        imports: List[Tuple[int, str, str, bool]] = []  # (line, module, name, is_from_import)
        names_used: Set[str] = set()

        # Collect imports
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_name = alias.asname or alias.name
                    imports.append((node.lineno, alias.name, imported_name, False))
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    if alias.name == "*":
                        imports.append((node.lineno, module, "*", True))
                        continue
                    imported_name = alias.asname or alias.name
                    imports.append((node.lineno, module, imported_name, True))

        # Collect all names used in the file after their import
        lines = src.split("\n")

        # Walk AST to find all Name usages
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names_used.add(node.id)
            elif isinstance(node, ast.Attribute):
                names_used.add(node.attr)

        # Check each import
        for imp_line, module, imported_name, is_from in imports:
            if imported_name == "*":
                continue  # can't detect unused star imports easily
            # Special cases that are always used indirectly
            if imported_name in ("annotations", "TYPE_CHECKING"):
                continue
            if imported_name not in names_used:
                kind = f"from {module} import" if is_from else f"import"
                report.add(Finding(
                    category="A5",
                    file=rel,
                    line=imp_line,
                    message=f"Unused import: `{kind} {imported_name}`",
                    detail=f"'{imported_name}' is never referenced in {rel}",
                ))


# ---------------------------------------------------------------------------
# Check A6: Unreachable Code
# ---------------------------------------------------------------------------

def check_unreachable_code(sources: Dict[Path, str],
                             report: LintReport) -> None:
    """Find unreachable code after return/raise/break/continue."""
    for pypath, src in sources.items():
        rel = str(pypath.relative_to(BOT_ROOT))
        try:
            tree = ast.parse(src, filename=str(pypath))
        except SyntaxError:
            continue

        lines = src.split("\n")

        class UnreachableVisitor(ast.NodeVisitor):
            def __init__(self):
                self.findings = []

            def _check_unreachable_after(self, node, end_lineno: int):
                """Check for non-comment, non-blank lines after a terminal statement."""
                if end_lineno >= len(lines):
                    return
                unreachable_lines = []
                base_indent = len(lines[end_lineno - 1]) - len(lines[end_lineno - 1].lstrip())
                for i in range(end_lineno, min(end_lineno + 20, len(lines))):
                    line = lines[i]
                    # Blank line is OK
                    if not line.strip():
                        continue
                    # Comment is OK
                    if line.lstrip().startswith("#"):
                        continue
                    # Different or lower indent means we've exited the block
                    indent = len(line) - len(line.lstrip())
                    if indent <= base_indent:
                        break
                    unreachable_lines.append(i + 1)  # 1-indexed

                if len(unreachable_lines) >= 3:
                    self.findings.append((
                        node.lineno,
                        unreachable_lines[0],
                        unreachable_lines[-1],
                        len(unreachable_lines),
                    ))

            def visit_Return(self, node):
                self._check_unreachable_after(node, node.end_lineno or node.lineno)
                self.generic_visit(node)

            def visit_Raise(self, node):
                self._check_unreachable_after(node, node.end_lineno or node.lineno)
                self.generic_visit(node)

            def visit_Break(self, node):
                self._check_unreachable_after(node, node.end_lineno or node.lineno)
                self.generic_visit(node)

            def visit_Continue(self, node):
                self._check_unreachable_after(node, node.end_lineno or node.lineno)
                self.generic_visit(node)

        visitor = UnreachableVisitor()
        visitor.visit(tree)

        for start_line, first_unreach, last_unreach, count in visitor.findings:
            report.add(Finding(
                category="A6",
                file=rel,
                line=start_line,
                message=f"Unreachable code ({count} lines after terminal statement)",
                detail=f"Lines {first_unreach}-{last_unreach} are unreachable",
            ))


# ---------------------------------------------------------------------------
# Check A7: Silent Exception Handlers
# ---------------------------------------------------------------------------

def check_silent_except(sources: Dict[Path, str],
                          report: LintReport) -> None:
    """Find except blocks with only 'pass' or empty body."""
    for pypath, src in sources.items():
        rel = str(pypath.relative_to(BOT_ROOT))
        try:
            tree = ast.parse(src, filename=str(pypath))
        except SyntaxError:
            continue

        class ExceptVisitor(ast.NodeVisitor):
            def __init__(self):
                self.findings = []

            def visit_Try(self, node):
                for handler in node.handlers:
                    # Check if body is empty or only has 'pass'
                    body_nontrivial = sum(
                        1 for stmt in handler.body
                        if not (isinstance(stmt, ast.Pass) or
                                (isinstance(stmt, ast.Expr) and
                                 isinstance(stmt.value, ast.Constant) and
                                 stmt.value.value is None))
                    )
                    if body_nontrivial == 0 and len(handler.body) > 0:
                        # Has body but it's all pass/None
                        exc_type = ""
                        if handler.type:
                            if isinstance(handler.type, ast.Name):
                                exc_type = handler.type.id
                            elif isinstance(handler.type, ast.Tuple):
                                exc_type = ", ".join(
                                    n.id for n in handler.type.elts
                                    if isinstance(n, ast.Name)
                                )
                        self.findings.append((handler.lineno, exc_type or "bare except"))
                self.generic_visit(node)

        visitor = ExceptVisitor()
        visitor.visit(tree)

        for lineno, exc_type in visitor.findings:
            report.add(Finding(
                category="A7",
                file=rel,
                line=lineno,
                message=f"Silent exception handler: `except {exc_type}: pass`",
                detail="Exception swallowed silently — add logging or re-raise",
            ))


# ---------------------------------------------------------------------------
# Check A8: Commented-out Code Blocks
# ---------------------------------------------------------------------------

def check_commented_blocks(sources: Dict[Path, str],
                             report: LintReport) -> None:
    """Find 5+ consecutive comment-only lines."""
    for pypath, src in sources.items():
        rel = str(pypath.relative_to(BOT_ROOT))
        lines = src.split("\n")

        consec_count = 0
        start_line = 0

        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("#") and stripped != "#":
                if consec_count == 0:
                    start_line = i
                consec_count += 1
            else:
                if consec_count >= 5:
                    report.add(Finding(
                        category="A8",
                        file=rel,
                        line=start_line,
                        message=f"Commented-out code block ({consec_count} lines)",
                        detail=f"Lines {start_line}-{i - 1} are commented out — consider cleanup",
                    ))
                consec_count = 0

        # Catch block at end of file
        if consec_count >= 5:
            report.add(Finding(
                category="A8",
                file=rel,
                line=start_line,
                message=f"Commented-out code block ({consec_count} lines)",
                detail=f"Lines {start_line}-{len(lines)} are commented out — consider cleanup",
            ))


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

CATEGORY_INFO = {
    "A1": {"emoji": "🗑️", "label": "DEAD YAML KEYS"},
    "A2": {"emoji": "🔌", "label": "ORPHANED CODE READS"},
    "A3": {"emoji": "⚠️", "label": "VALUE DIVERGENCES"},
    "A4": {"emoji": "💀", "label": "DEAD FUNCTIONS"},
    "A5": {"emoji": "📦", "label": "UNUSED IMPORTS"},
    "A6": {"emoji": "🚫", "label": "UNREACHABLE CODE"},
    "A7": {"emoji": "🤫", "label": "SILENT EXCEPTION HANDLERS"},
    "A8": {"emoji": "📝", "label": "COMMENTED-OUT CODE"},
}


def print_report(report: LintReport, categories: Optional[List[str]] = None) -> None:
    """Print a beautiful terminal report."""
    cats = categories or ALL_CATEGORIES
    active_cats = [c for c in cats if report.count(c) > 0]
    total_findings = sum(report.count(c) for c in cats)

    print()
    print("═" * 60)
    print(f"  CONFIG LINTER v1.0")
    print("═" * 60)
    print(f"  Scanned: {report.yaml_file_count} YAML files, "
          f"{report.py_file_count} Python files, "
          f"{report.func_count} functions checked")
    print(f"  Time: {report.duration:.2f}s")
    print()

    if total_findings == 0:
        print("  ✅ PASSED: No findings — codebase is clean!")
        print()
        return

    print(f"  ⚠️  Found {total_findings} finding(s) across {len(active_cats)} category(ies)")
    print()

    for cat in cats:
        findings = report.by_category(cat)
        if not findings:
            continue
        info = CATEGORY_INFO[cat]
        print(f"  {info['emoji']}  {info['label']} ({len(findings)}):")
        print(f"  {'─' * 55}")
        for f in findings:
            print(f"    {f.file}:{f.line}  {f.message}")
            if f.detail:
                for dline in textwrap.wrap(f.detail, width=50,
                                            initial_indent="      ",
                                            subsequent_indent="      "):
                    print(dline)
        print()


def print_json_report(report: LintReport) -> None:
    """Print JSON-formatted report."""
    output = {
        "summary": {
            "total_findings": len(report.findings),
            "by_category": {c: report.count(c) for c in ALL_CATEGORIES},
            "duration_sec": round(report.duration, 2),
            "yaml_files_scanned": report.yaml_file_count,
            "py_files_scanned": report.py_file_count,
        },
        "findings": [f.to_dict() for f in report.findings],
    }
    print(json.dumps(output, indent=2))


# ---------------------------------------------------------------------------
# CONFIG_MAP.md generator
# ---------------------------------------------------------------------------

def generate_config_map(yaml_data: Dict[Path, Any],
                        sources: Dict[Path, str],
                        output_path: Path) -> None:
    """Generate CONFIG_MAP.md listing all live configurable parameters."""
    all_keys = get_all_yaml_keys(yaml_data)
    lines = [
        "# Poker Bot Configuration Map",
        "",
        "> Auto-generated by `tools/config_linter.py --gen-config-map`. Do not edit manually.",
        "> Regenerate by running: `python3 tools/config_linter.py --gen-config-map`",
        "",
        f"> Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        "",
        "| Parameter | Type | YAML Key Path | Default Value | Notes |",
        "|-----------|------|-------------|-------------|-------|",
    ]

    # Group by top-level section
    sections: Dict[str, List[Tuple[str, Any]]] = defaultdict(list)
    for key_path, (_, value) in sorted(all_keys.items()):
        section = key_path.split(".")[0]
        sections[section].append((key_path, value))

    for section in sorted(sections.keys()):
        lines.append(f"")
        lines.append(f"### `{section}` Section")
        lines.append("")
        for key_path, value in sorted(sections[section]):
            val_type = type(value).__name__
            val_repr = repr(value)
            # Find which code uses this key
            code_locs = find_key_in_sources(sources, key_path)
            used_by = ", ".join(
                f"{str(p.relative_to(BOT_ROOT))}:{L}" for p, L in code_locs[:3]
            ) if code_locs else "unknown"
            if len(code_locs) > 3:
                used_by += f" (+{len(code_locs) - 3} more)"

            lines.append(
                f"| `{key_path.split('.')[-1]}` | {val_type} | `{key_path}` | {val_repr} | {used_by} |"
            )

    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  ✅ CONFIG_MAP.md generated at {output_path}")
    print(f"  ({len(all_keys)} parameters documented)")


# ---------------------------------------------------------------------------
# Fix mode (interactive)
# ---------------------------------------------------------------------------

def apply_fixes(report: LintReport, sources: Dict[Path, str],
                yaml_data: Dict[Path, Any]) -> int:
    """Apply safe fixes interactively. Returns number of fixes applied."""
    fixes_applied = 0

    for finding in report.findings:
        if finding.category == "A5":
            # ⚠️ UNUSED IMPORTS — REPORT ONLY, NEVER AUTO-FIX
            # The AST-based detection has false positives (decorators, indirect usage,
            # runtime imports, __all__ exports). Removing imports caused 4 critical
            # crashes in T0 review (hand_eval, jam_fold, opponent_tracker, decision_engine).
            print(f"  ⚠️  Unused import (report only): {finding.file}:{finding.line} — {finding.message}")
            continue

        elif finding.category == "A8":
            # Commented-out blocks — remove them
            fpath = BOT_ROOT / finding.file
            if fpath.exists():
                src = fpath.read_text(encoding="utf-8")
                lines = src.split("\n")
                # Find the block starting at finding.line
                new_lines = []
                in_block = False
                removed = 0
                for i, line in enumerate(lines, 1):
                    if i == finding.line:
                        in_block = True
                    if in_block:
                        if line.strip().startswith("#") and line.strip() != "#":
                            removed += 1
                            continue
                        else:
                            in_block = False
                            new_lines.append(line)
                    else:
                        new_lines.append(line)
                if removed > 0:
                    fpath.write_text("\n".join(new_lines), encoding="utf-8")
                    print(f"  ✅ Removed commented block: {finding.file}:{finding.line} ({removed} lines)")
                    fixes_applied += 1

    return fixes_applied


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Config Linter — static analysis for poker bot config/code hygiene",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python3 tools/config_linter.py                     # Basic scan (warnings only)
              python3 tools/config_linter.py --strict           # Exit 1 on any finding
              python3 tools/config_linter.py --json             # JSON output
              python3 tools/config_linter.py --check A1,A4      # Specific checks
              python3 tools/config_linter.py --fix              # Interactive fix mode
              python3 tools/config_linter.py --gen-config-map   # Generate CONFIG_MAP.md
        """),
    )
    parser.add_argument("--strict", action="store_true",
                        help="Exit 1 on any finding (CI mode)")
    parser.add_argument("--json", action="store_true", dest="json_output",
                        help="Output as JSON")
    parser.add_argument("--check", type=str, default="",
                        help="Comma-separated categories to run (e.g., A1,A4,A5)")
    parser.add_argument("--fix", action="store_true",
                        help="Interactive fix mode (removes unused imports, commented blocks)")
    parser.add_argument("--gen-config-map", action="store_true",
                        help="Generate CONFIG_MAP.md and exit")
    args = parser.parse_args()

    # Resolve categories
    if args.check:
        cats = []
        for c in args.check.split(","):
            c = c.strip()
            cats.append(CATEGORY_ALIASES.get(c, c))
    else:
        cats = list(ALL_CATEGORIES)

    # Load data
    yaml_data = parse_yaml_files()
    sources = load_py_sources()

    report = LintReport()
    report.yaml_file_count = len(yaml_data)
    report.py_file_count = len(sources)

    # Run selected checks
    if "A1" in cats:
        check_dead_yaml_keys(yaml_data, sources, report)
    if "A2" in cats:
        check_orphaned_reads(yaml_data, sources, report)
    if "A3" in cats:
        check_value_divergence(yaml_data, sources, report)
    if "A4" in cats:
        check_dead_functions(sources, report)
    if "A5" in cats:
        check_unused_imports(sources, report)
    if "A6" in cats:
        check_unreachable_code(sources, report)
    if "A7" in cats:
        check_silent_except(sources, report)
    if "A8" in cats:
        check_commented_blocks(sources, report)

    # Output
    if args.gen_config_map:
        map_path = BOT_ROOT / "CONFIG_MAP.md"
        generate_config_map(yaml_data, sources, map_path)
        return 0

    if args.json_output:
        print_json_report(report)
    else:
        print_report(report, cats)

    # Fix mode
    if args.fix:
        n = apply_fixes(report, sources, yaml_data)
        if n > 0:
            print(f"\n  🔧 Applied {n} fix(es). Re-run linter to verify.")
            return 0

    # Exit code
    total = sum(report.count(c) for c in cats)
    if total == 0:
        return 0
    elif args.strict:
        return 1
    else:
        print(f"  Exit code: 0 (warnings found. Use --strict for errors.)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
