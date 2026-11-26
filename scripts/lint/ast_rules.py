from __future__ import annotations

import argparse
import ast
import io
import sys
import tokenize
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

FIRST_PARTY = {'datasets', 'engine', 'handlers', 'models', 'scripts'}
EXCLUDED_DIRS = {
    '.git',
    '.mypy_cache',
    '.pytest_cache',
    '.ruff_cache',
    '__pycache__',
    'checkpoints',
    'data',
    'logs',
}


def _iter_files(
    paths: list[Path],
) -> list[Path]:
    files: list[Path] = []

    for path in paths:
        resolved = path.resolve()

        if resolved.is_file() and resolved.suffix == '.py':
            files.append(resolved)
        elif resolved.is_dir():
            files.extend(
                candidate.resolve()
                for candidate in resolved.rglob('*.py')
                if not any(part in EXCLUDED_DIRS for part in candidate.parts)
            )

    return sorted(set(files))


def _violation(
    rule: str,
    path: Path,
    line: int,
    segment: str,
) -> dict[str, Any]:
    return {
        'rule': rule,
        'path': str(path.relative_to(ROOT)),
        'line': line,
        'segment': segment,
    }


def _check_comments(
    path: Path,
    source: str,
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []

    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)

        for token in tokens:
            if token.type == tokenize.COMMENT:
                violations.append(
                    _violation(
                        'comment',
                        path,
                        token.start[0],
                        token.string,
                    )
                )
    except (IndentationError, tokenize.TokenError):
        pass

    return violations


def _check_docstrings(
    tree: ast.AST,
    path: Path,
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    nodes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)

    for node in ast.walk(tree):
        if (
            not isinstance(
                node,
                nodes,
            )
            or not node.body
        ):
            continue

        first = node.body[0]

        if (
            isinstance(
                first,
                ast.Expr,
            )
            and isinstance(
                first.value,
                ast.Constant,
            )
            and isinstance(
                first.value.value,
                str,
            )
        ):
            violations.append(
                _violation(
                    'docstring',
                    path,
                    first.lineno,
                    first.value.value,
                )
            )

    return violations


def _check_empty_init(
    path: Path,
    source: str,
) -> list[dict[str, Any]]:
    if path.name != '__init__.py' or source.strip():
        return []

    return [
        _violation(
            'empty_init',
            path,
            1,
            '',
        )
    ]


def _check_script_sys_path(
    path: Path,
    tree: ast.AST,
    source: str,
) -> list[dict[str, Any]]:
    relative = path.relative_to(ROOT)

    if not relative.parts or relative.parts[0] != 'scripts' or 'sys.path.insert' in source:
        return []

    roots: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(
            node,
            ast.Import,
        ):
            roots.update(alias.name.split('.')[0] for alias in node.names)
        elif (
            isinstance(
                node,
                ast.ImportFrom,
            )
            and node.module
        ):
            roots.add(node.module.split('.')[0])

    if not roots & FIRST_PARTY:
        return []

    return [
        _violation(
            'script_sys_path',
            path,
            1,
            'sys.path',
        )
    ]


def _is_literal(
    node: ast.AST,
) -> bool:
    return isinstance(node, ast.Constant) or (
        isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant)
    )


def _check_one_arg_per_line(
    tree: ast.AST,
    source: str,
    path: Path,
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs

            if len(args) > 1 and args[0].lineno == node.lineno and args[-1].end_lineno == node.lineno:
                violations.append(
                    _violation(
                        'one_arg_per_line',
                        path,
                        node.lineno,
                        ast.get_source_segment(
                            source,
                            node,
                        )
                        or node.name,
                    )
                )
        elif isinstance(
            node,
            ast.Call,
        ):
            call_args = list(node.args) + list(node.keywords)
            segment = ast.get_source_segment(
                source,
                node,
            )
            is_literal_call = not node.keywords and all(
                _is_literal(
                    arg,
                )
                for arg in node.args
            )

            if (
                len(call_args) > 2
                and node.lineno == node.end_lineno
                and not (is_literal_call and segment is not None and len(segment) <= 120)
            ):
                violations.append(
                    _violation(
                        'one_arg_per_line',
                        path,
                        node.lineno,
                        segment or type(node).__name__,
                    )
                )

    return violations


def _check_file(
    path: Path,
) -> list[dict[str, Any]]:
    source = path.read_text()
    tree = ast.parse(source)
    violations: list[dict[str, Any]] = []
    violations.extend(
        _check_comments(
            path,
            source,
        )
    )
    violations.extend(
        _check_docstrings(
            tree,
            path,
        )
    )
    violations.extend(
        _check_empty_init(
            path,
            source,
        )
    )
    violations.extend(
        _check_script_sys_path(
            path,
            tree,
            source,
        )
    )
    violations.extend(
        _check_one_arg_per_line(
            tree,
            source,
            path,
        )
    )

    return violations


def _collect_violations(
    files: list[Path],
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []

    for path in files:
        violations.extend(
            _check_file(path),
        )

    return violations


def _print_violations(
    violations: list[dict[str, Any]],
) -> None:
    for violation in sorted(
        violations,
        key=lambda item: (
            item['path'],
            item['line'],
            item['rule'],
        ),
    ):
        print(f'{violation["path"]}:{violation["line"]}: {violation["rule"]}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Check AST coding conventions.')
    parser.add_argument(
        'paths',
        nargs='+',
        type=Path,
    )
    args = parser.parse_args()

    files = _iter_files(args.paths)
    violations = _collect_violations(files)

    if violations:
        _print_violations(violations)
        raise SystemExit(f'AST rules: {len(violations)} violations')

    print('AST rules: ok')


if __name__ == '__main__':
    main()
