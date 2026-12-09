# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

PLATFORMS = {"h100", "ascend-a2", "ascend-a5"}

# Ascend 950 runners are the A5 agent pool. Ignore the agent-selected suite and
# always run the non-CP pytest scope from .github/workflows/ascend-a5-ci.yml.
ASCEND_A5_CI_SUITE = "ascend-a5-ci"
ASCEND_A5_CI_DISPATCH = "on"
ASCEND_A5_CI_WORKFLOW = Path(".github/workflows/ascend-a5-ci.yml")
_PYTEST_OPTIONS_WITH_VALUE = {"-n", "--dist", "-k", "-m", "--tb", "-p", "--maxfail"}


class AgentCIError(ValueError):
    pass


def load_catalog(path: Path) -> dict:
    catalog = json.loads(path.read_text())
    if catalog.get("schema_version") != 1 or not isinstance(catalog.get("suites"), dict):
        raise AgentCIError("Invalid agent test catalog")
    for name, suite in catalog["suites"].items():
        root = PurePosixPath(suite["root"])
        if root.is_absolute() or ".." in root.parts or not (suite["root"].startswith("tests/") or suite["root"] in {"tests", "scripts/tests"}):
            raise AgentCIError(f"Invalid root for suite {name}")
        if not suite.get("dispatch"):
            raise AgentCIError(f"Missing dispatch modes for suite {name}")
        platforms = suite.get("platforms", [])
        if not platforms or any(platform not in PLATFORMS for platform in platforms):
            raise AgentCIError(f"Invalid platforms for suite {name}")
    return catalog


def validate_platform(catalog: dict, suite_name: str, platform: str) -> None:
    if platform not in PLATFORMS:
        raise AgentCIError(f"Unsupported platform: {platform}")
    if platform not in catalog["suites"][suite_name]["platforms"]:
        raise AgentCIError(f"Suite {suite_name} is not supported on {platform}")


def validate_targets(catalog: dict, suite_name: str, raw_targets: str, repo: Path) -> list[str]:
    if suite_name not in catalog["suites"]:
        raise AgentCIError(f"Unknown test suite: {suite_name}")
    suite = catalog["suites"][suite_name]
    root = suite["root"]
    targets = raw_targets.split()
    if not targets:
        raise AgentCIError("At least one test target is required")
    for target in targets:
        file_part = target.split("::", 1)[0]
        path = PurePosixPath(file_part)
        if path.is_absolute() or ".." in path.parts:
            raise AgentCIError(f"Invalid test target: {target}")
        if file_part != root and not file_part.startswith(f"{root}/"):
            raise AgentCIError(f"Test target is outside {root}: {target}")
        if suite.get("top_level_only") and len(path.parts) != 2:
            raise AgentCIError(f"Test target is not a top-level test: {target}")
        repo_path = repo / file_part
        if path.suffix == ".py":
            if not repo_path.is_file():
                raise AgentCIError(f"Test target does not exist: {target}")
        elif not repo_path.is_dir():
            raise AgentCIError(f"Invalid test target: {target}")
        if target.startswith("-"):
            raise AgentCIError(f"Pytest options are not test targets: {target}")
    return targets


def validate_dispatch(catalog: dict, suite_name: str, dispatch: str) -> list[str]:
    allowed = catalog["suites"][suite_name]["dispatch"]
    if dispatch not in allowed:
        raise AgentCIError(f"Dispatch mode {dispatch} is not allowed for {suite_name}")
    if dispatch == "both":
        return ["on", "off"]
    return [dispatch]


def fixed_ascend_a5_ci(platform: str) -> bool:
    return platform == "ascend-a5"


def _workflow_step_script(workflow: Path, step_name: str) -> str:
    if not workflow.is_file():
        raise AgentCIError(f"Missing Ascend A5 CI workflow: {workflow}")
    in_step = False
    run_indent: int | None = None
    run_lines: list[str] = []
    for line in workflow.read_text().splitlines():
        if not in_step:
            if re.match(rf"^\s*- name:\s+{re.escape(step_name)}\s*$", line):
                in_step = True
            continue
        if re.match(r"^\s*- name:\s+", line):
            break
        match = re.match(r"^(\s+)run:\s+\|\s*$", line)
        if match and run_indent is None:
            run_indent = len(match.group(1))
            continue
        if run_indent is None:
            continue
        if line.strip() and len(line) - len(line.lstrip(" ")) <= run_indent:
            break
        run_lines.append(line)
    if not run_lines:
        raise AgentCIError(f"Could not find {step_name!r} in {workflow}")
    return "\n".join(run_lines).replace("\\\n", " ")


def _pytest_positionals(command: str) -> list[str]:
    tokens = shlex.split(command)
    if not tokens or tokens[0] != "pytest":
        return []
    positionals = []
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token in _PYTEST_OPTIONS_WITH_VALUE:
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        positionals.append(token)
        index += 1
    return positionals


def load_ascend_a5_ci_targets(workflow: Path) -> list[str]:
    """Return the test paths from the non-CP pytest step in ascend-a5-ci.yml."""
    script = _workflow_step_script(workflow, "Run non-CP tests")
    targets: list[str] = []
    for line in script.splitlines():
        stripped = line.strip()
        if stripped.startswith("pytest ") or stripped == "pytest":
            targets.extend(_pytest_positionals(stripped))
    if not targets:
        raise AgentCIError(f"No pytest targets found in {workflow}")
    if any(not target.startswith("tests/") for target in targets):
        raise AgentCIError(f"Ascend A5 CI targets must stay under tests/: {targets}")
    return targets


def validate_fixed_targets(targets: tuple[str, ...] | list[str], repo: Path) -> list[str]:
    resolved = []
    for target in targets:
        path = PurePosixPath(target)
        if path.is_absolute() or ".." in path.parts or not target.startswith("tests/"):
            raise AgentCIError(f"Invalid fixed test target: {target}")
        repo_path = repo / target
        if path.suffix == ".py":
            if not repo_path.is_file():
                raise AgentCIError(f"Fixed test target does not exist: {target}")
        elif not repo_path.is_dir():
            raise AgentCIError(f"Invalid fixed test target: {target}")
        resolved.append(target)
    if not resolved:
        raise AgentCIError("Ascend A5 CI workflow has no test targets")
    return resolved


def read_junit(path: Path) -> dict:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    result = {"tests": 0, "skipped": 0, "failures": 0, "errors": 0}
    for key in result:
        result[key] = sum(int(suite.attrib.get(key, "0")) for suite in suites)
    return result


def require_evidence(result: dict) -> None:
    if result["tests"] == 0:
        raise AgentCIError("Pytest collected zero tests; this is not passing evidence")
    if result["skipped"] == result["tests"]:
        raise AgentCIError("All tests were skipped; this is not passing evidence")


def run_targets(
    catalog: dict,
    repo: Path,
    platform: str,
    suite: str,
    targets: list[str],
    dispatch: str,
    results: Path,
    modes: list[str] | None = None,
) -> dict:
    records = []
    failures = []
    pytest_args = []
    if platform in {"ascend-a2", "ascend-a5"} and suite != "cp":
        pytest_args = ["-n", "8", "--dist", "load"]
    if modes is None:
        modes = validate_dispatch(catalog, suite, dispatch)
    for mode in modes:
        for index, target in enumerate(targets):
            junit = results / f"{mode}-{index}.xml"
            env = os.environ.copy()
            if mode == "off":
                env["FLA_DISABLE_BACKEND_DISPATCH"] = "1"
            else:
                env.pop("FLA_DISABLE_BACKEND_DISPATCH", None)
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-s", "-v", "--exitfirst", *pytest_args, f"--junitxml={junit}", target],
                cwd=repo,
                env=env,
                check=False,
            )
            if not junit.is_file():
                failures.append(f"Pytest did not produce JUnit XML for {target} ({mode})")
                continue
            result = read_junit(junit)
            result.update({"target": target, "dispatch": mode, "exit_code": completed.returncode})
            records.append(result)
            try:
                require_evidence(result)
            except AgentCIError as error:
                failures.append(f"{target} ({mode}): {error}")
            if completed.returncode != 0:
                failures.append(f"Pytest failed for {target} ({mode}); see JUnit XML")
    return {"test_count": len(records), "results": records, "failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--platform", choices=sorted(PLATFORMS), required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--dispatch", choices=["off", "on", "both"], required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    catalog_path = args.catalog or repo / ".github/agent-tests/catalog.json"
    catalog = load_catalog(catalog_path)
    if fixed_ascend_a5_ci(args.platform):
        # 950 / A5 agent runners ignore the selected suite and run the full A5 workflow.
        suite = ASCEND_A5_CI_SUITE
        dispatch = ASCEND_A5_CI_DISPATCH
        targets = validate_fixed_targets(load_ascend_a5_ci_targets(repo / ASCEND_A5_CI_WORKFLOW), repo)
        modes = [dispatch]
        print(
            "agent-ci: 950/ascend-a5 runner; ignoring selected scope and running "
            ".github/workflows/ascend-a5-ci.yml",
            file=sys.stderr,
        )
    else:
        suite = args.suite
        dispatch = args.dispatch
        targets = validate_targets(catalog, suite, args.targets, repo)
        validate_platform(catalog, suite, args.platform)
        modes = validate_dispatch(catalog, suite, dispatch)
    if args.validate_only:
        print(json.dumps({
            "valid": True,
            "platform": args.platform,
            "suite": suite,
            "targets": targets,
            "dispatch": dispatch,
        }))
        return 0
    if not args.results or not args.metadata:
        parser.error("--results and --metadata are required unless --validate-only is used")
    args.results.mkdir(parents=True, exist_ok=True)
    metadata = {
        "attempt_id": os.environ.get("FLA_AGENT_ATTEMPT_ID"),
        "base_sha": os.environ.get("FLA_AGENT_BASE_SHA"),
        "head_sha": os.environ.get("FLA_AGENT_HEAD_SHA"),
        "platform": args.platform,
        "suite": suite,
        "dispatch": dispatch,
        "targets": targets,
    }
    summary = run_targets(
        catalog, repo, args.platform, suite, targets, dispatch, args.results, modes=modes,
    )
    metadata.update({"status": "invalid_or_failed" if summary["failures"] else "passed", **summary})
    if summary["failures"]:
        metadata["error"] = "; ".join(summary["failures"])
    args.metadata.write_text(json.dumps(metadata, indent=2) + "\n")
    if summary["failures"]:
        raise AgentCIError(metadata["error"])
    print(json.dumps(metadata))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AgentCIError as error:
        print(f"agent-ci error: {error}", file=sys.stderr)
        raise SystemExit(2)
