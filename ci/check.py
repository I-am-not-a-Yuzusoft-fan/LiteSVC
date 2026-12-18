"""Select module suites and run each one from the repository root."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

GROUPS = {
    "data": [2],
    "acoustic": [3, 4, 5, 6],
    "evaluation": [7, 12, 13],
    "audio": [8, 9, 10],
    "web": [11],
    "docs": [14],
}
DOWNSTREAM = {
    "data": ["acoustic"],
    "acoustic": ["evaluation", "audio"],
    "audio": ["web"],
}
PRIVATE = {
    ".wav",
    ".ogg",
    ".mp3",
    ".flac",
    ".m4a",
    ".npy",
    ".npz",
    ".ckpt",
    ".pt",
    ".pth",
    ".safetensors",
    ".onnx",
    ".bin",
}


def select(paths):
    selected = set()
    for name in paths:
        path = Path(name)
        if path.parts[0] == "docs" or name == "README.md":
            selected.add("docs")
        elif (
            len(path.parts) > 1
            and path.parts[0] in ("litesvc", "tests", "requirements")
            and path.parts[1].split(".")[0] in GROUPS
        ):
            selected.add(path.parts[1].split(".")[0])
        else:
            return list(GROUPS)
    pending = list(selected)
    while pending:
        for module in DOWNSTREAM.get(pending.pop(), []):
            if module not in selected:
                selected.add(module)
                pending.append(module)
    return sorted(selected) or list(GROUPS)


def plan(base, head):
    paths = (
        subprocess.check_output(
            ["git", "diff", "--no-renames", "--name-only", "-z", base, head]
        )
        .decode()
        .strip("\0")
    )
    return select(paths.split("\0") if paths else [])


def policy():
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().rstrip("\0")
    for name in tracked.split("\0"):
        path = Path(name.lower())
        if path.suffix in PRIVATE or set(path.parts) & {
            "characters",
            "datasets",
            "tools",
            "checkpoints",
            "outputs",
            "cache",
            "notes",
        }:
            raise SystemExit(f"Private asset tracked: {name}")


def run(group):
    if group not in GROUPS:
        raise SystemExit("Unknown module")
    if group == "docs":
        for term in ("#1", "LiteSVC", "CI gate"):
            if term not in Path("README.md").read_text(encoding="utf8"):
                raise SystemExit(f"Missing README guidance: {term}")
    code = Path("litesvc") / group
    tests = Path("tests") / group
    sys.path.insert(0, str(Path.cwd()))
    suite = (
        unittest.defaultTestLoader.discover(str(tests))
        if tests.is_dir()
        else unittest.TestSuite()
    )
    if not suite.countTestCases():
        if any(code.rglob("*.py")) or code.with_suffix(".py").exists():
            raise SystemExit(f"Add CPU tests under {tests}")
        print(f"{group}: no implementation yet; layout checks only")
        return
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or len(result.skipped) == result.testsRun:
        raise SystemExit(1)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "plan":
        jobs = plan(*sys.argv[2:]) if len(sys.argv) > 2 else list(GROUPS)
        print(jobs)
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            print("groups=" + json.dumps(jobs), file=out)
    elif action == "policy":
        policy()
    else:
        run(action)
