"""Merge a reviewed PR only after the current merge candidate passes LiteSVC CI."""

import json
import subprocess
import sys

REPO = "I-am-not-a-Yuzusoft-fan/LiteSVC"


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}"]))


def merge(number):
    pr = api(f"pulls/{number}")
    sha = pr["head"]["sha"]
    if (
        pr["base"]["ref"] != "main"
        or pr["state"] != "open"
        or pr["draft"]
        or pr["mergeable"] is not True
    ):
        raise SystemExit(
            "PR is not open, ready and mergeable into main. Retry after GitHub finishes computing mergeability."
        )
    runs = api(f"actions/workflows/modules.yml/runs?event=pull_request&head_sha={sha}")[
        "workflow_runs"
    ]
    runs = [
        r
        for r in runs
        if any(
            p["number"] == number and p["base"]["sha"] == pr["base"]["sha"]
            for p in r["pull_requests"]
        )
    ]
    if not runs or runs[0]["conclusion"] != "success":
        raise SystemExit(
            "No successful current CI. Update the PR with main or wait for CI."
        )
    jobs = api(f"actions/runs/{runs[0]['id']}/jobs")["jobs"]
    if not any(j["name"] == "CI gate" and j["conclusion"] == "success" for j in jobs):
        raise SystemExit("CI gate did not pass")
    subprocess.run(
        [
            "gh",
            "pr",
            "merge",
            str(number),
            "--repo",
            REPO,
            "--squash",
            "--match-head-commit",
            sha,
        ],
        check=True,
    )


if __name__ == "__main__":
    merge(int(sys.argv[1]))
