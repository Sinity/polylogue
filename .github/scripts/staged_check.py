"""Find a successful landing-queue check of an exact master tree."""

import json
import re
import subprocess
import sys


def api(path, *fields):
    args = ["gh", "api", "--method", "GET", path]
    for field in fields:
        args.extend(("-f", field))
    return json.loads(subprocess.check_output(args))


def staging_identity(run, repository):
    head = run.get("head_sha", "")
    branch = run.get("head_branch", "")
    run_id = run.get("id")
    attempt = run.get("run_attempt")
    if (
        run.get("path") == ".github/workflows/check.yml"
        and run.get("event") == "workflow_dispatch"
        and run.get("status") == "completed"
        and run.get("conclusion") == "success"
        and (run.get("repository") or {}).get("full_name", "").lower() == repository.lower()
        and (run.get("head_repository") or {}).get("full_name", "").lower() == repository.lower()
        and re.fullmatch(r"[0-9a-f]{40}", head or "")
        and (branch or "").startswith("land-queue-")
        and run.get("display_title") == f"Staging {head}"
        and type(run_id) is int
        and run_id > 0
        and type(attempt) is int
        and attempt > 0
    ):
        return run_id, attempt, branch, head
    return None


def checked_run(repository, master_sha, master_tree):
    root = f"repos/{repository}"
    # The push must be the squash commit of a PR, including the final PR of a
    # batch. Direct pushes and intermediate trees have their own check.
    landed = {
        f"#{pr['number']}"
        for pr in api(f"{root}/commits/{master_sha}/pulls")
        if pr.get("merged_at") and pr.get("merge_commit_sha") == master_sha
        and pr["base"]["ref"] == "master"
    }
    if not landed:
        return None

    # Only look back far enough to find a recent queue run. A missing run,
    # commit, or attempt is always safe to handle by checking master again.
    runs = api(
        f"{root}/actions/workflows/check.yml/runs",
        "event=workflow_dispatch", "status=success", "per_page=12",
    )
    for run in runs["workflow_runs"]:
        identity = staging_identity(run, repository)
        if identity is None:
            continue
        run_id, attempt, _, head = identity
        commit = api(f"{root}/git/commits/{head}")
        if commit["tree"]["sha"] != master_tree:
            continue
        if commit["message"].split("\n", 1)[0] not in landed:
            continue
        result = api(f"{root}/actions/runs/{run_id}/attempts/{attempt}")
        if staging_identity(result, repository) == identity:
            return run_id, attempt
    return None


if __name__ == "__main__":
    try:
        proof = checked_run(*sys.argv[1:])
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Could not look up a staged check: {error}")
    if proof is not None:
        print(f"{proof[0]}/attempts/{proof[1]}")
