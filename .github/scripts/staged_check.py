"""Find verification that can be reused for the exact tree being checked."""

import json
import re
import subprocess
import sys


def api(path, *fields):
    args = ["gh", "api", "--method", "GET", path]
    for field in fields:
        args.extend(("-f", field))
    return json.loads(subprocess.check_output(args))


def run_identity(run, repository, event):
    head = run.get("head_sha", "")
    run_id = run.get("id")
    attempt = run.get("run_attempt")
    if (
        run.get("path") == ".github/workflows/check.yml"
        and run.get("event") == event
        and run.get("status") == "completed"
        and run.get("conclusion") == "success"
        and (run.get("repository") or {}).get("full_name", "").lower() == repository.lower()
        and (run.get("head_repository") or {}).get("full_name", "").lower() == repository.lower()
        and re.fullmatch(r"[0-9a-f]{40}", head or "")
        and type(run_id) is int
        and run_id > 0
        and type(attempt) is int
        and attempt > 0
    ):
        return run_id, attempt, head
    return None


def staging_identity(run, repository):
    identity = run_identity(run, repository, "workflow_dispatch")
    branch = run.get("head_branch") or ""
    if identity and branch.startswith("land-queue-") and run.get("display_title") == f"Staging {identity[2]}":
        run_id, attempt, head = identity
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
    # GitHub's status=success filter leaves out some successful runs, so the
    # conclusion is checked here, on the run and on its attempt.
    runs = api(
        f"{root}/actions/workflows/check.yml/runs",
        "event=workflow_dispatch", "per_page=30",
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


def pull_request_identity(run, repository, number, head):
    identity = run_identity(run, repository, "pull_request")
    # Only the workflow that runs all four shards uses this title. It names
    # github.sha, the merge commit checked out, rather than the API's head_sha.
    title = re.fullmatch(r"Full check ([0-9a-f]{40})", run.get("display_title") or "")
    if identity and identity[2] == head and title and any(
        pr.get("number") == number and pr.get("base", {}).get("ref") == "master"
        and pr.get("head", {}).get("sha") == head
        for pr in run.get("pull_requests") or ()
    ):
        return identity[0], identity[1], title[1]
    return None


def checked_pull_request(repository, staging_sha, staging_tree):
    root = f"repos/{repository}"
    staged = api(f"{root}/git/commits/{staging_sha}")
    match = re.match(r"#([1-9][0-9]*)\n\nSource head: ([0-9a-f]{40})\n", staged["message"])
    if not match or staged["tree"]["sha"] != staging_tree or len(staged["parents"]) != 1:
        return None
    number, head = int(match[1]), match[2]
    base = staged["parents"][0]["sha"]
    # GitHub's success-filtered list can lag behind the completed run which
    # admitted the PR. Verify completion from the run and attempt records.
    runs = api(
        f"{root}/actions/workflows/check.yml/runs",
        "event=pull_request", f"head_sha={head}", "per_page=12",
    )
    for run in runs["workflow_runs"]:
        identity = pull_request_identity(run, repository, number, head)
        if identity is None:
            continue
        run_id, attempt, merge = identity
        commit = api(f"{root}/git/commits/{merge}")
        if commit["tree"]["sha"] != staging_tree or [p["sha"] for p in commit["parents"]] != [base, head]:
            continue
        result = api(f"{root}/actions/runs/{run_id}/attempts/{attempt}")
        if pull_request_identity(result, repository, number, head) == identity:
            return run_id, attempt
    return None


if __name__ == "__main__":
    lookup = {"master": checked_run, "staging": checked_pull_request}
    try:
        mode, *arguments = sys.argv[1:]
        proof = lookup[mode](*arguments)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Could not look up verification: {error}")
    if proof is not None:
        print(f"{proof[0]}/attempts/{proof[1]}")
