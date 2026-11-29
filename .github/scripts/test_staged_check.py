import subprocess
import unittest
from unittest.mock import patch

from staged_check import checked_run, staging_identity


REPOSITORY = "example/archives"
MASTER = "a" * 40
STAGED = "b" * 40
TREE = "c" * 40
PR = {
    "number": 28,
    "merged_at": "2026-01-02T03:04:05Z",
    "merge_commit_sha": MASTER,
    "base": {"ref": "master"},
}
RUN = {
    "id": 36,
    "run_attempt": 2,
    "path": ".github/workflows/check.yml",
    "event": "workflow_dispatch",
    "status": "completed",
    "conclusion": "success",
    "repository": {"full_name": REPOSITORY},
    "head_repository": {"full_name": REPOSITORY},
    "head_branch": "land-queue-example",
    "head_sha": STAGED,
    "display_title": f"Staging {STAGED}",
}
COMMIT = {"tree": {"sha": TREE}, "message": "#28\n\nSource head: " + "d" * 40}


class StagedCheck(unittest.TestCase):
    def find(self, *replies):
        with patch("staged_check.api", side_effect=replies) as api:
            result = checked_run(REPOSITORY, MASTER, TREE)
        return result, [call.args[0] for call in api.call_args_list]

    def test_uses_the_matching_attempt_of_the_exact_staged_tree(self):
        result, paths = self.find([PR], {"workflow_runs": [RUN]}, COMMIT, RUN)
        self.assertEqual(result, (36, 2))
        self.assertEqual(paths, [
            f"repos/{REPOSITORY}/commits/{MASTER}/pulls",
            f"repos/{REPOSITORY}/actions/workflows/check.yml/runs",
            f"repos/{REPOSITORY}/git/commits/{STAGED}",
            f"repos/{REPOSITORY}/actions/runs/36/attempts/2",
        ])

    def test_direct_push_or_pr_targeting_another_branch_does_not_reuse_a_run(self):
        for pulls in ([], [PR | {"merge_commit_sha": STAGED}], [PR | {"base": {"ref": "elsewhere"}}]):
            with self.subTest(pulls=pulls):
                result, paths = self.find(pulls)
                self.assertIsNone(result)
                self.assertEqual(len(paths), 1)

    def test_equal_pr_with_another_tree_and_equal_tree_from_another_pr_are_refused(self):
        for commit in (COMMIT | {"tree": {"sha": "d" * 40}}, COMMIT | {"message": "#27"}):
            with self.subTest(commit=commit):
                result, paths = self.find([PR], {"workflow_runs": [RUN]}, commit)
                self.assertIsNone(result)
                self.assertEqual(len(paths), 3)

    def test_requires_success_and_the_queue_dispatch_identity(self):
        for field, bad in {
            "event": "push",
            "path": ".github/workflows/other.yml",
            "status": "in_progress",
            "conclusion": "failure",
            "repository": {"full_name": "another/archives"},
            "head_repository": None,
            "head_branch": "topic",
            "head_sha": "",
            "display_title": f"Staging {'d' * 40}",
            "run_attempt": None,
        }.items():
            with self.subTest(field=field):
                self.assertIsNone(staging_identity(RUN | {field: bad}, REPOSITORY))

    def test_does_not_carry_success_across_attempts_or_identity_changes(self):
        new_head = "d" * 40
        for result in (
            RUN | {"run_attempt": 3},
            RUN | {"conclusion": "failure"},
            RUN | {"head_branch": "land-queue-new"},
            RUN | {"head_sha": new_head, "display_title": f"Staging {new_head}"},
        ):
            with self.subTest(result=result):
                selected, _ = self.find([PR], {"workflow_runs": [RUN]}, COMMIT, result)
                self.assertIsNone(selected)

    def test_lookup_failure_cannot_return_a_proof(self):
        error = subprocess.CalledProcessError(1, ["gh", "api"])
        with self.assertRaises(subprocess.CalledProcessError):
            self.find([PR], {"workflow_runs": [RUN]}, COMMIT, error)


if __name__ == "__main__":
    unittest.main()
