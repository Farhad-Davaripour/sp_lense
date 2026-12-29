# Contributing

## Choose a target

- Use `main` for navigation, repository-wide guidance and documentation that covers multiple studies.
- Studies 01–04 are preserved at their [paper commits](README.md#using-this-repository). The table maps older branch names to their current names. For a study-specific change, follow the relevant study protocol and target its numbered branch only when a revision is intended.
- Use the [archive tags](ARCHIVE.md) to inspect historical work. A tag cannot receive a pull request.

The current branch names and contribution process here supersede older routing instructions in the frozen study documents. In particular, the Study 01 and 02 instructions for all changes to target `main` predate the numbered branches. Merging to Study 03 triggers its Databricks deployment workflow.

## Research environment

Use the local Apple silicon Mac Mini and non-OneDrive storage for new inference and fine-tuning. If the Mini is unavailable, obtain explicit approval before using Databricks, Kaggle, Google Colab or another cloud platform. Keep the hardware recorded for completed experiments unchanged, including historical Mac Studio runs. Preserve study artifacts, checkpoints and existing cloud resources.

## Review and merge

1. Open an issue describing the intended result.
2. Create `fd/<issue-number>_<description>` from the branch the change will target.
3. Open a pull request to that same long-lived branch and run its branch-specific validation.
4. Squash-merge the pull request after review and successful checks.
5. Verify the merge. Confirm the remote feature branch still points to the merged pull request head and is free of active work, other open pull requests and dependent worktrees. Delete that remote feature branch and verify its removal. A local copy may be retained for reference.

Protect `main` and the four numbered branches from direct pushes, force pushes and deletion. Preserve release tags, paper tags and all `archive/*` tags. Never move a published tag to a new commit. Do not delete any branch in active use, linked to an open pull request or needed by another worktree.

All paths are owned by `@Farhad-Davaripour`. The repository owner retains the pull-request-only bypass documented in the branch protection rules.
