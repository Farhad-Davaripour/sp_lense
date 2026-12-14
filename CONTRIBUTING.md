# Contributing

Choose the target branch before starting work:

- Use `main` only for repository navigation, governance, or cross-study documentation.
- Use the relevant numbered `<number>-<name>` study branch listed in [README.md](README.md) for research code, data, results, papers, and study-specific documentation.
- Preserve completed studies, cited paper commits and versioned tags. Do not move an existing release or paper-snapshot tag.

Use the local Apple-silicon Mac Studio for new SP Lense inference and fine-tuning once it is connected and configured. Keep working data outside OneDrive. If the machine is unavailable, do not switch to Databricks, Kaggle, Google Colab or another cloud platform without explicit authorization. Preserve existing study artifacts, recorded hardware details and cloud resources. Follow the target study’s protocol before running experiments.

For each change:

1. Open an issue describing the intended result.
2. Create `fd/<issue-number>_<description>` from the branch the change will target.
3. Open a pull request to that same long-lived branch and run its branch-specific validation.
4. Squash-merge the pull request after review and successful checks.
5. Verify the merge. Confirm the remote feature branch still points to the merged pull request head and is free of active work, other open pull requests and dependent worktrees. Delete that remote feature branch and verify its removal. A local copy may be retained for reference.

Do not push directly to, force-push, or delete `main` or any long-lived study branch, including numbered study branches and historical `study/*` branches. Preserve all release and `archive/*` branches. Do not delete an active branch, a branch attached to an open pull request, or a branch used by another agent or worktree.

All paths are owned by `@Farhad-Davaripour`. The repository owner retains the pull-request-only bypass documented in the branch protection rules.
