# Public release checklist

Complete this checklist before changing the GitHub repository visibility.

- [x] Select a project license and add `LICENSE` plus matching package metadata (MIT).
- [ ] Confirm the repository owner and update the clone URL plus `[project.urls]` if the final
      GitHub location differs from `jdbd25414-ops/LayerForge`.
- [ ] Purge the deleted internal reference-profile JSON from Git history before making the existing
      repository public. Deleting it in the latest commit does not remove the corpus name and
      statistics from earlier commits.
- [ ] Review commit messages, author identities, tags, branches, pull requests, issues, Actions
      logs, releases, and repository settings for internal information.
- [ ] Run a secret scanner against the full rewritten history and inspect every finding.
- [ ] Verify that all source artwork, edited PSDs, masks, benchmarks, local profiles, model weights,
      and downloaded third-party sources are untracked.
- [ ] Enable branch protection, dependency updates, code scanning, and private vulnerability
      reporting as appropriate for the project.
- [ ] Run `uv run pytest`, `uv run ruff check .`, `npm test`, and
      `uv run layerforge doctor --load-model` on a clean clone.
- [ ] Confirm third-party dependency and SAM 2 model licenses for the intended distribution and
      commercial-use scenario.
