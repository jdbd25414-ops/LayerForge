# Public release checklist

Complete this checklist before changing the GitHub repository visibility.

- [x] Select a project license and add `LICENSE` plus matching package metadata (MIT).
- [x] Confirm the repository owner and public URLs (`jdbd25414-ops/LayerForge`).
- [x] Purge the deleted internal reference-profile JSON from every reachable commit. A local
      pre-rewrite recovery bundle is stored outside the repository and must not be published.
- [ ] Review commit messages, author identities, tags, branches, pull requests, issues, Actions
      logs, releases, and repository settings for internal information.
- [x] Run `detect-secrets` against every commit in the rewritten history. The only findings were the
      expected model SHA-256 and pinned Git commit hashes in `models/manifest.json`.
- [x] Verify that all source artwork, edited PSDs, masks, benchmarks, local profiles, model weights,
      and downloaded third-party sources are untracked.
- [ ] Enable branch protection, dependency updates, code scanning, and private vulnerability
      reporting as appropriate for the project.
- [x] Run `uv run pytest`, `uv run ruff check .`, `npm test`, `uv lock --check`, and
      `uv run layerforge doctor --load-model` after the public-release changes.
- [ ] Confirm third-party dependency and SAM 2 model licenses for the intended distribution and
      commercial-use scenario.
