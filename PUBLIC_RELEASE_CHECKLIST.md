# Public release checklist

Complete this checklist before changing the GitHub repository visibility.

- [x] Select a project license and add `LICENSE` plus matching package metadata (MIT).
- [x] Confirm the repository owner and public URLs (`jdbd25414-ops/LayerForge`).
- [x] Purge the deleted internal reference-profile JSON from every reachable commit. A local
      pre-rewrite recovery bundle is stored outside the repository and must not be published.
- [x] Review commit messages, author identities, tags, branches, pull requests, issues, Actions
      logs, releases, and repository settings for internal information.
- [x] Run `detect-secrets` against every commit in the rewritten history. The only findings were the
      expected model SHA-256 and pinned Git commit hashes in `models/manifest.json`.
- [x] Verify that all source artwork, edited PSDs, masks, benchmarks, local profiles, model weights,
      and downloaded third-party sources are untracked.
- [x] Enable lightweight `main` protection, Dependabot, secret scanning with push protection,
      CodeQL default setup, and private vulnerability reporting.
- [x] Run `uv run pytest`, `uv run ruff check .`, `npm test`, `uv lock --check`, and
      `uv run layerforge doctor --load-model` after the public-release changes.
- [x] Audit Python and Node dependency metadata and confirm the SAM 2 Apache-2.0 license. Downstream
      distributors remain responsible for the terms of downloaded models and binary dependencies.
