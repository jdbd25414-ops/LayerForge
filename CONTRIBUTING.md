# Contributing to LayerForge

Thanks for helping improve LayerForge. Bug reports, focused fixes, tests, documentation, and
reproducible mask-quality improvements are welcome.

## Before opening an issue

- Search existing issues first.
- Include the operating system, Python version, device mode, command, and complete error message.
- Use a minimal image you have permission to share. Do not attach proprietary artwork, production
  assets, generated job directories, model checkpoints, or unsanitized reference profiles.
- For segmentation-quality reports, describe the affected part type, expected boundary, and quality
  preset. A small synthetic or freely redistributable reproduction is preferred.

## Development setup

```bash
python .agents/skills/layerforge/scripts/bootstrap.py
uv run layerforge doctor
uv run pytest
uv run ruff check .
npm test
```

The bootstrap downloads a pinned SAM 2 revision and checkpoint. Keep downloaded models, `vendor/`,
`work/`, local profiles, and benchmark outputs out of commits.

## Pull requests

- Keep changes focused and explain user-visible behavior.
- Add or update tests for behavior changes.
- Preserve full-canvas registration, original RGB pixels, native PSD masks, antialiased edges, and
  the visible-pixel-only scope.
- Run the Python and Node test suites plus Ruff before requesting review.
- Confirm that the diff contains no artwork, credentials, internal URLs, absolute local paths,
  proprietary names, or private corpus statistics.

By submitting a contribution, you agree that it may be distributed under the project's MIT License.
