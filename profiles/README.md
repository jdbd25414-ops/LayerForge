# Local reference profiles

LayerForge writes reference profiles created by `build-reference-profile` to this directory and
learned correction profiles to `profiles/local/`.

Profile JSON files are ignored by default because aggregate counts, filename tokens, and attachment
names may disclose information about the source asset collection. The source artwork and its
absolute path are not stored. Inspect and sanitize a profile before intentionally adding it to Git.
