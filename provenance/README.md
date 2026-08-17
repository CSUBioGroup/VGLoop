# Provenance

This directory preserves audit material copied from the internal organized source folder.

- `CODE_COMPARISON_REPORT.md`: comparison of mES-imputed and hPFC-raw source trees.
- `SOURCE_COMPARISON_SHA256.tsv`: hashes for files compared across workflows.
- `SOURCE_MANIFEST_SHA256_PRIVATE_PATHS.tsv`: original manifest that still contains private source paths; do not expose this file as the final public manifest.
- `optional_legacy_sources/`: historical workflow copies. These are retained for provenance and are not the public entry point.

The generated public manifest `PUBLIC_SOURCE_MANIFEST_SHA256.tsv` contains relative paths for the draft repository.
