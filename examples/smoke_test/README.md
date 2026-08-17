# Smoke test

This example verifies the public repository scaffold without requiring large scool files, model checkpoints, or GPU access.

```bash
python ../../VGLoop.py smoke-test --dry-run
python ../../VGLoop.py validate-config --config ../../configs/mes_imputed.yaml
python ../../VGLoop.py validate-config --config ../../configs/hpfc_raw.yaml
```

A future release should add a tiny synthetic `.scool` and one miniature checkpoint for an end-to-end prediction smoke test.
