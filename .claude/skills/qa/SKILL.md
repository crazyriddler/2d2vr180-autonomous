# QA Skill

Never accept a green exit code as sufficient.

Validate:
- files exist;
- output dimensions;
- non-zero file size;
- parseability;
- source-view similarity;
- camera trajectory;
- provenance: what was seen, what was imagined;
- no NaN/Inf in 3D data;
- VRAM peak;
- runtime;
- logs.

Tests: `tests/unit` and `tests/integration` (the app), `tests/engines` (the workers, with the exact packages of the app:
`scripts/engine_tests.py`; there a skipped test is a failure; with `--card` they go through the branches of a graphics card that
is not there, so in a test use `DEV` and give the stand-ins' answers where the real network would), `tests/upstream` (rewritten networks against the originals).

Keep small deterministic fixtures in `tests/fixtures/` only if licensing permits.
Large media belongs outside Git.
