# Backend Integration Skill

Every backend must implement the internal adapter contract.

The contract is `src/twod2vr/backends/base.py`; the engines share `backends/engine.py` (`Engine`, `Run`). Required:
- availability (what is missing, and why it cannot run)
- estimate
- run (or `make(run)` in an `Engine`: a run of workers, each with its lighter retries)
- cleanup

What each user choice means for an engine belongs in `plans.py`, not in the adapter.

Requirements:
- no hard-coded user paths;
- no global model downloads during module import;
- progress events;
- cancellation;
- structured errors;
- deterministic working directory;
- cleanup;
- output validation.

Do not modify upstream code unless necessary. Prefer a thin adapter or a small maintained patch.
