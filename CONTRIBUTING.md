# Contributing

Thanks for your interest. PERSPECTIVE is an experiment from a short-form video series, so it is maintained on a best-effort basis. Issues and small, focused pull requests are welcome.

## Before you start

- **Bugs:** open an issue with the version (V1–V4), the steps to reproduce, the output of `./.venv/bin/python scripts/healthcheck.py`, and your Mac model, RAM and macOS version. Use a gallery photo or a photo you are happy to share publicly. **Never attach personal photos.**
- **Security issues:** do not open a public issue. See [SECURITY.md](SECURITY.md).
- **Larger changes:** open an issue first, so we can agree on the approach before you write the code.

## Development setup

```sh
./scripts/setup.sh                 # .venv, models, frontend build
./scripts/start.sh                 # http://127.0.0.1:8770
cd frontend && npm run dev         # optional: Vite dev server on http://127.0.0.1:5177, proxies /api to :8770
```

V3 and V4 are optional: `./scripts/setup_v3.sh` and `./scripts/setup_v4.sh`.

## Ground rules

1. **Run the tests** before opening a pull request: `./scripts/run_tests.sh`, plus `v3`, `v4` or `e2e` if you touched those parts. Add tests for new behaviour.
2. **Never commit model weights, datasets, personal photos, recordings or `runtime/` output.** `.gitignore` covers the usual paths; check `git status` anyway.
3. **New models or dependencies** must be:
   - downloadable without credentials;
   - pinned to an exact revision or version and verified by size and SHA-256;
   - listed with their licence in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

   Non-commercial or research-only weights must stay optional and opt-in, like V4.
4. **Measure, don't claim.** A change that is described as an improvement needs numbers, with the machine, the photos and the command that produced them. "Looks better" is welcome too, but label it as a visual judgement.
5. **Keep it local.** No telemetry, no analytics, no cloud calls at run time, and the server binds to `127.0.0.1` only.
6. **Keep the boundaries.** The app environment (`.venv`) never imports PyTorch. V3 and V4 run in their own workers and talk to the app over JSON lines.
7. **Keep pixel preservation.** In V3, pixels outside the authorised mask must stay byte-identical; `tests/v3/test_engine_contract.py` checks this.

## Style

- Python 3.13, type hints where they help, short functions. Error messages that reach the UI must be readable sentences, never stack traces.
- TypeScript, strict mode. No new runtime dependencies without discussion.
- The visual language is the Tech Side Quest neo-brutalist system in `frontend/src/tsq.css`: cream, ink, oxblood, mustard, olive and lilac, hard shadows, Poppins and IBM Plex Mono.

By contributing, you agree that your contribution is licensed under the [MIT License](LICENSE).
