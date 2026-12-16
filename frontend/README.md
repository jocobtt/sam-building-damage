# frontend

The browser page for the building finder: React and TypeScript, built with Vite. `sam_plat/web.py` serves the build and the `/api/*` routes it talks to.

```bash
make ui         # build into ../sam_plat/static (what `make app` and the app image do); needs Node 20.19+ or 22.12+
make ui-dev     # hot reload on http://localhost:5173, proxying /api to `make app` on port 8000
make ui-test    # type check + tests (Vitest, with the API faked)
```

- `src/api.ts` is the typed client for every route; `src/types.ts` mirrors what `web.py` returns.
- `src/useSingle.ts` (one image: analyse, confidence, add/remove buildings, review) and `src/useCompare.ts` (before/after: damage grades, fixes, review) hold the state; `src/components/` only draw it.
- `package-lock.json` pins every dependency; installs use `npm ci --ignore-scripts`.
- The build output is git-ignored. Without it `/` answers 503 with a note to run `make ui`; the API still works.
