import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// `npm run build` writes into the Python package, where sam_plat.web serves it from.
// `npm run dev` proxies the API to a running `make app` on its default port, 8000.
const api = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  build: { outDir: "../sam_plat/static", emptyOutDir: true },
  server: { proxy: { "/api": api, "/healthz": api, "/readyz": api, "/metrics": api } },
  test: { environment: "jsdom", globals: true, setupFiles: ["./src/test-setup.ts"] },
});
