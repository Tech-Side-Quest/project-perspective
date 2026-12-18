import { defineConfig } from "vite";

export default defineConfig({
  base: "/",
  build: { outDir: "dist", emptyOutDir: true, sourcemap: false, chunkSizeWarningLimit: 900,
    rollupOptions: { input: { main: "index.html", studio: "studio.html" } } },
  server: { host: "127.0.0.1", port: 5177, proxy: { "/api": "http://127.0.0.1:8770", "/gallery": "http://127.0.0.1:8770" } },
  test: { environment: "node", include: ["tests/**/*.test.ts"] },
});
