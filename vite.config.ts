import { defineConfig } from 'vite';

export default defineConfig({
  server: { port: 5317 },
  build: { target: 'esnext', chunkSizeWarningLimit: 2000 },
});
