import { defineConfig } from 'vite';

// On GitHub Pages the site lives under /<repo>/; the workflow sets BASE.
export default defineConfig({
  base: process.env.BASE ?? '/',
  server: { port: 5317 },
  build: { target: 'esnext', chunkSizeWarningLimit: 2000 },
});
