import { defineConfig } from 'vitest/config';

export default defineConfig({
  server: { port: 5317 },
  build: { target: 'esnext', chunkSizeWarningLimit: 2000 },
  // Geometry tests mesh real surfaces and take seconds; allow for a busy machine.
  test: { testTimeout: 60000 },
});
