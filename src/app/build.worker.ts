/** Web Worker: runs one geometry job per message (see jobRunner.ts). */
import { runJob, transferables, type JobName } from './jobRunner';

self.onmessage = (event: MessageEvent<{ id: number; name: JobName; arg: never }>) => {
  const { id, name, arg } = event.data;
  try {
    const result = runJob(name, arg);
    (self as unknown as Worker).postMessage({ id, result }, transferables(result));
  } catch (error) {
    (self as unknown as Worker).postMessage({ id, error: String(error instanceof Error ? error.stack : error) });
  }
};
