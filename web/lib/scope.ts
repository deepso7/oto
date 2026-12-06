// Hand-off between the landing page hero and the header's scope: while the hero's live demo
// runs it publishes a source here, and the header (components/OtoHeader.astro) draws that
// waveform instead of its idle trace. One module instance per page load, shared by both
// bundled scripts.

export interface ScopeSource {
  /** Fill `out` with the latest time-domain samples (-1 … 1) of what the visitor hears. */
  read(out: Float32Array<ArrayBuffer>): void;
  readonly size: number;
  /** Whether Oto is on right now. */
  on(): boolean;
}

let source: ScopeSource | null = null;
const listeners = new Set<(s: ScopeSource | null) => void>();

export function setScopeSource(s: ScopeSource | null) {
  source = s;
  listeners.forEach((f) => f(s));
}

/** Call `f` now and on every change; returns the unsubscribe function. */
export function watchScope(f: (s: ScopeSource | null) => void): () => void {
  listeners.add(f);
  f(source);
  return () => listeners.delete(f);
}
