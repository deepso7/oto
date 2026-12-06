// Scrolling spectrogram for the landing page hero: time runs right to left, frequency is on a
// log scale from 60 Hz to 12 kHz, and loudness maps to the site's heat scale (violet-black →
// orange → cream). Before the visitor starts their mic it shows a drawn example: a noisy room
// with Oto off, then the same voice with Oto on.

export const F_MIN = 60;
export const F_MAX = 12000;
const DB_FLOOR = -105;
const DB_RANGE = 80;

// Heat scale stops as OKLCH [lightness 0..1, chroma, hue°], blended in OKLCH so brightness rises
// evenly with loudness. The page's --oto-heat-* tokens (theme.css) use the same colours.
const STOPS: [number, [number, number, number]][] = [
  [0, [0.15, 0.013, 300]],
  [0.25, [0.257, 0.1, 306.8]],
  [0.5, [0.464, 0.161, 351]],
  [0.72, [0.663, 0.19, 34.8]],
  [0.88, [0.821, 0.149, 72.1]],
  [1, [0.973, 0.035, 91.1]],
];

/** OKLCH → 8-bit sRGB (ImageData needs bytes). */
function oklchToRgb([L, C, h]: [number, number, number]): [number, number, number] {
  const a = C * Math.cos((h * Math.PI) / 180);
  const b = C * Math.sin((h * Math.PI) / 180);
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  const lin = [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ];
  return lin.map((c) => {
    const v = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.max(c, 0) ** (1 / 2.4) - 0.055;
    return Math.round(Math.min(1, Math.max(0, v)) * 255);
  }) as [number, number, number];
}

const LUT = Array.from({ length: 256 }, (_, i) => {
  const t = i / 255;
  let k = 0;
  while (STOPS[k + 1][0] < t) k++;
  const [a, ca] = STOPS[k];
  const [b, cb] = STOPS[k + 1];
  const u = (t - a) / (b - a);
  // Shortest way round the hue circle.
  let dh = cb[2] - ca[2];
  if (dh > 180) dh -= 360;
  if (dh < -180) dh += 360;
  return oklchToRgb([ca[0] + (cb[0] - ca[0]) * u, ca[1] + (cb[1] - ca[1]) * u, ca[2] + dh * u]);
});

/** The frequency at row `y` of a spectrogram `rows` tall (row 0 is the top, F_MAX). */
export const rowFreq = (y: number, rows: number) => F_MIN * Math.pow(F_MAX / F_MIN, (rows - 1 - y) / (rows - 1));
/** Vertical position (0 at the top, 1 at the bottom) of frequency `f`. */
export const freqPos = (f: number) => 1 - Math.log(f / F_MIN) / Math.log(F_MAX / F_MIN);

export class Spectrogram {
  private g: CanvasRenderingContext2D;
  private col!: ImageData;
  private rows = 0;
  private rowBin: Int32Array = new Int32Array(0);
  private vals = new Float32Array(0);
  private font: string;

  constructor(
    private canvas: HTMLCanvasElement,
    font = "500 11px ui-monospace, monospace",
  ) {
    this.g = canvas.getContext("2d", { willReadFrequently: false })!;
    this.font = font;
    this.resize();
  }

  /** Match the canvas to its CSS box (one column per CSS pixel) and clear it. */
  resize() {
    const r = this.canvas.getBoundingClientRect();
    this.canvas.width = Math.max(200, Math.round(r.width));
    this.canvas.height = this.rows = Math.max(120, Math.round(r.height));
    this.col = this.g.createImageData(1, this.rows);
    this.vals = new Float32Array(this.rows);
    this.rowBin = new Int32Array(0);
    this.g.fillStyle = "oklch(15% 0.013 300)";
    this.g.fillRect(0, 0, this.canvas.width, this.rows);
  }

  private push(vals: Float32Array) {
    const { g, canvas, col, rows } = this;
    g.drawImage(canvas, -1, 0);
    for (let y = 0; y < rows; y++) {
      const c = LUT[Math.max(0, Math.min(255, (vals[y] * 255) | 0))];
      const o = y * 4;
      col.data[o] = c[0];
      col.data[o + 1] = c[1];
      col.data[o + 2] = c[2];
      col.data[o + 3] = 255;
    }
    g.putImageData(col, canvas.width - 1, 0);
  }

  /** Append one column from analyser dB data (`bins` values covering 0 … sampleRate / 2). */
  pushSpectrum(db: Float32Array, sampleRate: number) {
    const { rows } = this;
    if (this.rowBin.length !== rows) {
      const bins = db.length;
      this.rowBin = Int32Array.from({ length: rows }, (_, y) =>
        Math.min(bins - 1, Math.round((rowFreq(y, rows) / (sampleRate / 2)) * bins)),
      );
    }
    for (let y = 0; y < rows; y++) this.vals[y] = Math.min(1, Math.max(0, (db[this.rowBin[y]] - DB_FLOOR) / DB_RANGE));
    this.push(this.vals);
  }

  /** A dashed line at the newest column with a label, e.g. where Oto was switched on. */
  mark(label: string, x = this.canvas.width - 1, style: "solid" | "ghost" = "solid") {
    const { g, rows } = this;
    if (style === "solid") {
      g.fillStyle = "oklch(100% 0 0 / 0.7)";
      for (let y = 0; y < rows; y += 4) g.fillRect(x, y, 1, 2);
    }
    g.font = this.font;
    const w = g.measureText(label).width + 12;
    const left = Math.max(0, style === "ghost" ? x : x - w);
    g.fillStyle = style === "ghost" ? "oklch(100% 0 0 / 0.16)" : "oklch(94.6% 0.011 75)";
    g.fillRect(left, 8, w, 18);
    g.fillStyle = style === "ghost" ? "oklch(94.6% 0.011 75)" : "oklch(17.2% 0.016 307)";
    g.fillText(label, left + 6, 21);
  }

  /** Paint the example: a voice in a noisy room, then the same voice with Oto on from `split` onwards. */
  paintExample(split = 0.56) {
    this.resize();
    const { canvas, rows, vals } = this;
    const W = canvas.width;
    const sw = Math.round(W * split);
    // Seeded noise, so every visit (and the screenshot in the README) paints the same picture.
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    let clickAt = -99;
    for (let x = 0; x < W; x++) {
      const clean = x > sw;
      const t = (x / W) * 16;
      const env = Math.max(0, Math.sin(t * 2.1) * Math.sin(t * 0.37 + 1)) ** 1.2 * (t % 3.1 < 2.5 ? 1 : 0);
      const f0 = 125 + 30 * Math.sin(t * 2.7) + 10 * Math.sin(t * 9);
      if (rnd() < 0.012 && x - clickAt > 18) clickAt = x;
      const click = Math.max(0, 1 - (x - clickAt) / 4);
      for (let y = 0; y < rows; y++) {
        const f = rowFreq(y, rows);
        const lf = Math.log10(f / F_MIN);
        let v = 0;
        for (let h = 1; h < 28; h++) {
          const d = Math.log(f / (f0 * h));
          const formant = 1 + 0.8 * Math.exp(-(((f - 650) / 400) ** 2)) + 0.6 * Math.exp(-(((f - 1800) / 700) ** 2));
          v = Math.max(v, env * formant * 0.62 * Math.exp(-d * d * 1400) * Math.max(0, 1 - h / 30));
        }
        const hum = f < 75 ? 0.5 : Math.abs(f - 120) < 4 ? 0.44 : Math.abs(f - 240) < 4 ? 0.3 : 0;
        const noise =
          Math.max(hum, 0.36 - 0.075 * lf + 0.11 * (rnd() - 0.5) + 0.05 * Math.sin(x * 0.05 + y * 0.02)) +
          click * (0.25 + 0.35 * (lf / 2.3)) * (0.7 + 0.3 * rnd());
        vals[y] = Math.min(1, clean ? v + 0.02 * rnd() : Math.max(v, noise) + v * 0.15);
      }
      this.push(vals);
    }
    this.mark("Oto on", sw);
    this.mark("Oto off", 44, "ghost");
  }
}
