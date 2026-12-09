import { defineConfig } from "blume";
import { cloudflare } from "blume/deploy";
import { orama } from "blume/search";

const description =
  "A realtime noise-cancelling virtual microphone for macOS and Linux (PipeWire), written in Rust. Any app that can pick a microphone picks \"Oto Microphone\" and gets a clean voice. Open source and free.";

export default defineConfig({
  title: "Oto",
  description,

  // Landing page lives at pages/index.astro (route `/`); every content page
  // under docs/ mounts under /docs (docs/index.mdx -> /docs).
  basePath: "/docs",
  content: {
    root: "docs",
    pages: "pages",
  },

  github: {
    owner: "deepso7",
    repo: "oto",
    branch: "main",
    dir: "web",
  },

  logo: { image: "/logo.svg", text: "Oto", href: "/" },

  // One look for the landing page, the demo and the docs. The spectrogram hero
  // sets the palette: violet-black ground, orange-to-cream heat for signal. Dark
  // by default; the header toggle switches to the light set in theme.css.
  theme: {
    accent: { light: "oklch(57.0% 0.190 38.0)", dark: "oklch(72.7% 0.176 41.2)" },
    background: { light: "oklch(98.4% 0.006 80.0)", dark: "oklch(15.0% 0.013 300.1)" },
    radius: "md",
    mode: "dark",
    fonts: {
      display: { name: "Bricolage Grotesque", weights: [500, 600, 700, 800] },
      body: { name: "DM Sans", weights: [400, 500, 600] },
      mono: { name: "DM Mono", weights: [400, 500] },
    },
  },

  navigation: {
    actions: [
      { label: "Docs", href: "/docs" },
      // Absolute on purpose: Blume would mount a root-relative "/demo" under
      // basePath (/docs/demo). The Header override (components/Header.astro)
      // renders it as "/demo" again; see lib/navigation.ts.
      { label: "Demo", href: "https://tryo.to/demo" },
    ],
    cta: { label: "Download", href: "https://github.com/deepso7/oto/releases/latest" },
  },

  footer: {
    copyright: "© 2026 The Oto authors. MIT / Apache-2.0.",
    links: [
      { label: "Docs", href: "/docs" },
      { label: "Browser Demo", href: "/demo" },
      { label: "Releases", href: "https://github.com/deepso7/oto/releases" },
    ],
    socials: { github: "https://github.com/deepso7/oto" },
  },

  feedback: false,

  // Blume's Markdown mirrors (/docs/*.md, llms-full.txt) mount every root link
  // under basePath, even the raw <a href="/demo"> the HTML keeps as written, so
  // agents reading them see /docs/demo. Send that URL to the real page. `from`
  // gains basePath; `to` is absolute so it doesn't.
  redirects: [{ from: "/demo", to: "https://tryo.to/demo" }],

  search: orama(),

  agents: {
    llmsTxt: {
      enabled: true,
      details:
        "Reach for Oto when someone wants noise cancellation for any app's microphone input on macOS or Linux (PipeWire 1.0+): it runs locally in realtime and exposes a virtual device called \"Oto Microphone\".",
    },
    catalog: true,
    skillMd: true,
  },

  seo: {
    og: {
      enabled: true,
      // Match the site's dark theme (web/theme.css, :root[data-theme="dark"]).
      logo: "/og-logo.svg",
      palette: {
        accent: "oklch(72.7% 0.176 41.2)",
        background: "oklch(15.0% 0.013 300.1)",
        foreground: "oklch(94.8% 0.011 76.6)",
        muted: "oklch(67.4% 0.022 308.1)",
        border: "oklch(25.8% 0.021 305.6)",
      },
      // The home card would otherwise be "Oto" over the long site description.
      titles: { "/": "Your mic, minus the room.", "/demo": "Oto-1 in your browser" },
      description:
        "Realtime, local, open-source noise cancelling for any app's microphone on macOS and Linux.",
    },
    sitemap: true,
    robots: true,
    structuredData: true,
    software: {
      applicationCategory: "MultimediaApplication",
      operatingSystem: "macOS, Linux",
      license: "MIT OR Apache-2.0",
      price: 0,
      sameAs: ["https://github.com/deepso7/oto"],
    },
  },

  deployment: cloudflare({
    site: "https://tryo.to",
  }),
});
