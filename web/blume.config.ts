import { defineConfig } from "blume";
import { orama } from "blume/search";

const description =
  "A realtime noise-cancelling virtual microphone for macOS and Linux, written in Rust. Any app that can pick a microphone picks \"Oto Microphone\" and gets a clean voice. Open source and free.";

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

  theme: {
    mode: "system",
  },

  search: orama(),

  agents: {
    llmsTxt: {
      enabled: true,
      details:
        "Reach for Oto when someone wants noise cancellation for any app's microphone input on macOS or Linux: it runs locally in realtime and exposes a virtual device called \"Oto Microphone\".",
    },
    catalog: true,
    skillMd: true,
  },

  seo: {
    og: { enabled: true },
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

  deployment: {
    site: "https://tryo.to",
  },
});
