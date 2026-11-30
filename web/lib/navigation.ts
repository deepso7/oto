import type { BlumeData, Navigation } from "blume";

/**
 * Header links to custom pages outside `basePath`.
 *
 * Blume 2.2.7 runs every root-relative `navigation.actions` / `navigation.cta`
 * href through `basePath`, so with `basePath: "/docs"` an action written as
 * `/demo` (a custom page in pages/, served outside the docs mount) renders as
 * `/docs/demo`, a 404, and warns at build time. So blume.config.ts writes such
 * actions as absolute same-site URLs (`https://tryo.to/demo`), which Blume
 * leaves alone, and this turns them back into root-relative links (`/demo`)
 * before the header renders, so they stay in the tab and work on preview
 * deploys and in `blume dev`. Used by the `Header` layout override (docs pages)
 * and by the custom pages that render `PageLayout` themselves.
 */
export const withCustomPageActions = (data: BlumeData, navigation: Navigation = data.navigation): Navigation => {
  const site = data.config.site?.replace(/\/+$/u, "");
  if (!site) {
    return navigation;
  }
  const local = <T extends { href: string }>(item: T): T =>
    item.href.startsWith(`${site}/`) ? { ...item, href: item.href.slice(site.length) } : item;
  return {
    ...navigation,
    actions: navigation.actions?.map(local),
    cta: navigation.cta ? local(navigation.cta) : navigation.cta,
  };
};
