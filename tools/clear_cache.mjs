#!/usr/bin/env node
/**
 * Deletes every converted scene: octrees, object libraries, predictions and
 * saliency runs. Scenes reconvert from their sources the next time they open.
 *
 *   npm run clear-cache
 */
import { existsSync, rmSync } from "node:fs";
import { relative, isAbsolute } from "node:path";
import { config, ROOT } from "../src/config.mjs";

const cache = config.paths.cache;
// A misconfigured cache path must not take the repo, the config or the scans with it.
const inside = (p) => { const r = relative(cache, p); return !r.startsWith("..") && !isAbsolute(r); };
const guarded = [ROOT, config.paths.scenes, config.paths.config, ...config.datasets.map((d) => d.path)];
const hit = guarded.find(inside);
if (hit) {
  console.error(`refusing to delete ${cache}: it contains ${hit}`);
  process.exit(1);
}

if (!existsSync(cache)) {
  console.log(`${cache} does not exist, nothing to delete`);
} else {
  rmSync(cache, { recursive: true, force: true });
  console.log(`deleted ${cache}`);
}
