/**
 * Renders RGB SVGs from a ScanNet scene, for the slides. Standalone: only
 * borrows the app's .npy reader.
 *
 *   node slides/tools/render_object_views.mjs [sceneDir] [outDir]
 *
 * 1. <object>_<view>.svg: the largest chair and table (ScanNet-20 ids 4 and 6),
 *    one orthographic view each (azimuths are ScanNet axes, not the object's
 *    own front), points as discs drawn far-to-near.
 * 2. scene_<n>_<group>.svg: the chair in its surroundings (floor and wall, the
 *    table, the other chairs), all sharing one camera and viewBox so they stack
 *    as layers. <n> is the stacking order, back to front.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readNpy } from "../../src/io/npy.mjs";

const sceneDir = process.argv[2] ?? "scenes/scannet_subset/val/scene0011_00";
const outDir = process.argv[3] ?? "slides/images/views";
const CLASS = { wall: 0, floor: 1, chair: 4, table: 6 };
const VIEWS = [
  { name: "az000", az: 0, el: 20 },
  { name: "az090", az: 90, el: 20 },
  { name: "az180", az: 180, el: 20 },
  { name: "az270", az: 270, el: 20 },
  { name: "az045_high", az: 45, el: 30 },
  { name: "top", az: 0, el: 89.9 },
];
const SIZE = 400; // longer side of the SVG viewBox
const MAX_POINTS = 6000; // keeps each SVG under ~0.5 MB
const RADIUS = 2.4;

// The scene composition: same camera as az000, so the chair reads as the same view.
const SCENE_VIEW = { az: 0, el: 20 };
const SCENE_SIZE = 600;
const SCENE_RADIUS = 2.2;
// shortcut: crop tuned by hand for scene0011_00 (drops the walls between camera and table); retune for another scene.
const CROP = { x: [1.9, 6.2], y: [-0.1, 6.0], z: [-1, 2.2] };
const SCENE_BUDGET = { wall: 7000, floor: 10000, table: 5000, chair: 2500 };

const coord = readNpy(join(sceneDir, "coord.npy")).data;
const color = readNpy(join(sceneDir, "color.npy")).data;
const segment = readNpy(join(sceneDir, "segment20.npy")).data;
const instance = readNpy(join(sceneDir, "instance.npy")).data;

/** Even stride subsample, deterministic so re-renders diff cleanly. */
const thin = (idx, max) =>
  Array.from({ length: Math.min(idx.length, max) }, (_, k) => idx[Math.floor((k * idx.length) / Math.min(idx.length, max))]);

/** Point indices of every instance of `cls`, largest first. */
function instancesOf(cls) {
  const groups = new Map();
  for (let i = 0; i < segment.length; i++) {
    if (segment[i] !== cls || instance[i] < 0) continue;
    if (!groups.has(instance[i])) groups.set(instance[i], []);
    groups.get(instance[i]).push(i);
  }
  const all = [...groups.values()].sort((a, b) => b.length - a.length);
  if (!all.length) throw new Error(`no instance of class ${cls} in ${sceneDir}`);
  return all;
}

/** Orthographic camera orbiting the origin, z up. Returns [u, v, depth], depth larger = nearer. */
function project(x, y, z, az, el) {
  const a = (az * Math.PI) / 180, e = (el * Math.PI) / 180;
  const ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
  const toward = x * ca + y * sa;
  return [-x * sa + y * ca, z * ce - toward * se, toward * ce + z * se];
}

const centroid = (idx) => [0, 1, 2].map((k) => idx.reduce((s, i) => s + coord[i * 3 + k], 0) / idx.length);

/** Projects indices about `centre`; points carry their own colour. */
const projectAll = (idx, centre, { az, el }) => idx.map((i) => {
  const [u, v, d] = project(...[0, 1, 2].map((k) => coord[i * 3 + k] - centre[k]), az, el);
  return { u, v, d, rgb: [color[i * 3], color[i * 3 + 1], color[i * 3 + 2]] };
});

/** A frame tight around every projected point: the longer side is `size`. */
function fit(pts, size, radius) {
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (const p of pts) {
    minU = Math.min(minU, p.u); maxU = Math.max(maxU, p.u);
    minV = Math.min(minV, p.v); maxV = Math.max(maxV, p.v);
  }
  const pad = 2 * radius;
  const scale = (size - 2 * pad) / Math.max(maxU - minU, maxV - minV, 1e-6);
  const w = Math.ceil((maxU - minU) * scale + 2 * pad), h = Math.ceil((maxV - minV) * scale + 2 * pad);
  return { scale, minU, maxV, pad, w, h };
}

const hex = (rgb) => "#" + rgb.map((n) => n.toString(16).padStart(2, "0")).join("");

function svg(pts, { scale, minU, maxV, pad, w, h }, radius) {
  const sorted = [...pts].sort((p, q) => p.d - q.d); // painter's order: far first
  const discs = sorted.map((p) =>
    `<circle cx="${(pad + (p.u - minU) * scale).toFixed(1)}" cy="${(pad + (maxV - p.v) * scale).toFixed(1)}" r="${radius}" fill="${hex(p.rgb)}"/>`);
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">\n${discs.join("\n")}\n</svg>\n`;
}

mkdirSync(outDir, { recursive: true });

// 1. Single objects, several views each.
const chairs = instancesOf(CLASS.chair);
const tables = instancesOf(CLASS.table);
for (const [name, idx] of [["chair", chairs[0]], ["table", tables[0]]]) {
  const pick = thin(idx, MAX_POINTS);
  const c = centroid(pick);
  for (const view of VIEWS) {
    const pts = projectAll(pick, c, view);
    writeFileSync(join(outDir, `${name}_${view.name}.svg`), svg(pts, fit(pts, SIZE, RADIUS), RADIUS));
  }
  console.log(`${name}: ${pick.length} points, ${VIEWS.length} views`);
}

// 2. The chair in its scene, as stackable layers.
const inCrop = (i) => [CROP.x, CROP.y, CROP.z].every(([lo, hi], k) => coord[i * 3 + k] >= lo && coord[i * 3 + k] <= hi);
const cropped = (idx) => idx.filter(inCrop);
const allOf = (cls) => instancesOf(cls).flat();

const focus = cropped(chairs[0]);
const items = [
  { group: "table", idx: thin(cropped(tables[0]), SCENE_BUDGET.table) },
  ...chairs.slice(1).map((c) => ({ group: "chairs", idx: thin(cropped(c), SCENE_BUDGET.chair) })).filter((it) => it.idx.length),
  { group: "chair", idx: thin(focus, SCENE_BUDGET.chair) },
];
const background = [...thin(cropped(allOf(CLASS.floor)), SCENE_BUDGET.floor), ...thin(cropped(allOf(CLASS.wall)), SCENE_BUDGET.wall)];

const centre = centroid(background);
const proj = (idx) => projectAll(idx, centre, SCENE_VIEW);
for (const it of items) {
  it.pts = proj(it.idx);
  it.depth = it.pts.map((p) => p.d).sort((a, b) => a - b)[it.pts.length >> 1]; // median
}
// Objects stack back to front by median depth; neighbouring chairs merge into one layer.
items.sort((a, b) => a.depth - b.depth);
const layers = [{ group: "floor_wall", pts: proj(background) }];
for (const it of items) {
  const last = layers.at(-1);
  if (last.group === it.group && it.group === "chairs") last.pts.push(...it.pts);
  else layers.push({ group: it.group, pts: it.pts });
}

const frame = fit(layers.flatMap((l) => l.pts), SCENE_SIZE, SCENE_RADIUS);
layers.forEach((l, n) => {
  const file = `scene_${n}_${l.group}.svg`;
  writeFileSync(join(outDir, file), svg(l.pts, frame, SCENE_RADIUS));
  console.log(`${file}: ${l.pts.length} points`);
});
