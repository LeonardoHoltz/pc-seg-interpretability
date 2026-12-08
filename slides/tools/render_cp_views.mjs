/**
 * Ceteris paribus schematics for the slides: the largest chair of a ScanNet
 * scene in an *empty* room (floor and walls only), with faded copies where a
 * sweep would put it. Same camera and crop as render_object_views.mjs.
 *
 *   node slides/tools/render_cp_views.mjs [sceneDir] [outDir]
 *
 * cp_translate.svg  the chair swept sideways, with an arrow over the path
 * cp_rotate.svg     the chair turned about the vertical axis, with a ring on the floor
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readNpy } from "../../src/io/npy.mjs";

const sceneDir = process.argv[2] ?? "scenes/scannet/val/scene0011_00";
const outDir = process.argv[3] ?? "slides/images";
const CLASS = { wall: 0, floor: 1, chair: 4 };
const VIEW = { az: 0, el: 50 };
const SIZE = 900, RADIUS = 2.3;
// shortcut: crop tuned by hand for scene0011_00 (drops the walls between camera and chair); retune for another scene.
const CROP = { x: [3.2, 6.2], y: [-0.1, 6.3], z: [-1, 2.2] };
const BUDGET = { floor: 11000, wall: 6000, chair: 3000, ghost: 1100 };
const SWEEP = [-2.4, -1.2, 1.2, 2.4]; // metres along Y (the screen's horizontal axis from this camera)
const TURNS = [45, 90];                 // degrees about Z for the rotation view

const coord = readNpy(join(sceneDir, "coord.npy")).data;
const color = readNpy(join(sceneDir, "color.npy")).data;
const segment = readNpy(join(sceneDir, "segment20.npy")).data;
const instance = readNpy(join(sceneDir, "instance.npy")).data;
const P = (i) => [coord[i * 3], coord[i * 3 + 1], coord[i * 3 + 2]];
const C = (i) => [color[i * 3], color[i * 3 + 1], color[i * 3 + 2]];

const thin = (idx, max) =>
  Array.from({ length: Math.min(idx.length, max) }, (_, k) => idx[Math.floor((k * idx.length) / Math.min(idx.length, max))]);
const inCrop = ([x, y, z]) => x >= CROP.x[0] && x <= CROP.x[1] && y >= CROP.y[0] && y <= CROP.y[1] && z >= CROP.z[0] && z <= CROP.z[1];
const ofClass = (cls) => { const out = []; for (let i = 0; i < segment.length; i++) if (segment[i] === cls && inCrop(P(i))) out.push(i); return out; };

// Largest chair instance.
const byInst = new Map();
for (let i = 0; i < segment.length; i++) {
  if (segment[i] !== CLASS.chair || instance[i] < 0) continue;
  if (!byInst.has(instance[i])) byInst.set(instance[i], []);
  byInst.get(instance[i]).push(i);
}
const chair = [...byInst.values()].sort((a, b) => b.length - a.length)[0];
const mean = (pts, k) => pts.reduce((s, p) => s + p[k], 0) / pts.length;
const chairPts = chair.map(P);
const pivot = [mean(chairPts, 0), mean(chairPts, 1), Math.min(...chairPts.map((p) => p[2]))];
const top = Math.max(...chairPts.map((p) => p[2]));

/** Orthographic camera, z up; depth larger = nearer. Same as render_object_views.mjs. */
function project([x, y, z], { az, el }) {
  const a = (az * Math.PI) / 180, e = (el * Math.PI) / 180;
  const toward = x * Math.cos(a) + y * Math.sin(a);
  return [-x * Math.sin(a) + y * Math.cos(a), z * Math.cos(e) - toward * Math.sin(e), toward * Math.cos(e) + z * Math.sin(e)];
}
const rotZ = ([x, y, z], deg) => {
  const t = (deg * Math.PI) / 180, dx = x - pivot[0], dy = y - pivot[1];
  return [pivot[0] + dx * Math.cos(t) - dy * Math.sin(t), pivot[1] + dx * Math.sin(t) + dy * Math.cos(t), z];
};

const background = [...thin(ofClass(CLASS.floor), BUDGET.floor), ...thin(ofClass(CLASS.wall), BUDGET.wall)];
const centre = [mean(background.map(P), 0), mean(background.map(P), 1), mean(background.map(P), 2)];
const toScreen = (p) => project([p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]], VIEW);
const disc = (p, rgb, opacity) => { const [u, v, d] = toScreen(p); return { u, v, d, rgb, opacity }; };

const hex = (rgb) => "#" + rgb.map((n) => Math.round(n).toString(16).padStart(2, "0")).join("");
// Ghosts are drawn in the accent blue so they read as "where it would go", not as more chairs.
const GHOST = [90, 169, 255];

function render(file, ghosts, overlay, { near = Infinity } = {}) {
  const keep = (i) => Math.max(Math.abs(coord[i * 3] - pivot[0]), Math.abs(coord[i * 3 + 1] - pivot[1])) <= near;
  const pts = background.filter(keep).map((i) => disc(P(i), C(i), 1));
  for (const g of ghosts) for (const i of thin(chair, BUDGET.ghost)) pts.push(disc(g(P(i)), GHOST, 0.2));
  for (const i of thin(chair, BUDGET.chair)) pts.push(disc(P(i), C(i), 1));

  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (const p of pts) { minU = Math.min(minU, p.u); maxU = Math.max(maxU, p.u); minV = Math.min(minV, p.v); maxV = Math.max(maxV, p.v); }
  const pad = 4 * RADIUS, scale = (SIZE - 2 * pad) / Math.max(maxU - minU, maxV - minV);
  const w = Math.ceil((maxU - minU) * scale + 2 * pad), h = Math.ceil((maxV - minV) * scale + 2 * pad);
  const xy = (p) => { const [u, v] = toScreen(p); return [pad + (u - minU) * scale, pad + (maxV - v) * scale]; };

  pts.sort((p, q) => p.d - q.d); // painter's order: far first
  const body = pts.map((p) => `<circle cx="${(pad + (p.u - minU) * scale).toFixed(1)}" cy="${(pad + (maxV - p.v) * scale).toFixed(1)}" r="${RADIUS}" fill="${hex(p.rgb)}"${p.opacity < 1 ? ` fill-opacity="${p.opacity}"` : ""}/>`);
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">
<defs><marker id="head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#e8ecf1"/></marker></defs>
${body.join("\n")}
${overlay(xy)}
</svg>\n`;
  writeFileSync(join(outDir, file), svg);
  console.log(`${file}: ${pts.length} points, ${w}x${h}`);
}

mkdirSync(outDir, { recursive: true });

const shift = (dy) => (p) => [p[0], p[1] + dy, p[2]];
render("cp_translate.svg", SWEEP.map(shift), (xy) => {
  const z = top + 0.25;
  const [x1, y1] = xy([pivot[0], pivot[1] + Math.min(...SWEEP), z]);
  const [x2, y2] = xy([pivot[0], pivot[1] + Math.max(...SWEEP), z]);
  return `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#e8ecf1" stroke-width="4" marker-start="url(#head)" marker-end="url(#head)"/>`;
});

render("cp_rotate.svg", TURNS.map((t) => (p) => rotZ(p, t)), (xy) => {
  // A ring on the floor around the pivot, three quarters drawn, ending in an arrowhead.
  const r = 0.8, n = 48, ring = [];
  for (let k = 0; k <= n; k++) {
    const t = (k / n) * 1.5 * Math.PI - Math.PI / 2;
    ring.push(xy([pivot[0] + r * Math.cos(t), pivot[1] + r * Math.sin(t), pivot[2] + 0.02]).map((v) => v.toFixed(1)).join(","));
  }
  return `<polyline points="${ring.join(" ")}" fill="none" stroke="#e8ecf1" stroke-width="4" marker-end="url(#head)"/>`;
}, { near: 1.4 });
