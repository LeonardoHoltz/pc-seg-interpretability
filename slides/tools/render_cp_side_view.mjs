/**
 * Slide "Resultado 1": the ceteris paribus chart of the transplanted toilet and,
 * under it on the same X axis, a side view of the sweep (camera, wall, the
 * toilet at each step). The toilet is drawn from its own points, seen from the
 * side in its scene pose, at the axis' metric scale.
 *
 *   node slides/tools/render_cp_side_view.mjs [instanceOctreeDir] [out.svg]
 */
import { writeFileSync } from "node:fs";
import { readOctree } from "../../src/octree/read.mjs";

const dir = process.argv[2] ?? "cache/scannet/val/scene0011_01/instances/31";
const out = process.argv[3] ?? "slides/images/cp_side_view.svg";
// LitePT sweep of toilet #31 in scene0011_01 (the app's CP table).
const DATA = [[3.33, 0.02], [4.89, 0.80], [6.45, 0.983], [8.02, 0.87], [9.58, 0.05]];
const ORIGINAL = 6.45;
const WALL = 6.9;   // measured from the scan: wall points behind the toilet
const YAW = 0.279;  // the toilet's yaw in the scene (scene.json "baked")

const X0 = 3.33, X1 = 9.58, L = 110, R = 570;
const px = (x) => L + ((x - X0) / (X1 - X0)) * (R - L);
const PX_PER_M = (R - L) / (X1 - X0);
const CT = 60, CB = 230;
const py = (v) => CB - v * (CB - CT);
const FLOOR = 420;
const f = (n) => n.toFixed(1);

// The toilet's side silhouette: rotate into scene pose, keep (x, z).
const o = readOctree(dir);
const step = Math.max(1, Math.floor(o.count / 700));
const side = [];
for (let i = 0; i < o.count; i += step) {
  side.push([o.x[i] * Math.cos(YAW) - o.y[i] * Math.sin(YAW), o.z[i]]);
}
const toiletAt = (cx, opacity) =>
  `<g fill="#ffffff" fill-opacity="${opacity}">` +
  side.map(([x, z]) => `<circle cx="${f(cx + x * PX_PER_M)}" cy="${f(FLOOR - 2 - z * PX_PER_M)}" r="1.3"/>`).join("") +
  "</g>";

const s = [];
const w = (t) => s.push(t);
w('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 470" font-family="Helvetica Neue, Helvetica, Arial, sans-serif">');
w('<rect width="640" height="470" rx="10" fill="#141922"/>');
w('<text x="340" y="30" fill="#e8ecf1" font-size="18" font-weight="700" text-anchor="middle">P(toilet) média por posição em X — LitePT</text>');
for (const v of [0, 0.25, 0.5, 0.75, 1]) {
  w(`<line x1="${L}" y1="${py(v)}" x2="${R}" y2="${py(v)}" stroke="#28313d"/>`);
  w(`<text x="${L - 10}" y="${py(v) + 5}" fill="#8b97a6" font-size="13" text-anchor="end">${v.toFixed(2)}</text>`);
}
w(`<line x1="${L}" y1="${CT}" x2="${L}" y2="${CB}" stroke="#6b7684" stroke-width="2"/>`);
// the wall's line runs up through the chart so the peak lines up with it
w(`<line x1="${f(px(WALL))}" y1="${CT}" x2="${f(px(WALL))}" y2="${FLOOR}" stroke="#ffffff" stroke-opacity="0.18" stroke-width="2" stroke-dasharray="4 5"/>`);
w(`<polyline points="${DATA.map(([x, v]) => `${f(px(x))},${f(py(v))}`).join(" ")}" fill="none" stroke="#5aa9ff" stroke-width="3.5" stroke-linejoin="round"/>`);
DATA.forEach(([x, v], k) => {
  w(`<circle cx="${f(px(x))}" cy="${f(py(v))}" r="6.5" fill="#5aa9ff" stroke="#0e1116" stroke-width="1.5"/>`);
  const label = v.toFixed(2);
  if (v > 0.5) w(`<text x="${f(px(x))}" y="${f(py(v) - 13)}" fill="#ffffff" font-size="14" font-weight="700" text-anchor="middle">${label}</text>`);
  else w(`<text x="${f(px(x) + (k === 0 ? 10 : -10))}" y="${f(py(v) - 4)}" fill="#ff8a8a" font-size="14" font-weight="700" text-anchor="${k === 0 ? "start" : "end"}">${label}</text>`);
  w(`<line x1="${f(px(x))}" y1="${CB}" x2="${f(px(x))}" y2="${FLOOR - 40}" stroke="#5aa9ff" stroke-opacity="0.35" stroke-dasharray="2 4"/>`);
});

// --- side view ---
w(`<text x="22" y="${CB + 38}" fill="#9ec5ff" font-size="14" font-weight="700">Vista lateral</text>`);
w(`<line x1="20" y1="${FLOOR}" x2="620" y2="${FLOOR}" stroke="#ffffff" stroke-width="3"/>`);
w(`<rect x="${f(px(WALL) - 6)}" y="${FLOOR - 120}" width="12" height="120" fill="#ffffff"/>`);
w(`<text x="${f(px(WALL))}" y="${FLOOR - 128}" fill="#ffffff" font-size="13" text-anchor="middle">parede</text>`);
w(`<text x="${f((px(WALL) + L) / 2 - 40)}" y="${FLOOR - 128}" fill="#8b97a6" font-size="12" text-anchor="middle">cozinha</text>`);
w(`<text x="${f((px(WALL) + R) / 2 + 25)}" y="${FLOOR - 128}" fill="#8b97a6" font-size="12" text-anchor="middle">outro lado da parede</text>`);
// the camera of the scene picture, looking into the room
w(`<g transform="translate(26,${FLOOR - 112})" fill="#ffffff"><rect x="0" y="6" width="30" height="20" rx="3"/><rect x="8" y="1" width="10" height="6" rx="1"/><polygon points="30,10 42,4 42,28 30,22"/></g>`);
w(`<text x="47" y="${FLOOR - 122}" fill="#ffffff" font-size="12" text-anchor="middle">câmera</text>`);
w(`<polygon points="70,${FLOOR - 96} ${L + 40},${FLOOR - 130} ${L + 40},${FLOOR - 60}" fill="#ffffff" fill-opacity="0.06"/>`);
for (const [x] of DATA) w(toiletAt(px(x), Math.abs(x - ORIGINAL) < 1e-6 ? 1 : 0.5));

w('<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#5aa9ff"/></marker></defs>');
w(`<line x1="${L}" y1="${FLOOR + 22}" x2="${R + 8}" y2="${FLOOR + 22}" stroke="#5aa9ff" stroke-width="3" marker-end="url(#ah)"/>`);
for (const [x] of DATA) w(`<text x="${f(px(x))}" y="${FLOOR + 42}" fill="#8b97a6" font-size="12" text-anchor="middle">${x.toFixed(1)} m</text>`);
w(`<text x="22" y="${FLOOR + 26}" fill="#9ec5ff" font-size="12">X</text>`);
w("</svg>");

writeFileSync(out, s.join("\n") + "\n");
console.log(`${out}: toilet ${side.length} points per copy`);
