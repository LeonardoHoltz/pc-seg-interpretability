/**
 * What does a class look like to the model?
 *
 * Activation maximisation: the service starts from a cube of random points with
 * random colours and optimises them to maximise one class's mean logit. Unlike
 * every other request here, nothing about a scene is sent -- the input is noise
 * the service makes itself, so the payload is a header and no arrays at all.
 */
import { encodeArrays, decodeArrays } from "./npbuffer.mjs";
import { config } from "../config.mjs";

export async function runFeatureViz(opts = {}) {
  const {
    endpoint, classValue, points = 4096, steps = 300, lr = 0.05, seed = 0, sparsity = 0.5,
    mode = "occupancy", sigma = 0.05, fraction = 0.05, population = 20,
    radius = 0.08, keep_floor: keepFloor = 0.1, seeds = 10, add = 4, jitter = 0,
    saturation = 12,
    timeoutMs = config.inference.timeouts.saliency, onProgress = () => {},
  } = opts;

  if (!endpoint) throw new Error("no inference endpoint configured");
  if (!Number.isFinite(classValue)) throw new Error("a class must be chosen");

  const body = encodeArrays([], {
    request: "feature_viz",
    feature_viz: { class: classValue, points, steps, lr, seed, sparsity, mode, sigma, fraction, population,
      radius, keep_floor: keepFloor, seeds, add, jitter, saturation },
  });

  onProgress({ phase: "sending", progress: 0.1, message: `Optimising ${steps} steps` });

  let response;
  try {
    response = await fetch(endpoint, {
      method: "POST",
      headers: { "content-type": "application/octet-stream", "x-pcit-request": "feature_viz" },
      body,
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (err) {
    throw new Error(`could not reach the inference service: ${err.message}`);
  }

  const raw = Buffer.from(await response.arrayBuffer());
  if (!response.ok) {
    let detail = raw.toString("utf8", 0, Math.min(raw.length, 300));
    try { detail = JSON.parse(detail).error ?? detail; } catch { /* keep raw */ }
    throw new Error(`inference service returned ${response.status}: ${detail}`);
  }

  onProgress({ phase: "decoding", progress: 0.9, message: "Reading the cloud" });
  const decoded = decodeArrays(raw);
  const meta = decoded.meta?.feature_viz ?? {};
  const xyz = decoded.arrays.get("xyz")?.data;
  const feat = decoded.arrays.get("feat")?.data;
  if (!xyz || !feat) throw new Error("the response carried no `xyz`/`feat`");

  const n = Math.round(xyz.length / 3);
  const width = feat.length / n;
  // The reply sends xyz as [3, N]; the viewer draws from a flat [x,y,z, ...].
  const flat = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    flat[i * 3] = xyz[i];
    flat[i * 3 + 1] = xyz[n + i];
    flat[i * 3 + 2] = xyz[2 * n + i];
  }
  // Colour is the first three feat columns when the config collects it first,
  // which every config here does; otherwise there is nothing to paint with.
  const hasColour = (meta.feat_keys ?? [])[0] === "color";
  const rgb = hasColour ? new Uint8Array(n * 3) : null;
  if (rgb) {
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) rgb[i * 3 + c] = Math.round(255 * Math.min(1, Math.max(0, feat[i * width + c])));
    }
  }

  const history = Array.from(decoded.arrays.get("history")?.data ?? [], Number);
  // The raw occupancy goes to the viewer, which decides where to cut -- moving
  // that threshold is then a redraw rather than another run.
  const occupancy = Array.from(decoded.arrays.get("occupancy")?.data ?? [], Number);
  onProgress({ phase: "done", progress: 1, message: "Done" });
  return {
    at: Date.now(),
    classValue: meta.class ?? classValue,
    points: n, steps, lr, seed,
    featKeys: meta.feat_keys ?? [],
    side: meta.side ?? null,
    spacing: meta.spacing ?? null,
    occupied: meta.occupied ?? occupancy.filter((v) => v > 0.5).length,
    sparsity, mode: meta.mode ?? mode,
    dims: meta.dims ?? null,
    minSpacing: meta.min_spacing ?? null,
    start: meta.start ?? history[0] ?? null,
    end: meta.end ?? history.at(-1) ?? null,
    history,
    cloud: { xyz: Array.from(flat), rgb: rgb ? Array.from(rgb) : null, occupancy },
  };
}
