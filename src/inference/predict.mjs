/**
 * Sends a scene's points to a segmentation service and folds the returned
 * labels back into the scene as a new attribute.
 *
 * Throughput notes: the points never touch the browser and are never turned into
 * JSON. They go straight from the cached octree into one contiguous binary body
 * (see npbuffer.mjs) that the receiving end can wrap in numpy views without
 * copying. The layout asked for -- xyz and rgb as [3, N], every scalar field as
 * [N] -- is also the fastest one available, because per-axis arrays laid end to
 * end already are a C-contiguous [3, N] array. No transposing happens anywhere.
 */
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { readSceneForInference, sceneArrays, withheldFields, instanceColumn } from "./payload.mjs";
import { rewriteSceneWithAttributes } from "../scene/attributes.mjs";
import { encodeArrays, decodeArrays } from "./npbuffer.mjs";
import { classColor, UNLABELED_COLOR, UNLABELED_NAMES } from "../scene/palette.mjs";
import { cacheDirFor, readSidecar } from "../scene/registry.mjs";
import { config } from "../config.mjs";

/** Name of the attribute the returned labels are written into. */
export const PREDICTION_ATTRIBUTE = "prediction";

/**
 * Per object: the class most of its points were given (and what share), and,
 * when the service sent logits, the three classes with the highest softmax
 * probability averaged over its points. Keyed by instance id; null when the
 * scene has no instance field.
 */
export function objectSummary(scene, octree, labels, logits, classNames) {
  let ids;
  try { ids = instanceColumn(scene, octree).data; } catch { return null; }
  const nameOf = (k) => classNames?.[k] ?? classNames?.[String(k)] ?? `class ${k}`;
  const n = labels.length;
  // logits arrive as [K, N]; anything else is ignored rather than misread.
  const K = logits?.shape?.length === 2 && logits.shape[1] === n ? logits.shape[0] : 0;
  const L = K ? logits.data : null;
  const acc = new Map();   // id -> { points, votes: Map(label -> count), prob: Float64Array(K) }
  const p = new Float64Array(K);
  for (let i = 0; i < n; i++) {
    const id = Number(ids[i]);
    let a = acc.get(id);
    if (!a) acc.set(id, (a = { points: 0, votes: new Map(), prob: new Float64Array(K) }));
    a.points++;
    const lab = Number(labels[i]);
    a.votes.set(lab, (a.votes.get(lab) ?? 0) + 1);
    if (!K) continue;
    let max = -Infinity;
    for (let k = 0; k < K; k++) { p[k] = L[k * n + i]; if (p[k] > max) max = p[k]; }
    let sum = 0;
    for (let k = 0; k < K; k++) { p[k] = Math.exp(p[k] - max); sum += p[k]; }
    for (let k = 0; k < K; k++) a.prob[k] += p[k] / sum;
  }
  const out = {};
  for (const [id, a] of acc) {
    const [label, count] = [...a.votes].reduce((b, v) => (v[1] > b[1] ? v : b));
    out[id] = {
      points: a.points,
      predicted: nameOf(label),
      share: count / a.points,
      top: K ? [...a.prob].map((s, k) => ({ name: nameOf(k), p: s / a.points }))
        .sort((x, y) => y.p - x.p).slice(0, 3) : null,
    };
  }
  return out;
}

/** Builds the request body from a scene's octree. */
export function buildPayload(sceneId, { fields = null } = {}) {
  const { scene, octree, n } = readSceneForInference(sceneId);
  const { arrays, described } = sceneArrays(scene, octree, { fields });

  const body = encodeArrays(arrays, {
    scene: sceneId,
    num_points: n,
    bounding_box: scene.tightBoundingBox,
  });

  return { body, numPoints: n, arrays: described, scene, octree };
}

/** What would be sent, without sending it -- and what is being held back. */
export function previewPayload(sceneId, options = {}) {
  const { body, numPoints, arrays, scene, octree } = buildPayload(sceneId, options);
  return {
    numPoints,
    bytes: body.length,
    withheld: withheldFields(scene, octree),
    arrays: arrays.map((a) => ({
      ...a,
      nbytes: a.shape.reduce((x, y) => x * y, 1) *
        ({ "<f4": 4, "|u1": 1, "<i4": 4, "<f8": 8 }[a.dtype] ?? 4),
    })),
  };
}

/**
 * Class name -> colour as the ground truth already shows it, so "chair" looks
 * the same predicted as labelled. The scene's own class tables come first (the
 * class field before the rest), then the dataset's full label spaces from
 * classes.json, which cover classes this scene happens not to contain.
 * Keyed by name, not id, so a model with another label space still matches
 * wherever the words agree.
 */
export function knownClassColors(scene, sceneId) {
  const known = new Map();
  const put = (name, color) => {
    const key = String(name ?? "").toLowerCase();
    if (key && Array.isArray(color) && !known.has(key)) known.set(key, color);
  };
  const primary = scene.classification?.source;
  const attrs = [...(scene.attributes ?? [])]
    .filter((a) => a.name !== PREDICTION_ATTRIBUTE && Array.isArray(a.classes))
    .sort((a, b) => (b.source === primary) - (a.source === primary));
  for (const a of attrs) for (const c of a.classes) put(c.name, c.color);
  let sidecar = null;
  try { sidecar = scene.source ? readSidecar(scene.source, sceneId) : null; } catch { /* none */ }
  const fields = Object.entries(sidecar?.fields ?? {})
    .sort(([a], [b]) => (b === primary) - (a === primary));
  for (const [, f] of fields) for (const c of Object.values(f.classes ?? {})) put(c?.name, c?.color);
  return known;
}

export function buildClassTable(values, names, known = new Map()) {
  const counts = new Map();
  for (let i = 0; i < values.length; i++) {
    const v = Number(values[i]);
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  return [...counts.keys()].sort((a, b) => a - b).map((value, index) => {
    const name = names?.[value] ?? names?.[String(value)] ?? `class ${value}`;
    const unlabeled = UNLABELED_NAMES.has(String(name).toLowerCase());
    // Unknown to the dataset: keyed by the id, not the position in this table,
    // so the same class gets the same colour in every scene and every run.
    return {
      value, index, name,
      color: known.get(String(name).toLowerCase())
        ?? (unlabeled ? UNLABELED_COLOR : classColor(Math.max(0, value))),
      count: counts.get(value),
    };
  });
}

/**
 * @param sceneId   the scene to segment
 * @param endpoint  the service's URL
 */
export async function runSegmentation(sceneId, endpoint, options = {}) {
  const { fields = null, timeoutMs = config.inference.timeouts.predict, onProgress = () => {} } = options;
  if (!endpoint) throw new Error("no inference endpoint configured");

  onProgress({ phase: "reading", progress: 0.05, message: "Reading the scene" });
  const { body, numPoints, scene, octree } = buildPayload(sceneId, { fields });

  onProgress({
    phase: "sending", progress: 0.25,
    message: `Sending ${numPoints.toLocaleString()} points (${(body.length / 1048576).toFixed(1)} MiB)`,
  });

  let response;
  try {
    response = await fetch(endpoint, {
      method: "POST",
      headers: {
        "content-type": "application/octet-stream",
        "x-pcit-scene": sceneId,
        "x-pcit-points": String(numPoints),
      },
      body,
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (err) {
    throw new Error(`could not reach the inference service at ${endpoint}: ${err.message}`);
  }

  const raw = Buffer.from(await response.arrayBuffer());
  if (!response.ok) {
    let detail = raw.toString("utf8", 0, Math.min(raw.length, 400));
    try { detail = JSON.parse(detail).error ?? detail; } catch { /* keep raw */ }
    throw new Error(`inference service returned ${response.status}: ${detail}`);
  }

  onProgress({ phase: "decoding", progress: 0.6, message: "Reading the labels" });

  let labels = null, scores = null, classNames = null, logits = null;
  const type = response.headers.get("content-type") ?? "";
  if (type.includes("json")) {
    const parsed = JSON.parse(raw.toString("utf8"));
    labels = parsed.labels;
    scores = parsed.scores ?? null;
    classNames = parsed.class_names ?? null;
  } else {
    const { meta, arrays } = decodeArrays(raw);
    labels = arrays.get("labels")?.data ?? null;
    scores = arrays.get("scores")?.data ?? null;
    logits = arrays.get("logits") ?? null;
    classNames = meta.class_names ?? null;
  }

  if (!labels) throw new Error("the response contained no `labels` array");
  if (labels.length !== numPoints) {
    throw new Error(`the service returned ${labels.length} labels for ${numPoints} points`);
  }

  // ---- fold the labels back in as new attributes ------------------------
  onProgress({ phase: "building", progress: 0.7, message: "Rebuilding the octree" });

  const classes = buildClassTable(labels, classNames, knownClassColors(scene, sceneId));
  const predicted = new Float64Array(numPoints);
  for (let i = 0; i < numPoints; i++) predicted[i] = Number(labels[i]);

  const scoreCol = scores && scores.length === numPoints
    ? Float64Array.from(scores, Number)
    : null;

  const add = [{
    name: PREDICTION_ATTRIBUTE,
    label: "Predicted class",
    kind: "prediction",
    values: predicted,
    classes,
  }];
  if (scoreCol) {
    add.push({
      name: `${PREDICTION_ATTRIBUTE}_score`,
      label: "Prediction score",
      kind: "prediction",
      values: scoreCol,
    });
  }

  const { scene: updated } = rewriteSceneWithAttributes(sceneId, {
    cacheDir: cacheDirFor(sceneId),
    add,
    onProgress,
  });

  updated.prediction = {
    endpoint, at: Date.now(),
    numPoints, numClasses: classes.length,
    hasScores: Boolean(scoreCol),
    classes: classes.map((c) => ({ value: c.value, name: c.name, count: c.count })),
    instances: objectSummary(scene, octree, labels, logits, classNames),
  };

  writeFileSync(join(cacheDirFor(sceneId), "scene.json"), JSON.stringify(updated, null, 2));
  onProgress({ phase: "done", progress: 1, message: "Done" });
  return updated;
}
