/**
 * Front-end for the point cloud interpretability tool.
 *
 * Drives Potree directly rather than loading its stock sidebar, so the
 * colouring controls can be built around what actually matters here:
 * segmentation fields and per-class inspection.
 */

import {
  $, el, fmtInt, fmtBytes, fmtNum, rgbCss, rgbHex, hexRgb, encId, fetchJson, toast, drawThumbnail,
  disposePointCloud,
} from "./util.js";
import { createInstanceManager } from "./instances.js";
import { createSegmentation } from "./segmentation.js";
import { divergingColor } from "./pointview.js";

// ------------------------------------------------------------------- state
const state = {
  scenes: [],
  filter: "",
  convertedOnly: false,   // only scenes with a cached conversion (ready or stale)
  currentId: null,
  info: null,          // scene.json of the loaded scene
  pointcloud: null,
  attribute: null,     // active attribute descriptor
  attrState: new Map(),   // attribute name -> { gradient, range: [lo, hi] }
  // Rendering settings apply to every cloud on screen, the scene and any placed
  // object alike, so a spawned copy never looks different from the scene it
  // came from.
  render: {
    size: 1, sizeType: "ADAPTIVE", shape: "SQUARE", opacity: 1,
    budget: 2, background: "gradient", edl: true, bbox: false,
  },
  classState: new Map(),  // attribute name -> Map(classKey -> { visible, color, picked })
  converting: new Set(),
};

// ------------------------------------------------------------------ potree
if (typeof Potree === "undefined") {
  document.body.innerHTML =
    '<div style="padding:40px;font-family:system-ui;color:#e6ebf1;background:#0d1013;height:100vh">' +
    "<h2>Potree is not vendored yet</h2><p>Run <code>npm run build-viewer</code>, then reload.</p></div>";
  throw new Error("Potree missing");
}

const viewer = new Potree.Viewer($("#render-area"));
window.viewer = viewer;
viewer.setEDLEnabled(true);
viewer.setFOV(60);
viewer.setPointBudget(2_000_000);
viewer.setBackground("gradient");
viewer.setControls(viewer.orbitControls);
viewer.useHQ = false;

/** Potree bundles its own three.js and does not expose it, so borrow the Color type. */
const ThreeColor = Potree.Gradients.SPECTRAL[0][1].constructor;

/**
 * A diverging ramp for signed fields, built from the same function the ablation
 * frames use so a saliency map reads identically in both places.
 *
 * Signed data needs two hues meeting at a neutral: one hue light-to-dark would
 * make "argues against" and "argues for" look like more and less of the same
 * thing. Blue and red with grey between them; the grey sits near the panel's
 * own background so a point that means nothing recedes into it. The poles were
 * checked against this surface for colour-vision separation rather than picked
 * by eye.
 */
Potree.Gradients.DIVERGING = Array.from({ length: 17 }, (_, i) => {
  const t = -1 + (2 * i) / 16;
  const [r, g, b] = divergingColor(t);
  return [i / 16, new ThreeColor(r / 255, g / 255, b / 255)];
});

const GRADIENTS = ["DIVERGING", "SPECTRAL", "VIRIDIS", "PLASMA", "INFERNO", "TURBO", "RAINBOW", "YELLOW_GREEN", "GRAYSCALE"];

/** Does this field carry both signs, so that zero is a meaningful midpoint? */
const isSigned = (opt) => Number.isFinite(opt?.min) && Number.isFinite(opt?.max)
  && opt.min < 0 && opt.max > 0;

/** The symmetric range that puts zero exactly at a diverging ramp's midpoint. */
function symmetricRange(opt) {
  const m = Math.max(Math.abs(opt.min ?? 0), Math.abs(opt.max ?? 0)) || 1;
  return [-m, m];
}

/** Instance library: browse extracted objects, spawn them, move them around. */
const instances = createInstanceManager({
  viewer,
  getSceneInfo: () => state.info,
  getActiveAttributeName: () => state.attribute?.potreeName ?? "rgba",
  styleMaterial: (pointcloud) => styleMaterial(pointcloud),
  // After a merge the scene's octree has changed on disk; reload it.
  reloadScene: async (scene) => { await refreshScenes(); await loadOctree(scene); },
});
window.instances = instances;

/** Segmentation inference: send the scene out, fold the labels back in. */
const segmentation = createSegmentation({
  getSceneInfo: () => state.info,
  reloadScene: async (scene) => { await refreshScenes(); await loadOctree(scene); },
  onPrediction: () => {
    const opt = attributeOptions().find((a) => a.name === "prediction");
    if (opt) selectAttribute(opt);
  },
  // Hovering the ceteris paribus curve puts a translucent copy of the object
  // where it sat when the model scored it along any of the three axes.
  onHoverStep: ({ instanceId, translation, height, rotation }) => {
    const entry = instances.sceneInstances().find((e) => e.id === instanceId);
    if (!entry) return;
    const position = translation
      ? entry.anchor.map((p, a) => p + translation[a])
      : [entry.anchor[0], entry.anchor[1], height];
    instances.showGhost(entry, position, rotation);
  },
  onHoverEnd: () => instances.hideGhost(),
  onPreload: ({ instanceId }) => {
    const entry = instances.sceneInstances().find((e) => e.id === instanceId);
    if (entry) instances.preloadGhost(entry);
  },
  onSelectAttribute: (name) => {
    const opt = attributeOptions().find((a) => a.name === name);
    if (opt) selectAttribute(opt);
  },
  onPickObject: (done) => instances.armInstancePick(done),
  onCancelPick: () => instances.disarmInstancePick(),
});
window.segmentation = segmentation;

/**
 * Builds a stepped gradient so a categorical field reads as flat colour bands
 * instead of a continuous ramp. Each class owns the interval halfway to its
 * neighbours, and the two stops at each boundary share a position to keep the
 * edge as hard as a 64px gradient texture allows.
 */
function categoricalGradient(classes, min, max) {
  const span = (max - min) || 1;
  const t = classes.map((c) => Math.min(1, Math.max(0, (c.value - min) / span)));
  const stops = [];
  for (let i = 0; i < classes.length; i++) {
    const color = new ThreeColor(
      classes[i].color[0] / 255, classes[i].color[1] / 255, classes[i].color[2] / 255);
    const lo = i === 0 ? 0 : (t[i - 1] + t[i]) / 2;
    const hi = i === classes.length - 1 ? 1 : (t[i] + t[i + 1]) / 2;
    stops.push([lo, color], [hi, color]);
  }
  return stops;
}

function gradientCss(gradient) {
  const stops = gradient.map(([t, c]) => `#${c.getHexString()} ${(t * 100).toFixed(2)}%`);
  return `linear-gradient(to right, ${stops.join(",")})`;
}

// ------------------------------------------------------------ scene browser
async function refreshScenes() {
  try {
    const data = await fetchJson("/api/scenes");
    state.scenes = data.scenes;
    $("#scenes-dir").textContent = data.scenesDir;
    $("#scenes-dir").title = data.scenesDir;
    renderSceneList();
    await instances.loadLibrary();
  } catch (err) {
    toast(`Could not list scenes: ${err.message}`, true);
  }
}

function sceneMatches(scene, needle) {
  if (!needle) return true;
  const hay = [scene.id, scene.folder, scene.encoding, ...(scene.fields ?? [])].join(" ").toLowerCase();
  return hay.includes(needle);
}

const SEG_HINT = /^(label|labels|classification|class|semantic|seg|segmentation|instance|category|panoptic|object)/i;

// Keys of groups the user has explicitly expanded; all others start collapsed.
const expandedGroups = new Set();

function renderSceneList() {
  const list = $("#scene-list");
  list.innerHTML = "";

  const needle = state.filter.trim().toLowerCase();
  const visible = state.scenes.filter((s) => sceneMatches(s, needle)
    && (!state.convertedOnly || s.status === "ready" || s.status === "stale"));

  if (visible.length === 0) {
    const note = el("div", "empty-note");
    note.innerHTML = state.scenes.length === 0
      ? `No <code>.pcd</code> files under the scenes folder.<br><br>Drop some in and hit ⟳, or run <code>npm run demo</code>.`
      : state.convertedOnly && !needle
        ? "No scene has been converted yet. Open one to convert it."
        : "No scene matches that filter.";
    list.appendChild(note);
    return;
  }

  // Group by folder so a mapped directory tree stays readable.
  const groups = new Map();
  for (const s of visible) {
    const key = s.folder || "";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(s);
  }

  // When filtering, expand everything so results are visible.
  const filtering = needle.length > 0 || state.convertedOnly;

  for (const [folder, scenes] of [...groups].sort((a, b) => a[0].localeCompare(b[0]))) {
    const key = folder || "scenes";
    // Auto-expand the group that contains the currently open scene.
    const hasActive = scenes.some((s) => s.id === state.currentId);
    if (hasActive) expandedGroups.add(key);

    const isExpanded = filtering || expandedGroups.has(key);

    const group = el("div", "scene-group");
    if (!isExpanded) group.classList.add("collapsed");

    const header = el("div", "group-label");
    header.appendChild(el("span", "group-caret", "▾"));
    header.appendChild(el("span", "", key.toUpperCase()));
    header.appendChild(el("span", "group-count", `${scenes.length}`));

    const body = el("div", "scene-group-body");

    const populate = () => {
      if (body.dataset.loaded) return;
      body.dataset.loaded = "1";
      for (const scene of scenes) body.appendChild(renderSceneCard(scene));
    };

    header.addEventListener("click", () => {
      const closing = !group.classList.contains("collapsed");
      group.classList.toggle("collapsed");
      if (closing) {
        expandedGroups.delete(key);
      } else {
        expandedGroups.add(key);
        populate();
      }
    });
    group.appendChild(header);

    if (isExpanded) populate();
    group.appendChild(body);

    list.appendChild(group);
  }
}

/**
 * Scene thumbnails, by scene id. Fetched once per card render and kept, since
 * the picture only changes when the scene is reconverted -- which drops the
 * entry. `null` means asked for and there isn't one.
 */
const thumbnails = new Map();

/** The picture on a scene card. Empty until the scene has been converted. */
function renderSceneThumb(scene) {
  const box = el("div", "scene-thumb");
  if (scene.status !== "ready") {
    box.classList.add("empty");
    box.title = "Open this scene once and its picture appears here";
    return box;
  }

  const canvas = el("canvas");
  canvas.width = canvas.height = 96;
  box.appendChild(canvas);

  const show = (thumb) => {
    if (thumb) drawThumbnail(canvas, thumb);
    else box.classList.add("empty");
  };

  if (thumbnails.has(scene.id)) {
    show(thumbnails.get(scene.id));
  } else {
    fetchJson(`/api/scenes/${encId(scene.id)}/thumbnail`)
      .then((thumb) => { thumbnails.set(scene.id, thumb); show(thumb); })
      .catch(() => { thumbnails.set(scene.id, null); show(null); });
  }
  return box;
}

function renderSceneCard(scene) {
  const card = el("div", "scene");
  card.dataset.id = scene.id;
  if (scene.id === state.currentId) card.classList.add("selected");
  card.appendChild(renderSceneThumb(scene));

  const row = el("div", "row1");
  row.appendChild(el("div", "nm", scene.name));
  row.appendChild(el("span", `pill ${scene.status}`, scene.status));
  card.appendChild(row);

  card.appendChild(el("div", "meta",
    `${fmtInt(scene.points)} pts · ${fmtBytes(scene.bytes)} · ${scene.encoding ?? "?"}`));

  if (scene.fields) {
    const chips = el("div", "fields");
    for (const f of scene.fields) {
      const chip = el("span", SEG_HINT.test(f) ? "chip seg" : "chip", f);
      chips.appendChild(chip);
    }
    card.appendChild(chips);
  }
  if (scene.error) card.appendChild(el("div", "err", scene.error));

  card.addEventListener("click", () => openScene(scene));
  return card;
}

// -------------------------------------------------------------- conversion
/** Converts a scene if needed, streaming progress into its card. */
function convertScene(scene, { force = false } = {}) {
  return new Promise((resolve, reject) => {
    const card = $(`.scene[data-id="${CSS.escape(scene.id)}"]`);
    let bar = null, statusLine = null;
    if (card) {
      statusLine = el("div", "status-line", "Queued…");
      const wrap = el("div", "scene-progress");
      bar = el("div");
      wrap.appendChild(bar);
      card.appendChild(statusLine);
      card.appendChild(wrap);
    }
    const cleanup = () => {
      state.converting.delete(scene.id);
      // The cache directory has been rewritten, so the old picture is gone.
      thumbnails.delete(scene.id);
      if (card) {
        card.querySelector(".status-line")?.remove();
        card.querySelector(".scene-progress")?.remove();
      }
    };

    state.converting.add(scene.id);
    fetchJson(`/api/scenes/${encId(scene.id)}/convert?force=${force ? 1 : 0}`, { method: "POST" })
      .then(({ jobId }) => {
        const es = new EventSource(`/api/jobs/${jobId}/events`);
        es.onmessage = (event) => {
          const msg = JSON.parse(event.data);
          if (statusLine) statusLine.textContent = msg.message ?? "Working…";
          if (bar) bar.style.width = `${Math.round((msg.progress ?? 0) * 100)}%`;
          setStage(`Converting ${scene.name}`, msg.message ?? "", null);

          if (msg.state === "done") { es.close(); cleanup(); resolve(msg.scene); }
          else if (msg.state === "error") { es.close(); cleanup(); reject(new Error(msg.error)); }
        };
        es.onerror = () => { es.close(); cleanup(); reject(new Error("lost contact with the conversion job")); };
      })
      .catch((err) => { cleanup(); reject(err); });
  });
}

// ------------------------------------------------------------ scene loading
function setStage(title, text, hint) {
  const stage = $("#stage-message");
  stage.classList.remove("hidden");
  $("#stage-title").textContent = title;
  $("#stage-text").textContent = text;
  const h = $("#stage-hint");
  if (hint) { h.style.display = ""; h.textContent = hint; } else { h.style.display = "none"; }
}
const hideStage = () => $("#stage-message").classList.add("hidden");

function unloadCurrent() {
  disposePointCloud(viewer, state.pointcloud);
  state.pointcloud = null;
}

async function openScene(scene) {
  if (state.converting.has(scene.id)) return;

  state.currentId = scene.id;
  renderSceneList();
  setStage(`Loading ${scene.name}`, "Preparing the octree…", null);

  try {
    if (scene.status !== "ready") {
      await convertScene(scene, { force: scene.status === "stale" });
      await refreshScenes();
    }
    const detail = await fetchJson(`/api/scenes/${encId(scene.id)}`);
    if (!detail.converted) throw new Error("conversion produced no scene description");
    await loadOctree(detail.converted);
  } catch (err) {
    console.error(err);
    setStage("Could not load this scene", err.message, null);
    toast(err.message, true);
  }
}

function loadOctree(info) {
  return new Promise((resolve, reject) => {
    const url = `/octree/${encId(info.id)}/metadata.json`;
    let settled = false;

    // Reloading the scene you are already in -- after a detach or an integrate --
    // should feel like a refresh, not like starting over: keep the objects you
    // have placed and stay exactly where the camera was.
    const sameScene = state.info?.id === info.id;
    const view = viewer.scene.view;
    const camera = sameScene
      ? { position: view.position.clone(), yaw: view.yaw, pitch: view.pitch, radius: view.radius }
      : null;

    Potree.loadPointCloud(url, info.name, (e) => {
      if (settled) return;      // Potree's loader can fire more than once
      settled = true;

      if (!sameScene) instances.resetPlaced();
      unloadCurrent();
      const pointcloud = e.pointcloud;
      state.pointcloud = pointcloud;
      const previousAttribute = sameScene ? state.attribute?.potreeName : null;
      state.info = info;
      if (!sameScene) {
        state.attrState = new Map();
        state.classState = new Map();
      }

      viewer.scene.addPointCloud(pointcloud);

      if (camera) {
        viewer.scene.view.position.copy(camera.position);
        viewer.scene.view.yaw = camera.yaw;
        viewer.scene.view.pitch = camera.pitch;
        viewer.scene.view.radius = camera.radius;
      } else {
        viewer.fitToScreen(1.0);
      }
      hideStage();

      $("#scene-title").textContent = info.name;
      $("#scene-sub").textContent =
        `${fmtInt(info.numPoints)} pts · ${info.numNodes} nodes · depth ${info.depth}`;
      $("#control-sub").textContent = info.description || "Colouring and rendering";

      // Re-apply the viewer-wide settings the user already chose, rather than
      // snapping back to defaults every time the scene is rebuilt.
      viewer.setPointBudget(state.render.budget * 1e6);
      viewer.setBackground(state.render.background);
      viewer.setEDLEnabled(state.render.edl);

      buildAttributePanel();
      buildRenderPanel();
      buildInfoPanel();
      // The library marks which objects belong to the scene that is open.
      instances.refreshView();
      instances.restoreDetached();     // detached, undeleted objects float again at their original spot
      segmentation.loadPreview(true);

      // Open on the segmentation field when the scene has one -- that is the
      // reason this tool exists.
      const options = attributeOptions();
      const preferred = (previousAttribute && options.find((a) => a.potreeName === previousAttribute))
        ?? options.find((a) => a.kind === "classification")
        ?? options.find((a) => a.kind === "categorical")
        ?? options.find((a) => a.kind === "color")
        ?? options[0];
      if (preferred) selectAttribute(preferred);

      resolve(pointcloud);
    });

    setTimeout(() => {
      if (!settled) { settled = true; reject(new Error("timed out loading the octree")); }
    }, 60_000);
  });
}

// ------------------------------------------------------- attribute picking
/** The colour modes offered for the loaded scene, in display order. */
function attributeOptions() {
  const info = state.info;
  if (!info) return [];
  const out = [];

  // Inference attributes identified from scene metadata — works for both
  // new-format (kind already set) and old cached scenes (kind was "categorical"
  // or "continuous" before this distinction was added).
  const inferenceNames = new Set([
    ...(info.prediction ? ["prediction", "prediction_score"] : []),
    ...(info.saliencyRuns ?? []).map((r) => r.attribute).filter(Boolean),
    ...(info.saliency?.attribute ? [info.saliency.attribute] : []),
  ]);

  for (const a of info.attributes) {
    const isInference = inferenceNames.has(a.name);
    const kind = isInference && (a.kind === "categorical" || a.kind === "continuous")
      ? (a.classes ? "prediction" : a.name === "prediction_score" ? "prediction" : "saliency")
      : a.kind;

    if (kind === "color") {
      out.push({ ...a, kind, potreeName: "rgba", label: "RGB colour", group: "scene" });
    } else if (kind === "classification") {
      out.push({ ...a, kind, potreeName: "classification", group: "annotation" });
    } else if (a.name === "intensity" && !isInference) {
      out.push({ ...a, kind, potreeName: "intensity", group: "scene" });
      out.push({ ...a, kind, potreeName: "intensity gradient", label: "Intensity (gradient)", group: "scene" });
    } else if (kind === "prediction" || kind === "saliency") {
      out.push({ ...a, kind, potreeName: a.name, group: "inference" });
    } else {
      out.push({ ...a, kind, potreeName: a.name, group: kind === "categorical" ? "annotation" : "scene" });
    }
  }

  out.push({ name: "__elevation", potreeName: "elevation", label: "Elevation", kind: "builtin", group: "scene" });
  out.push({ name: "__lod", potreeName: "level of detail", label: "Octree level", kind: "builtin", group: "scene" });

  const GROUP_ORDER = { annotation: 0, scene: 1, inference: 2 };
  out.sort((a, b) => (GROUP_ORDER[a.group] ?? 1) - (GROUP_ORDER[b.group] ?? 1));
  return out;
}

function buildAttributePanel() {
  const host = $("#attribute-list");
  host.innerHTML = "";
  const options = attributeOptions();
  $("#attr-count").textContent = `${options.length}`;

  const GROUP_LABELS = { annotation: "Labels", scene: "Scene", inference: "Inference" };
  let currentGroup = null;

  for (const opt of options) {
    if (opt.group !== currentGroup) {
      currentGroup = opt.group;
      if (currentGroup) host.appendChild(el("div", "attr-group", GROUP_LABELS[currentGroup] ?? currentGroup));
    }

    const item = el("div", "attr");
    item.dataset.key = opt.potreeName;

    const swatch = el("div", "swatch");
    swatch.style.background = swatchFor(opt);
    item.appendChild(swatch);

    const txt = el("div", "txt");
    txt.appendChild(el("div", "l", opt.label ?? opt.name));
    // Badges say what a field means; whether it rides Potree's classification
    // channel or an extra attribute is a rendering detail. Instance values are
    // object ids, not classes.
    const isInstance = opt.name === state.info.roles?.instance?.field;
    const sub = opt.kind === "builtin" ? "derived"
      : `${opt.source ?? opt.name}${opt.numClasses ? ` · ${opt.numClasses} ${isInstance ? "ids" : "classes"}` : ""}`;
    txt.appendChild(el("div", "k", sub));
    item.appendChild(txt);

    if (isInstance) item.appendChild(el("span", "badge seg", "ids"));
    else if (opt.kind === "classification" || opt.kind === "categorical") item.appendChild(el("span", "badge lut", "classes"));
    else if (opt.kind === "prediction") item.appendChild(el("span", "badge inf", opt.classes ? "classes" : "scalar"));
    else if (opt.kind === "saliency") item.appendChild(el("span", "badge inf", "saliency"));
    else if (opt.kind === "continuous") item.appendChild(el("span", "badge", "scalar"));
    else if (opt.kind === "color") item.appendChild(el("span", "badge", "rgb"));

    item.addEventListener("click", () => selectAttribute(opt));
    host.appendChild(item);
  }
}

function swatchFor(opt) {
  if (opt.kind === "color") return "linear-gradient(135deg,#e05c68,#45c78a,#4e9eff)";
  if (opt.kind === "classification" || opt.kind === "categorical"
      || (opt.kind === "prediction" && opt.classes)) {
    const classes = opt.classes ?? state.info?.classification?.classes ?? [];
    const cols = classes.slice(0, 4).map((c) => rgbCss(c.color));
    if (cols.length === 0) return "#555";
    const step = 100 / cols.length;
    const stops = cols.map((c, i) => `${c} ${i * step}%, ${c} ${(i + 1) * step}%`);
    return `linear-gradient(135deg, ${stops.join(",")})`;
  }
  return gradientCss(Potree.Gradients.SPECTRAL);
}

/**
 * Applies the viewer's current look to one point cloud.
 *
 * This is the only place that decides how a cloud is drawn, so the scene and
 * every placed object stay identical. It matters most for the value ranges: an
 * instance octree carries its own per-object min/max, so left alone a spawned
 * car would stretch the colour ramp across just its own values and render the
 * same number as a different colour than the scene does.
 */
/**
 * The colour ramp for the active attribute, built once and shared by every
 * cloud. Sharing the array matters: Potree regenerates the gradient texture
 * whenever a different object is assigned, and per-class colour edits have to
 * reach the scene and every placed object alike.
 */
let gradientCache = { key: null, value: null };

function currentGradient(opt, st) {
  const isCategorical = opt.kind === "categorical" || (opt.kind === "prediction" && opt.classes);
  if (!isCategorical) return Potree.Gradients[st.gradient];

  const cs = classStateFor(opt);
  const classes = classesFor(opt).map((c) => ({ ...c, color: cs.get(classKey(c))?.color ?? c.color }));
  const key = `${opt.potreeName}|${opt.min}|${opt.max}|${classes.map((c) => c.color.join(",")).join("|")}`;
  if (gradientCache.key !== key) {
    gradientCache = { key, value: categoricalGradient(classes, opt.min, opt.max) };
  }
  return gradientCache.value;
}

/**
 * An exact colour table for a class field: one nearest-filtered texel per
 * integer value, like Potree's own classification LUT. The stepped gradient
 * above lives in a 64px canvas, so any two classes closer than span/64 (most
 * of ScanNet 200) blend into one colour. Null when the span cannot be a
 * texture row; the caller then falls back to that gradient.
 */
let classTextureCache = { key: null, value: null };

function classTexture(opt, material) {
  const width = opt.max - opt.min + 1;
  const maxWidth = viewer.renderer.capabilities?.maxTextureSize ?? 4096;
  if (!Number.isInteger(opt.min) || !Number.isInteger(opt.max) || width > maxWidth) return null;

  const cs = classStateFor(opt);
  const classes = classesFor(opt).map((c) => ({ ...c, color: cs.get(classKey(c))?.color ?? c.color }));
  const key = `${opt.potreeName}|${opt.min}|${opt.max}|${classes.map((c) => c.color.join(",")).join("|")}`;
  if (classTextureCache.key === key) return classTextureCache.value;

  const data = new Uint8Array(width * 4);
  // Values no class claims get the LUT's DEFAULT grey (see applyClassification).
  for (let i = 0; i < width; i++) data.set([89, 97, 107, 255], i * 4);
  for (const c of classes) data.set([...c.color, 255], (c.value - opt.min) * 4);

  // Potree's three.js is private; its classification LUT lends the DataTexture type.
  const lut = material.classificationTexture;
  const texture = new lut.constructor(data, width, 1, lut.format);
  texture.magFilter = texture.minFilter = lut.magFilter;
  texture.needsUpdate = true;
  texture.__shared = true;              // one table for every cloud; disposePointCloud skips it
  classTextureCache.value?.dispose();   // superseded; a cloud still bound to it re-uploads on use
  classTextureCache = { key, value: texture };
  return texture;
}

/**
 * A cloud cut from another scene carries that scene's class ids. Its colours
 * come from this scene's state for the same class *name*, else its own colour.
 */
function foreignColor(c, cs) {
  return cs?.get(classKey(c))?.color ?? c.color;
}

// Potree copies viewer.classifications onto every material each frame; this
// material reads its own table instead, rebuilt from the current class state.
function installForeignClassification(pointcloud) {
  const material = pointcloud.material;
  if (Object.getOwnPropertyDescriptor(material, "classification")?.get) return;
  Object.defineProperty(material, "classification", {
    configurable: true,
    set() {},
    get() {
      const opt = state.attribute?.kind === "classification" ? state.attribute : null;
      const cs = opt ? state.classState.get(opt.potreeName) : null;
      const table = { DEFAULT: { visible: true, name: "other", color: [0.35, 0.38, 0.42, 1.0] } };
      for (const c of pointcloud.__pcitSource.classification) {
        const col = foreignColor(c, cs);
        table[c.index] = {
          visible: cs?.get(classKey(c))?.visible ?? true, name: c.name,
          color: [col[0] / 255, col[1] / 255, col[2] / 255, 1.0],
        };
      }
      return table;
    },
  });
}

/** The categorical LUT for a borrowed cloud: its own values, coloured by name. */
function foreignClassTexture(pointcloud, opt, material) {
  const own = pointcloud.__pcitSource?.attrs?.[opt.name];
  if (!own?.length) return null;
  const min = Math.min(...own.map((c) => c.value)), max = Math.max(...own.map((c) => c.value));
  const width = max - min + 1;
  if (!Number.isInteger(min) || !Number.isInteger(max) || width > (viewer.renderer.capabilities?.maxTextureSize ?? 4096)) return null;
  const cs = classStateFor(opt);
  const colors = own.map((c) => [c.value, foreignColor(c, cs)]);
  const key = `${opt.potreeName}|${colors.map(([v, col]) => `${v}:${col}`).join("|")}`;
  if (pointcloud.__pcitTex?.key === key) return pointcloud.__pcitTex;

  const data = new Uint8Array(width * 4);
  for (let i = 0; i < width; i++) data.set([89, 97, 107, 255], i * 4);
  for (const [v, col] of colors) data.set([...col, 255], (v - min) * 4);
  const lut = material.classificationTexture;
  const texture = new lut.constructor(data, width, 1, lut.format);
  texture.magFilter = texture.minFilter = lut.magFilter;
  texture.needsUpdate = true;
  texture.__shared = true;                  // owned by the cloud, freed below or by disposePointCloud
  pointcloud.__pcitTex?.texture.dispose();
  pointcloud.__pcitTex = { key, texture, min, max };
  return pointcloud.__pcitTex;
}

function styleMaterial(pointcloud) {
  const material = pointcloud.material;
  const r = state.render;

  // Potree's getPointSize() multiplies projFactor by the model matrix's scale,
  // so scaling an object up would fatten its points along with it. Scale is
  // meant to resize the object, not restyle it, so cancel that term out and keep
  // point size frozen to the scene's. (Fixed mode is already in screen pixels
  // and is unaffected by the model matrix, so it needs no compensation.)
  const modelScale = pointcloud.scale?.x ?? 1;
  const sizeCompensation = r.sizeType === "FIXED" ? 1 : (modelScale || 1);
  material.size = r.size / sizeCompensation;
  material.pointSizeType = Potree.PointSizeType[r.sizeType];
  material.shape = Potree.PointShape[r.shape];
  material.opacity = pointcloud.__pcitPreview ? 0.55 : r.opacity;
  pointcloud.showBoundingBox = r.bbox;

  // An object may have been cut from a different scene, whose point density is
  // nothing like this one's. `spacing` drives adaptive point size, so it has to
  // follow the scene being viewed, not the scene the object came from -- a tree
  // taken from a 80 m street into a 8 m indoor scan would otherwise render its
  // points ~10x too big. Potree re-reads this from the geometry every frame, so
  // the override belongs there rather than on the material.
  if (pointcloud !== state.pointcloud && pointcloud.pcoGeometry && state.info) {
    const finest = state.info.spacing / Math.pow(2, state.info.depth ?? 0);
    if (Number.isFinite(finest) && finest > 0) pointcloud.pcoGeometry.spacing = finest;
  }

  // Elevation is a world-space height ramp: every cloud must use the scene's
  // range, not its own, or a spawned object is coloured on its own few metres.
  if (state.info?.tightBoundingBox) {
    material.elevationRange = [
      state.info.tightBoundingBox.min[2],
      state.info.tightBoundingBox.max[2],
    ];
  }

  const opt = state.attribute;
  if (!opt) return;

  // An object borrowed from another scene may not carry this attribute.
  const available = pointcloud.pcoGeometry?.pointAttributes?.attributes?.map((a) => a.name) ?? [];
  const derived = ["elevation", "level of detail"];
  const usable = derived.includes(opt.potreeName)
    || available.includes(opt.potreeName)
    || (opt.potreeName === "intensity gradient" && available.includes("intensity"));
  material.activeAttributeName = usable
    ? opt.potreeName
    : (available.includes("rgba") ? "rgba" : "elevation");

  // Potree's gradient setter makes a new texture and drops the old one on the GPU.
  const replacedTexture = (old) => {
    if (old && old !== material.gradientTexture && !old.__shared) old.dispose();
  };
  const previousTexture = material.gradientTexture;

  if (pointcloud.__pcitSource) installForeignClassification(pointcloud);

  const st = attrStateFor(opt);
  const isClassField = opt.kind === "categorical" || (opt.kind === "prediction" && opt.classes);
  const foreign = isClassField && pointcloud.__pcitSource ? foreignClassTexture(pointcloud, opt, material) : null;
  const table = foreign?.texture ?? (isClassField ? classTexture(opt, material) : null);
  if (table) {
    // What Potree's gradient setter does, _gradient included so that assigning a
    // real ramp later regenerates the texture instead of keeping this one.
    material._gradient = table;
    material.gradientTexture = material.uniforms.gradient.value = table;
    // Half a value of margin puts each integer on its texel's centre.
    const [lo, hi] = foreign ? [foreign.min, foreign.max] : [opt.min, opt.max];
    material.setRange(opt.potreeName, [lo - 0.5, hi + 0.5]);
  } else if (opt.kind === "categorical" || opt.kind === "continuous"
      || opt.kind === "prediction" || opt.kind === "saliency") {
    material.gradient = currentGradient(opt, st);
    material.setRange(opt.potreeName, st.range.slice());
  } else if (opt.kind === "intensity") {
    material.gradient = currentGradient(opt, st);
    material.intensityRange = st.range.slice();
  }
  replacedTexture(previousTexture);
}

/** Re-styles everything on screen: the scene and every placed object. */
function applyToAll() {
  for (const pointcloud of viewer.scene.pointclouds) styleMaterial(pointcloud);
}

function selectAttribute(opt) {
  if (!state.pointcloud) return;
  state.attribute = opt;

  for (const node of document.querySelectorAll(".attr")) {
    node.classList.toggle("active", node.dataset.key === opt.potreeName);
  }

  // The class lookup table lives on the viewer and is shared by every cloud.
  if (opt.kind === "classification") applyClassification(opt);

  applyToAll();
  buildMappingPanel(opt);
}

/**
 * Per-attribute colouring: every scalar in the list keeps its own ramp and its
 * own range, remembered while the scene stays open, so switching between two
 * saliency fields does not carry one's mapping onto the other.
 */
function attrStateFor(opt) {
  const key = opt.potreeName;
  if (!state.attrState.has(key)) {
    // A field that spans zero opens on the diverging ramp, with a range
    // symmetric about zero -- Potree maps [lo, hi] linearly onto the ramp, so
    // an asymmetric range puts the neutral colour somewhere other than zero and
    // the picture quietly lies about which points argue which way.
    const signed = isSigned(opt);
    // A field may say where it wants the ramp to open -- saliency does, because
    // scaling it to its own extremes shows one grey cloud.
    const opening = opt.displayRange
      ?? (signed ? symmetricRange(opt) : [opt.min ?? 0, opt.max ?? 1]);
    const isCategoricalLike = opt.kind === "categorical" || (opt.kind === "prediction" && opt.classes);
    state.attrState.set(key, {
      gradient: isCategoricalLike ? null : (signed ? "DIVERGING" : "SPECTRAL"),
      range: opening.slice(),
    });
  }
  return state.attrState.get(key);
}

function classesFor(opt) {
  if (opt.kind === "classification") return state.info.classification?.classes ?? [];
  return opt.classes ?? [];
}

/**
 * Who a class is, for remembering its state: the name, not the position in the
 * table. A new segmentation can predict a class the last one did not, which
 * shifts every position after it -- keyed by position, the remembered colours
 * then land on the wrong classes.
 */
const classKey = (c) => c.name ?? `value ${c.value}`;

/** Per-class colour + visibility, remembered while the scene stays loaded. */
function classStateFor(opt) {
  const key = opt.potreeName;
  if (!state.classState.has(key)) state.classState.set(key, new Map());
  const m = state.classState.get(key);
  for (const c of classesFor(opt)) {
    const st = m.get(classKey(c));
    // A class seen for the first time (a new run can add some) gets an entry;
    // a colour picked by hand outlives new results, any other follows the table.
    if (!st) m.set(classKey(c), { visible: true, color: c.color.slice(), picked: false });
    else if (!st.picked) st.color = c.color.slice();
  }
  return m;
}

/**
 * Pushes the class table into Potree's classification LUT.
 *
 * This has to go through the *viewer*, not the material: viewer.update() copies
 * `viewer.classifications` onto every point cloud material each frame, so
 * anything written straight to the material is overwritten within one frame.
 */
function applyClassification(opt) {
  const cs = classStateFor(opt);
  const table = {};
  for (const c of classesFor(opt)) {
    const st = cs.get(classKey(c));
    table[c.index] = {
      visible: st.visible,
      name: c.name,
      color: [st.color[0] / 255, st.color[1] / 255, st.color[2] / 255, 1.0],
    };
  }
  table.DEFAULT = { visible: true, name: "other", color: [0.35, 0.38, 0.42, 1.0] };

  viewer.setClassifications(table);
  state.pointcloud.material.recomputeClassification();
}

// ---------------------------------------------------------- mapping panel
function buildMappingPanel(opt) {
  const host = $("#mapping-content");
  host.innerHTML = "";
  $("#mapping-title").textContent =
    opt.kind === "classification" || opt.kind === "categorical"
    || (opt.kind === "prediction" && opt.classes) ? "Classes" : "Mapping";

  if (opt.kind === "color") {
    host.appendChild(el("div", "note",
      "Points are drawn with the RGB values stored in the PCD file. Switch to a scalar field to inspect it."));
    return;
  }
  if (opt.kind === "builtin") {
    host.appendChild(el("div", "note", opt.potreeName === "elevation"
      ? "Height above the scene's lowest point, mapped through Potree's elevation ramp."
      : "Colour by octree level, which shows how the viewer is streaming detail."));
    return;
  }
  if (opt.kind === "classification" || opt.kind === "categorical"
      || (opt.kind === "prediction" && opt.classes)) {
    buildClassPanel(host, opt);
    return;
  }
  buildScalarPanel(host, opt);
}

function buildClassPanel(host, opt) {
  const classes = classesFor(opt);
  const cs = classStateFor(opt);
  const isLut = opt.kind === "classification";
  const total = classes.reduce((a, c) => a + c.count, 0) || 1;

  // tools
  const tools = el("div", "legend-tools");
  const search = el("input");
  search.placeholder = "Filter classes…";
  tools.appendChild(search);
  if (isLut) {
    const allBtn = el("button", "btn small", "All");
    allBtn.title = "Show every class";
    allBtn.addEventListener("click", () => {
      for (const st of cs.values()) st.visible = true;
      applyClassification(opt);
      buildMappingPanel(opt);
    });
    tools.appendChild(allBtn);
  }
  host.appendChild(tools);

  const legend = el("div", "legend");
  host.appendChild(legend);

  const draw = () => {
    legend.innerHTML = "";
    const needle = search.value.trim().toLowerCase();
    const shown = classes.filter((c) =>
      !needle || c.name.toLowerCase().includes(needle) || String(c.value).includes(needle));

    if (shown.length === 0) {
      legend.appendChild(el("div", "empty-note", "No class matches."));
      return;
    }

    for (const c of shown) {
      const st = cs.get(classKey(c));
      const row = el("div", "legend-item");
      if (!st.visible) row.classList.add("hidden-class");

      // colour swatch doubles as a colour picker
      const sw = el("div", "sw");
      sw.style.background = rgbCss(st.color);
      const picker = el("input");
      picker.type = "color";
      picker.value = rgbHex(st.color);
      picker.addEventListener("input", () => {
        st.color = hexRgb(picker.value);
        st.picked = true;
        sw.style.background = rgbCss(st.color);
        if (isLut) applyClassification(opt);
        else refreshCategoricalGradient();
      });
      sw.appendChild(picker);
      row.appendChild(sw);

      const name = el("div", "nm", c.name);
      name.title = `value ${c.value} · index ${c.index}`;
      row.appendChild(name);

      const pct = (100 * c.count) / total;
      const cnt = el("div", "cnt", pct >= 0.1 ? `${pct.toFixed(1)}%` : "<0.1%");
      cnt.title = `${fmtInt(c.count)} points`;
      row.appendChild(cnt);

      if (isLut) {
        const solo = el("div", "solo", "only");
        solo.title = "Show only this class";
        solo.addEventListener("click", () => {
          for (const [k, s] of cs) s.visible = k === classKey(c);
          applyClassification(opt);
          draw();
        });
        row.appendChild(solo);

        const eye = el("div", "eye", st.visible ? "◉" : "○");
        eye.title = st.visible ? "Hide this class" : "Show this class";
        eye.addEventListener("click", () => {
          st.visible = !st.visible;
          applyClassification(opt);
          draw();
        });
        row.appendChild(eye);
      }
      legend.appendChild(row);
    }
  };
  search.addEventListener("input", draw);
  draw();

  if (isLut) {
    host.appendChild(el("div", "note",
      "This field drives Potree's class lookup table, so classes can be recoloured and hidden live."));
  } else {
    const note = el("div", "note");
    note.textContent = "Shown as flat colour bands. Only the class field chosen at conversion time " +
      "supports hiding individual classes — reconvert with this field as the class field to get that.";
    host.appendChild(note);

    const btn = el("button", "btn", `Make "${opt.source}" the class field`);
    btn.style.marginTop = "8px";
    btn.addEventListener("click", () => reconvertWithPrimary(opt.source));
    host.appendChild(btn);
  }
}

function refreshCategoricalGradient() {
  gradientCache = { key: null, value: null };
  applyToAll();
}

async function reconvertWithPrimary(field) {
  const scene = state.scenes.find((s) => s.id === state.currentId);
  if (!scene) return;
  try {
    setStage(`Reconverting ${scene.name}`, `Using "${field}" as the class field…`, null);
    const jobScene = await new Promise((resolve, reject) => {
      fetchJson(`/api/scenes/${encId(scene.id)}/convert?force=1&primary=${encodeURIComponent(field)}`,
        { method: "POST" })
        .then(({ jobId }) => {
          const es = new EventSource(`/api/jobs/${jobId}/events`);
          es.onmessage = (ev) => {
            const msg = JSON.parse(ev.data);
            setStage(`Reconverting ${scene.name}`, msg.message ?? "", null);
            if (msg.state === "done") { es.close(); resolve(msg.scene); }
            else if (msg.state === "error") { es.close(); reject(new Error(msg.error)); }
          };
          es.onerror = () => { es.close(); reject(new Error("lost contact with the conversion job")); };
        }).catch(reject);
    });
    await refreshScenes();
    await loadOctree(jobScene);
    toast(`"${field}" is now the class field`);
  } catch (err) {
    setStage("Reconversion failed", err.message, null);
    toast(err.message, true);
  }
}

function buildScalarPanel(host, opt) {
  const st = attrStateFor(opt);
  const material = state.pointcloud.material;
  const isIntensity = opt.kind === "intensity";
  const showGradient = !(isIntensity && opt.potreeName === "intensity");

  if (showGradient) {
    const ctl = el("div", "ctl");
    ctl.appendChild(Object.assign(el("label"), { innerHTML: "<span>Colour ramp</span>" }));
    const preview = el("div", "gradient-preview");
    preview.style.background = gradientCss(Potree.Gradients[st.gradient]);
    ctl.appendChild(preview);

    const select = el("select");
    for (const g of GRADIENTS) {
      const o = el("option", null, g.toLowerCase().replace("_", " "));
      o.value = g;
      if (g === st.gradient) o.selected = true;
      select.appendChild(o);
    }
    select.addEventListener("change", () => {
      st.gradient = select.value;
      preview.style.background = gradientCss(Potree.Gradients[st.gradient]);
      applyToAll();
    });
    ctl.appendChild(select);
    host.appendChild(ctl);
  } else {
    host.appendChild(el("div", "note",
      "Greyscale intensity. Pick “Intensity (gradient)” to run it through a colour ramp instead."));
  }

  // value range
  const signed = isSigned(opt);
  const lo = signed ? symmetricRange(opt)[0] : (opt.min ?? 0);
  const hi = signed ? symmetricRange(opt)[1] : (opt.max ?? 1);
  const ctl = el("div", "ctl");
  const label = el("label");
  label.appendChild(el("span", null, "Value range"));
  const valLabel = el("span", "val");
  label.appendChild(valLabel);
  ctl.appendChild(label);

  const dual = makeDualRange(lo, hi, st.range, (range) => {
    st.range = range;
    applyToAll();
    valLabel.textContent = `${fmtNum(range[0])} – ${fmtNum(range[1])}`;
  });
  valLabel.textContent = `${fmtNum(st.range[0])} – ${fmtNum(st.range[1])}`;
  ctl.appendChild(dual);

  const readout = el("div", "range-readout");
  readout.appendChild(el("span", null, fmtNum(lo)));
  readout.appendChild(el("span", null, fmtNum(hi)));
  ctl.appendChild(readout);

  // Dragging the handles freely is useful, but it moves zero off the ramp's
  // neutral point; one click puts it back.
  if (signed) {
    const centre = el("button", "btn small", "Centre on 0");
    centre.style.marginTop = "6px";
    centre.title = "Make the range symmetric, so the neutral colour means zero";
    centre.addEventListener("click", () => {
      st.range = opt.displayRange ? opt.displayRange.slice() : symmetricRange(opt);
      applyToAll();
      buildMappingPanel(opt);
    });
    ctl.appendChild(centre);
    ctl.appendChild(el("div", "lib-meta",
      "Signed field: blue argues against, red argues for, grey is no opinion. "
      + "Zero sits in the middle only while the range stays symmetric."));
  }

  const reset = el("button", "btn small", "Reset range");
  reset.addEventListener("click", () => {
    st.range = [lo, hi];
    buildMappingPanel(opt);
    applyToAll();
  });
  ctl.appendChild(reset);
  host.appendChild(ctl);

  const stats = el("dl", "kv");
  for (const [k, v] of [["field", opt.source ?? opt.name], ["min", fmtNum(opt.min)], ["max", fmtNum(opt.max)]]) {
    stats.appendChild(el("dt", null, k));
    stats.appendChild(el("dd", null, String(v)));
  }
  host.appendChild(stats);
}

/** Two overlaid range inputs acting as one min/max control. */
function makeDualRange(min, max, value, onChange) {
  const wrap = el("div", "dual");
  wrap.appendChild(el("div", "track"));
  const fill = el("div", "fill");
  wrap.appendChild(fill);

  const STEPS = 1000;
  const toSlider = (v) => Math.round(((v - min) / ((max - min) || 1)) * STEPS);
  const toValue = (s) => min + (s / STEPS) * (max - min);

  const lo = el("input"), hi = el("input");
  for (const [inp, v] of [[lo, value[0]], [hi, value[1]]]) {
    inp.type = "range";
    inp.min = 0; inp.max = STEPS; inp.step = 1;
    inp.value = toSlider(v);
    wrap.appendChild(inp);
  }

  const sync = () => {
    let a = Number(lo.value), b = Number(hi.value);
    if (a > b) { [a, b] = [b, a]; }
    fill.style.left = `${(a / STEPS) * 100}%`;
    fill.style.width = `${((b - a) / STEPS) * 100}%`;
    onChange([toValue(a), toValue(b)]);
  };
  lo.addEventListener("input", sync);
  hi.addEventListener("input", sync);

  fill.style.left = `${(toSlider(value[0]) / STEPS) * 100}%`;
  fill.style.width = `${((toSlider(value[1]) - toSlider(value[0])) / STEPS) * 100}%`;
  return wrap;
}

// --------------------------------------------------------- rendering panel
function buildRenderPanel() {
  const host = $("#render-content");
  host.innerHTML = "";
  const r = state.render;

  // Every control writes to the shared settings and then re-styles all clouds,
  // so placed objects never drift away from the scene's look.
  const change = (key, value) => { r[key] = value; applyToAll(); };

  host.appendChild(slider("Point budget", 0.1, 10, 0.1, r.budget,
    (v) => { r.budget = v; viewer.setPointBudget(v * 1e6); }, (v) => `${v.toFixed(1)}M`));

  host.appendChild(slider("Point size", 0.1, 3, 0.05, r.size,
    (v) => change("size", v), (v) => v.toFixed(2)));

  host.appendChild(dropdown("Size mode", {
    ADAPTIVE: "adaptive", FIXED: "fixed", ATTENUATED: "attenuated",
  }, r.sizeType, (k) => change("sizeType", k)));

  host.appendChild(dropdown("Point shape", {
    SQUARE: "square", CIRCLE: "circle", PARABOLOID: "paraboloid",
  }, r.shape, (k) => change("shape", k)));

  host.appendChild(slider("Opacity", 0.05, 1, 0.05, r.opacity,
    (v) => change("opacity", v), (v) => v.toFixed(2)));

  host.appendChild(dropdown("Background", {
    gradient: "gradient", skybox: "skybox", black: "black", white: "white", none: "none",
  }, r.background, (k) => { r.background = k; viewer.setBackground(k); }));

  host.appendChild(toggle("Eye-dome lighting", r.edl,
    (on) => { r.edl = on; viewer.setEDLEnabled(on); }));
  host.appendChild(toggle("Bounding box", r.bbox,
    (on) => change("bbox", on)));

  // How a selected or inspected object is outlined. A contour follows the convex
  // hull of the footprint; a box is the plain axis-aligned one, which swallows
  // half a room for anything long and thin.
  host.appendChild(dropdown("Selection outline", {
    contour: "contour", box: "bounding box",
  }, instances.highlightStyle(), (k) => instances.setHighlightStyle(k)));
}

function slider(labelText, min, max, step, value, onInput, fmt = String) {
  const ctl = el("div", "ctl");
  const label = el("label");
  label.appendChild(el("span", null, labelText));
  const val = el("span", "val", fmt(value));
  label.appendChild(val);
  ctl.appendChild(label);

  const input = el("input");
  input.type = "range";
  input.min = min; input.max = max; input.step = step; input.value = value;
  input.addEventListener("input", () => {
    const v = Number(input.value);
    val.textContent = fmt(v);
    onInput(v);
  });
  ctl.appendChild(input);
  return ctl;
}

function dropdown(labelText, options, initial, onChange) {
  const ctl = el("div", "ctl");
  const label = el("label");
  label.appendChild(el("span", null, labelText));
  ctl.appendChild(label);

  const select = el("select");
  for (const [k, text] of Object.entries(options)) {
    const o = el("option", null, text);
    o.value = k;
    if (k === initial) o.selected = true;
    select.appendChild(o);
  }
  select.addEventListener("change", () => onChange(select.value));
  ctl.appendChild(select);
  return ctl;
}

function toggle(labelText, initial, onChange) {
  const row = el("div", "toggle-row");
  row.appendChild(el("span", null, labelText));
  const sw = el("div", `switch${initial ? " on" : ""}`);
  sw.addEventListener("click", () => {
    const on = !sw.classList.contains("on");
    sw.classList.toggle("on", on);
    onChange(on);
  });
  row.appendChild(sw);
  return row;
}

// -------------------------------------------------------------- info panel
function buildInfoPanel() {
  const info = state.info;
  const host = $("#info-content");
  host.innerHTML = "";

  const rows = [
    ["points", fmtInt(info.numPoints)],
    ["skipped", fmtInt(info.numSkipped)],
    ["source", info.encoding],
    ["nodes", fmtInt(info.numNodes)],
    ["depth", info.depth],
    ["spacing", `${info.spacing.toFixed(3)} m`],
    ["bytes/pt", info.bytesPerPoint],
    ["octree", fmtBytes(info.octreeBytes)],
  ];
  const dl = el("dl", "kv");
  for (const [k, v] of rows) {
    dl.appendChild(el("dt", null, k));
    dl.appendChild(el("dd", null, String(v)));
  }
  host.appendChild(dl);

  const size = [0, 1, 2].map((i) => info.tightBoundingBox.max[i] - info.tightBoundingBox.min[i]);
  const dims = el("dl", "kv");
  dims.style.marginTop = "10px";
  dims.appendChild(el("dt", null, "extent"));
  dims.appendChild(el("dd", null, size.map((v) => v.toFixed(1)).join(" × ") + " m"));
  host.appendChild(dims);

  if (info.numSkipped > 0) {
    host.appendChild(el("div", "note",
      `${fmtInt(info.numSkipped)} point(s) had a non-finite coordinate and were left out.`));
  }
}

// ---------------------------------------------------------- stats overlay
let statsVisible = false;
let frames = 0, lastFpsUpdate = performance.now(), fps = 0;

function tickStats() {
  frames++;
  const now = performance.now();
  if (now - lastFpsUpdate > 500) {
    fps = Math.round((frames * 1000) / (now - lastFpsUpdate));
    frames = 0;
    lastFpsUpdate = now;

    if (statsVisible) {
      const pc = state.pointcloud;
      const visible = pc?.numVisiblePoints ?? 0;
      const nodes = pc?.visibleNodes?.length ?? 0;
      $("#stats-overlay").innerHTML =
        `<div><b>fps</b> ${fps}</div>` +
        `<div><b>visible</b> ${fmtInt(visible)} pts</div>` +
        `<div><b>nodes</b> ${nodes}</div>` +
        `<div><b>loading</b> ${Potree.numNodesLoading}</div>`;
    }
  }
  requestAnimationFrame(tickStats);
}
requestAnimationFrame(tickStats);

// ------------------------------------------------------------------ wiring
$("#scene-search").addEventListener("input", (e) => {
  state.filter = e.target.value;
  renderSceneList();
});
$("#scene-converted-only").addEventListener("change", (e) => {
  state.convertedOnly = e.target.checked;
  renderSceneList();
});
$("#refresh-scenes").addEventListener("click", refreshScenes);
$("#toggle-scenes").addEventListener("click", () => $("#app").classList.toggle("hide-scenes"));
$("#toggle-controls").addEventListener("click", () => $("#app").classList.toggle("hide-controls"));
$("#btn-fit").addEventListener("click", () => { if (state.pointcloud) viewer.fitToScreen(1.0); });
$("#btn-stats").addEventListener("click", (e) => {
  statsVisible = !statsVisible;
  $("#stats-overlay").classList.toggle("visible", statsVisible);
  e.currentTarget.classList.toggle("on", statsVisible);
});

for (const btn of document.querySelectorAll("#left-tabs button")) {
  btn.addEventListener("click", () => {
    for (const b of document.querySelectorAll("#left-tabs button")) b.classList.toggle("on", b === btn);
    for (const page of document.querySelectorAll(".tab-page")) {
      page.classList.toggle("on", page.dataset.page === btn.dataset.tab);
    }
    if (btn.dataset.tab === "segmentation") segmentation.loadPreview();
    if (btn.dataset.tab === "interpretability") {
      segmentation.loadPreview();
      segmentation.renderInterpretability();
    }
  });
}

for (const section of document.querySelectorAll(".section")) {
  section.querySelector("header").addEventListener("click", () => section.classList.toggle("collapsed"));
}

refreshScenes();

// --------------------------------------------------------------- panel resize
{
  const root = document.documentElement;
  const VARS = { 'resizer-left': '--panel-w', 'resizer-right': '--controls-w' };
  const SIDES = { 'resizer-left': 1, 'resizer-right': -1 };

  for (const [id, cssVar] of Object.entries(VARS)) {
    const saved = localStorage.getItem('pcit-' + id);
    if (saved) root.style.setProperty(cssVar, saved + 'px');

    document.getElementById(id).addEventListener('mousedown', (e) => {
      e.preventDefault();
      const startX = e.clientX;
      const startVal = parseFloat(getComputedStyle(root).getPropertyValue(cssVar).trim());
      const sign = SIDES[id];
      const handle = e.currentTarget;

      handle.classList.add('dragging');
      document.body.style.cursor = 'col-resize';
      document.body.style.userSelect = 'none';

      const onMove = (ev) => {
        const val = Math.max(180, Math.min(640, startVal + sign * (ev.clientX - startX)));
        root.style.setProperty(cssVar, val + 'px');
      };
      const onUp = () => {
        handle.classList.remove('dragging');
        document.body.style.cursor = '';
        document.body.style.userSelect = '';
        const cur = parseFloat(getComputedStyle(root).getPropertyValue(cssVar).trim());
        localStorage.setItem('pcit-' + id, Math.round(cur));
        document.removeEventListener('mousemove', onMove);
        document.removeEventListener('mouseup', onUp);
      };
      document.addEventListener('mousemove', onMove);
      document.addEventListener('mouseup', onUp);
    });
  }
}
