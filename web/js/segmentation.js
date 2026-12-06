/**
 * Segmentation inference tab.
 *
 * Sends the open scene's points to an external service and folds the labels it
 * returns back into the scene as a `prediction` attribute, which then behaves
 * like any other categorical field: colour bands, a legend, per-class counts.
 *
 * The points never pass through the browser. The viewer only asks the server to
 * run the request, so the payload goes straight from the cached octree to the
 * service as one binary body.
 */
import { $, el, fmtInt, fmtBytes, fetchJson, toast, confirmDialog, encId } from "./util.js";
import { drawPointView, orbitable, rampCss } from "./pointview.js";

const ENDPOINT_KEY = "pcit.segmentation.endpoint";

/**
 * Chart colour. Validated against this panel's surface (#14181d) with the
 * dataviz palette validator: lightness band, chroma floor and contrast all pass.
 */
const SERIES = "#3987e5";

export function createSegmentation({
  getSceneInfo, reloadScene, onPrediction, onHoverStep, onHoverEnd, onPreload,
  onSelectAttribute, onPickObject, onCancelPick,
}) {
  const state = {
    preview: null, endpoint: "", running: false, excluded: new Set(),
    // Ceteris paribus: move one object along X, Y or Z and watch one
    // class's probability respond.
    cp: {
      instances: null, instanceId: null, classValue: null,
      axis: "z", ranges: {}, steps: 9,
      running: false, status: "", result: null, view: "chart",
    },
    // Saliency: one scalar per point, aggregated however the service sees fit.
    // The service's own catalogue of loadable models.
    models: { list: null, active: null, classNames: null, switching: false, error: null },
    sal: { running: false, status: "", method: "input_x_gradient" },
    // Activation maximisation: no scene, no object -- just a class.
    fv: { running: false, status: "", classValue: null, mode: "occupancy",
          side: 16, steps: 300, sparsity: 0.5,
          seeds: 10, add: 4, radius: 0.02, growPop: 12, growSteps: 400, jitter: 0, saturation: 12, shellJitter: 0.5,
          points: 8192, pruneRadius: 0.30, keepFloor: 0.05, pruneSteps: 600,
          sigma: 0.05, fraction: 0.05, population: 20, lr: 2.0, esSteps: 100,
          result: null, yaw: 0.6, pitch: 0.35,
          // Drawing only: changing these redraws, it never re-runs.
          dot: 2.5, threshold: 0.5 },
    // The ablation experiment: two class heatmaps, their difference, and the
    // object re-segmented without the points at the top of it.
    abl: {
      // Integrated gradients by default, not DeepLIFT. Measured on LitePT /
      // ScanNet with the ranking's own reverse as a control, removing 3000 of
      // 6331 points: gradients 1.6x, input x gradient 4.2x, DeepLIFT 0.9x,
      // integrated 5.5x. The single-backward form is no better than reversing
      // it. All four stay selectable.
      running: false, status: "", method: "integrated",
      classA: null, classB: null, remove: 200, result: null, yaw: 0.6, pitch: 0.35,
    },
  };

  try {
    state.endpoint = localStorage.getItem(ENDPOINT_KEY) ?? "";
  } catch { /* private browsing */ }

  const api = { state };

  // The endpoint field lives in the app bar, so it is wired once, not per render.
  const endpointInput = $("#endpoint-input");
  if (endpointInput) {
    endpointInput.value = state.endpoint;
    endpointInput.addEventListener("change", () => {
      state.endpoint = endpointInput.value.trim();
      try { localStorage.setItem(ENDPOINT_KEY, state.endpoint); } catch { /* ignore */ }
      // Marked as asking straight away; loadModels clears it either way.
      state.models = { list: null, active: null, classNames: null, switching: true, error: null };
      render();
      loadModels();
    });
  }

  // The default endpoint lives in config/app.json, not here, so the deployment
  // decides where the service is. A value the user typed is theirs and always
  // wins; this only fills an empty field, and re-renders if the tab is already
  // on screen by the time the config arrives.
  fetchJson("/api/config").then((cfg) => {
    if (!state.endpoint && cfg?.inference?.endpoint) {
      state.endpoint = cfg.inference.endpoint;
      if (endpointInput) endpointInput.value = state.endpoint;
      if ($("#segmentation-body")?.childElementCount) render();
    }
  }).catch(() => { /* the field is editable; a default is a convenience */ })
    // The model picker lives in the app bar, so ask for the catalogue up front.
    .finally(() => { if (state.models.list === null) loadModels(); });

  // ---------------------------------------------------------------- render
  function render() {
    renderModels();
    const host = $("#segmentation-body");
    if (!host) return;
    onHoverEnd?.();
    host.innerHTML = "";

    const info = getSceneInfo();
    if (!info) {
      host.appendChild(el("div", "empty-note",
        "Load a scene first. Its points are what gets sent for inference."));
      return;
    }


    // --- what will be sent ---
    const head = el("div", "seg-head");
    head.appendChild(el("span", null, "Payload"));
    const refresh = el("button", "btn small", "Refresh");
    refresh.addEventListener("click", () => loadPreview(true));
    head.appendChild(refresh);
    host.appendChild(head);

    if (!state.preview) {
      host.appendChild(el("div", "empty-note", "Working out what would be sent…"));
    } else {
      const p = state.preview;
      const included = p.arrays.filter((a) => !state.excluded.has(a.name));
      const bytes = included.reduce((n, a) => n + a.nbytes, 0);

      const summary = el("dl", "kv");
      for (const [k, v] of [
        ["points", fmtInt(p.numPoints)],
        ["arrays", String(included.length)],
        ["payload", fmtBytes(bytes)],
      ]) {
        summary.appendChild(el("dt", null, k));
        summary.appendChild(el("dd", null, v));
      }
      host.appendChild(summary);

      const list = el("div", "seg-arrays");
      for (const a of p.arrays) {
        const row = el("label", "seg-array");
        const box = el("input");
        box.type = "checkbox";
        box.checked = !state.excluded.has(a.name);
        const fixed = a.role === "coordinates" || a.role === "colour";
        box.disabled = fixed;
        box.addEventListener("change", () => {
          if (box.checked) state.excluded.delete(a.name); else state.excluded.add(a.name);
          render();
        });
        row.appendChild(box);

        const txt = el("div", "lib-txt");
        txt.appendChild(el("div", "lib-name", a.name));
        txt.appendChild(el("div", "lib-meta",
          `${a.dtype}  (${a.shape.join(", ")})  ·  ${fmtBytes(a.nbytes)}`));
        row.appendChild(txt);
        list.appendChild(row);
      }
      host.appendChild(list);

      // What the scene holds but is deliberately not sending. Saying so is the
      // point: a gap where `segment` used to be listed looks like a bug.
      if (p.withheld?.length) {
        const held = el("div", "seg-withheld");
        held.appendChild(el("div", "seg-withheld-head", "Not sent"));
        const chips = el("div", "fields");
        for (const w of p.withheld) chips.appendChild(el("span", "chip", w.name));
        held.appendChild(chips);
        held.appendChild(el("div", "lib-meta",
          "Only the observations go out: coordinates, colour and normals. A label is an " +
          "answer, not an input — a service that can see it can score without looking at " +
          "the geometry, and an interpretability result measured that way says nothing " +
          "about the model."));
        host.appendChild(held);
      }

      host.appendChild(el("div", "note",
        "Coordinates go as float32 (3, N) and colour as uint8 (3, N) — three contiguous " +
        "per-axis arrays, which is already a C-contiguous [3, N] numpy array. Each normal " +
        "axis goes as its own (N,) array. Nothing is transposed or interleaved."));
    }

    // --- run ---
    const run = el("button", "btn primary", "Run segmentation");
    run.style.marginTop = "12px";
    run.disabled = state.running || !state.preview;
    run.addEventListener("click", () => confirmAndRun());
    host.appendChild(run);

    // --- last result ---
    if (info.prediction) {
      const res = el("div", "seg-result");
      res.appendChild(el("div", "seg-head-plain", "Last result"));
      const dl = el("dl", "kv");
      for (const [k, v] of [
        ["classes", String(info.prediction.numClasses)],
        ["points", fmtInt(info.prediction.numPoints)],
        ["scores", info.prediction.hasScores ? "yes" : "no"],
        ["when", new Date(info.prediction.at).toLocaleTimeString()],
      ]) {
        dl.appendChild(el("dt", null, k));
        dl.appendChild(el("dd", null, v));
      }
      res.appendChild(dl);

      const total = info.prediction.classes.reduce((n, c) => n + c.count, 0) || 1;
      const legend = el("div", "legend");
      legend.style.marginTop = "8px";
      for (const c of info.prediction.classes) {
        const row = el("div", "legend-item");
        const attr = info.attributes.find((a) => a.name === "prediction");
        const colour = attr?.classes?.find((x) => x.value === c.value)?.color ?? [140, 140, 140];
        const sw = el("div", "sw");
        sw.style.background = `rgb(${colour[0]},${colour[1]},${colour[2]})`;
        row.appendChild(sw);
        row.appendChild(el("div", "nm", c.name));
        row.appendChild(el("div", "cnt", `${((100 * c.count) / total).toFixed(1)}%`));
        legend.appendChild(row);
      }
      res.appendChild(legend);

      const show = el("button", "btn small", "Colour by prediction");
      show.style.marginTop = "8px";
      show.addEventListener("click", () => onPrediction?.());
      res.appendChild(show);
      host.appendChild(res);
    }

    renderInterpretability();
  }
  api.render = render;

  function renderInterpretability() {
    const host = $("#interpretability-body");
    if (!host) return;
    host.innerHTML = "";
    const info = getSceneInfo();
    if (!info) {
      host.appendChild(el("div", "empty-note",
        "Load a scene first."));
      return;
    }
    renderCeteris(host);
  }
  api.renderInterpretability = renderInterpretability;

  // ------------------------------------------------- ceteris paribus panel
  const axisLabel = (axis) => axis.startsWith("r") ? `${axis.at(-1).toUpperCase()} rotation`
    : axis === "z" ? "Z height" : `${axis.toUpperCase()} position`;
  // Translations sweep metres, rotations degrees.
  const axisUnit = (axis) => (axis?.startsWith("r") ? "°" : "m");
  const sweepCoordinate = (step) => step.coordinate ?? step.height;

  function previewStep(result, step) {
    if (result.scene !== getSceneInfo()?.id) return;
    onHoverStep?.({
      instanceId: result.instanceId, translation: step.translation, height: step.height,
      rotation: step.rotation,
    });
  }

  function sweepRange(info, axis) {
    if (axis.startsWith("r")) return state.cp.ranges[axis] ??= { min: -180, max: 180 };
    const a = ["x", "y", "z"].indexOf(axis);
    return state.cp.ranges[axis] ??= {
      min: info?.tightBoundingBox?.min[a] ?? 0,
      max: info?.tightBoundingBox?.max[a] ?? 1,
    };
  }

  /**
   * Draws the sweep as a line chart.
   *
   * One measure against one continuous variable, so a line with markers is the
   * right form; a single series needs no legend because the title names it. The
   * grid and axes stay recessive, only the peak is labelled directly, and a
   * table view carries the same numbers for anyone the colour does not reach.
   */
  function drawChart(host, result) {
    const steps = result.steps;
    const label = axisLabel(result.axis ?? "z");
    const unit = axisUnit(result.axis);
    const W = Math.max(240, host.clientWidth || 292);
    const H = 190;
    const m = { top: 14, right: 12, bottom: 30, left: 40 };
    const iw = W - m.left - m.right;
    const ih = H - m.top - m.bottom;

    const xs = steps.map(sweepCoordinate);
    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const xSpan = (xMax - xMin) || 1;
    const px = (h) => m.left + ((h - xMin) / xSpan) * iw;
    const py = (v) => m.top + (1 - Math.max(0, Math.min(1, v))) * ih;

    const svg = (tag, attrs, text) => {
      const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
      if (text != null) n.textContent = text;
      return n;
    };

    const root = svg("svg", {
      viewBox: `0 0 ${W} ${H}`, width: "100%", height: String(H),
      class: "cp-chart", role: "img",
      "aria-label": `Mean probability of the selected class against object ${label}`,
    });

    // gridlines + y ticks
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      root.appendChild(svg("line", {
        x1: m.left, x2: m.left + iw, y1: py(v), y2: py(v),
        stroke: "var(--line-soft)", "stroke-width": 1,
      }));
      root.appendChild(svg("text", {
        x: m.left - 7, y: py(v) + 3.5, "text-anchor": "end",
        class: "cp-tick",
      }, v.toFixed(2)));
    }

    // x ticks: at most four, so they never collide in a narrow panel
    const tickCount = xMin === xMax ? 1 : Math.min(4, steps.length);
    for (let i = 0; i < tickCount; i++) {
      const h = xMin + (xSpan * i) / (tickCount - 1 || 1);
      root.appendChild(svg("text", {
        x: px(h), y: H - 10, "text-anchor": i === 0 ? "start" : (i === tickCount - 1 ? "end" : "middle"),
        class: "cp-tick",
      }, h.toFixed(1)));
    }
    root.appendChild(svg("text", {
      x: m.left + iw / 2, y: H - 0.5, "text-anchor": "middle", class: "cp-axis",
    }, `${label} (${unit})`));

    // baseline
    root.appendChild(svg("line", {
      x1: m.left, x2: m.left + iw, y1: py(0), y2: py(0),
      stroke: "var(--line)", "stroke-width": 1,
    }));

    // the series
    const d = steps.map((s, i) => `${i ? "L" : "M"}${px(sweepCoordinate(s)).toFixed(1)},${py(s.value).toFixed(1)}`).join("");
    root.appendChild(svg("path", {
      d, fill: "none", stroke: SERIES, "stroke-width": 2,
      "stroke-linejoin": "round", "stroke-linecap": "round",
    }));

    for (const s of steps) {
      // A surface ring keeps neighbouring markers apart where the line is steep.
      root.appendChild(svg("circle", {
        cx: px(sweepCoordinate(s)), cy: py(s.value), r: 4,
        fill: SERIES, stroke: "var(--bg-panel)", "stroke-width": 2,
      }));
    }

    // one direct label, on the peak
    const peak = steps.reduce((a, b) => (b.value > a.value ? b : a), steps[0]);
    root.appendChild(svg("text", {
      x: Math.min(px(sweepCoordinate(peak)) + 8, m.left + iw),
      y: Math.max(py(peak.value) - 8, m.top + 8),
      "text-anchor": px(sweepCoordinate(peak)) > m.left + iw * 0.7 ? "end" : "start",
      class: "cp-peak",
    }, peak.value.toFixed(3)));

    // hover: crosshair + tooltip
    const crosshair = svg("line", {
      y1: m.top, y2: m.top + ih, stroke: "var(--text-faint)",
      "stroke-width": 1, "stroke-dasharray": "3 3", opacity: 0,
    });
    root.appendChild(crosshair);
    const hit = svg("rect", {
      x: m.left, y: m.top, width: iw, height: ih, fill: "transparent",
    });
    root.appendChild(hit);

    const tip = el("div", "cp-tip");
    tip.style.display = "none";
    let hovered = null;

    hit.addEventListener("mousemove", (event) => {
      const box = root.getBoundingClientRect();
      const xPix = ((event.clientX - box.left) / box.width) * W;
      let best = steps[0], bestD = Infinity;
      for (const s of steps) {
        const dd = Math.abs(px(sweepCoordinate(s)) - xPix);
        if (dd < bestD) { bestD = dd; best = s; }
      }
      crosshair.setAttribute("x1", px(sweepCoordinate(best)));
      crosshair.setAttribute("x2", px(sweepCoordinate(best)));
      crosshair.setAttribute("opacity", 1);
      tip.style.display = "";
      tip.textContent = `${label}: ${sweepCoordinate(best).toFixed(2)} ${unit} · ${best.value.toFixed(3)}`;
      const tipWidth = tip.offsetWidth;
      tip.style.left = `${Math.max(0, Math.min((px(sweepCoordinate(best)) / W) * box.width - tipWidth / 2, box.width - tipWidth))}px`;
      tip.style.top = `${(py(best.value) / H) * box.height - 30}px`;

      // Show the object where it actually was when the model scored it.
      if (best !== hovered) {
        hovered = best;
        previewStep(result, best);
      }
    });
    hit.addEventListener("mouseleave", () => {
      crosshair.setAttribute("opacity", 0);
      tip.style.display = "none";
      hovered = null;
      onHoverEnd?.();
    });

    const wrap = el("div", "cp-chart-wrap");
    wrap.appendChild(root);
    wrap.appendChild(tip);
    host.appendChild(wrap);
  }

  function drawTable(host, result) {
    const table = el("table", "cp-table");
    const head = el("tr");
    head.appendChild(el("th", null, `${axisLabel(result.axis ?? "z")} (${axisUnit(result.axis)})`));
    head.appendChild(el("th", null, "mean probability"));
    table.appendChild(head);
    for (const s of result.steps) {
      const tr = el("tr");
      tr.tabIndex = 0;
      tr.appendChild(el("td", null, sweepCoordinate(s).toFixed(2)));
      tr.appendChild(el("td", null, s.value.toFixed(4)));
      tr.addEventListener("mouseenter", () => previewStep(result, s));
      tr.addEventListener("focus", () => previewStep(result, s));
      tr.addEventListener("blur", () => onHoverEnd?.());
      table.appendChild(tr);
    }
    table.addEventListener("mouseleave", () => onHoverEnd?.());
    host.appendChild(table);
  }

  /** The Interpretability section: pick an object, a class and a spatial axis. */
  function renderCeteris(host) {
    const info = getSceneInfo();
    const cp = state.cp;

    host.appendChild(el("div", "seg-head-plain", "Interpretability"));
    host.appendChild(el("div", "lib-meta",
      "Probe the model around one object. Both analyses below use this object " +
      "and class."));

    if (!cp.instances) {
      host.appendChild(el("div", "empty-note", "Looking for objects…"));
      return;
    }
    if (cp.instances.length === 0) {
      host.appendChild(el("div", "note",
        "This scene has no instance field, so individual objects cannot be isolated."));
      return;
    }

    // --- object ---
    const objCtl = el("div", "ctl");
    const objLabel = el("label");
    objLabel.appendChild(el("span", null, "Focus object"));
    objCtl.appendChild(objLabel);
    const objRow = el("div", "pick-row");
    const objSel = el("select");
    for (const inst of cp.instances) {
      const o = el("option", null,
        `${inst.class?.name ?? "object"} #${inst.id} · ${fmtInt(inst.points)} pts`);
      o.value = String(inst.id);
      if (inst.id === cp.instanceId) o.selected = true;
      objSel.appendChild(o);
    }
    objSel.addEventListener("change", () => { cp.instanceId = Number(objSel.value); });
    objRow.appendChild(objSel);

    // ...or just click the thing in the scene.
    const pick = el("button", `btn small pick-btn${cp.picking ? " on" : ""}`,
      cp.picking ? "Click an object…" : "◎ Pick");
    pick.title = cp.picking
      ? "Click an object in the viewport, or Esc to cancel"
      : "Choose the object by clicking it in the viewport";
    pick.addEventListener("click", () => {
      if (cp.picking) { cp.picking = false; onCancelPick?.(); render(); return; }
      cp.picking = true;
      render();
      onPickObject?.((entry) => {
        cp.picking = false;
        if (entry) {
          // A backdrop is not in the dropdown, but it is still a valid target.
          if (!cp.instances.some((i) => i.id === entry.id)) {
            cp.instances = [{
              id: entry.id, points: entry.points,
              class: { name: entry.className, color: entry.classColor },
            }, ...cp.instances];
          }
          cp.instanceId = entry.id;
        }
        render();
      });
    });
    objRow.appendChild(pick);
    objCtl.appendChild(objRow);
    host.appendChild(objCtl);

    // --- class ---
    const classes = classChoices(info);

    const clsCtl = el("div", "ctl");
    const clsLabel = el("label");
    clsLabel.appendChild(el("span", null, "Class to track"));
    clsCtl.appendChild(clsLabel);
    if (classes && classes.length) {
      const clsSel = el("select");
      for (const c of classes) {
        const o = el("option", null, c.name);
        o.value = String(c.value);
        if (c.value === cp.classValue) o.selected = true;
        clsSel.appendChild(o);
      }
      if (cp.classValue == null) cp.classValue = defaultClass(classes);
      clsSel.addEventListener("change", () => { cp.classValue = Number(clsSel.value); });
      clsCtl.appendChild(clsSel);
      // Before a run the names come from the scene's own labels. Usually that is
      // the same label space the service was handed via --class-names, but it is
      // the dataset's word for the id, not the model's, so say which it is.
      const src = classSource(info);
      clsCtl.appendChild(el("div", "lib-meta",
        src.kind === "model"
          ? `The ${classes.length} classes of the loaded model (${src.label}). `
            + "Switching model switches this list."
          : src.kind === "prediction"
            ? `The ${classes.length} classes the last prediction returned.`
            : `No service reachable, so these are this scene's own ${src.label ?? "class"} `
              + "labels — the model may use a different label space."));    } else {
      const num = el("input");
      num.type = "number"; num.step = "1"; num.min = "0";
      num.value = String(cp.classValue ?? 0);
      num.className = "text-input";
      num.addEventListener("change", () => { cp.classValue = Number(num.value); });
      clsCtl.appendChild(num);
      clsCtl.appendChild(el("div", "lib-meta",
        "This scene has no class names, so the class is its raw id. Run a " +
        "segmentation and the names come back with it."));
    }
    host.appendChild(clsCtl);

    // --- spatial axis and range ---
    const cpBlock = el("div", "seg-block");
    cpBlock.appendChild(el("div", "seg-head-plain", "Ceteris paribus"));
    cpBlock.appendChild(el("div", "lib-meta",
      "Move the object along X, Y or Z, or turn it about one of them, while " +
      "holding everything else in the scene fixed."));
    collapsible(cpBlock);
    host.appendChild(cpBlock);

    const axisCtl = el("div", "ctl");
    const axisTitle = el("label");
    axisTitle.appendChild(el("span", null, "Sweep axis"));
    axisCtl.appendChild(axisTitle);
    // Two rows: translations, then rotations about the same three axes.
    for (const row of [["x", "y", "z"], ["rx", "ry", "rz"]]) {
      const axes = el("div", "segmented");
      for (const axis of row) {
        const b = el("button", cp.axis === axis ? "on" : "", axisLabel(axis));
        b.setAttribute("aria-pressed", String(cp.axis === axis));
        b.disabled = cp.running;
        b.addEventListener("click", () => { cp.axis = axis; render(); });
        axes.appendChild(b);
      }
      axisCtl.appendChild(axes);
    }
    cpBlock.appendChild(axisCtl);
    cpBlock.appendChild(el("div", "lib-meta", cp.axis.startsWith("r")
      ? `Angle in degrees about ${cp.axis.at(-1).toUpperCase()}, through the object's `
        + "bounding-box centre; its normals turn with it. 0° is the object as scanned."
      : cp.axis === "z"
        ? "Absolute height of the object's base in metres; X and Y stay fixed."
        : `Absolute ${cp.axis.toUpperCase()} coordinate of the object's footprint centre in metres; `
          + `${cp.axis === "x" ? "Y" : "X"} and Z stay fixed.`));

    const range = sweepRange(info, cp.axis);
    const rangeCtl = el("div", "ctl");
    const rangeLabel = el("label");
    rangeLabel.appendChild(el("span", null, `${axisLabel(cp.axis)} sweep (${axisUnit(cp.axis)})`));
    rangeCtl.appendChild(rangeLabel);
    const row = el("div", "xyz cp-range");
    for (const [key, caption] of [["min", "from"], ["max", "to"], ["steps", "steps"]]) {
      const cell = el("label", "xyz-cell");
      cell.appendChild(el("span", null, caption));
      const input = el("input");
      input.type = "number";
      input.step = key === "steps" ? "1" : cp.axis.startsWith("r") ? "15" : "0.1";
      input.disabled = cp.running;
      if (key === "steps") { input.min = "2"; input.max = "256"; }
      input.value = String(key === "steps" ? cp.steps : range[key]);
      input.addEventListener("change", () => {
        const v = input.valueAsNumber;
        if (key === "steps") cp.steps = v; else range[key] = v;
      });
      cell.appendChild(input);
      row.appendChild(cell);
    }
    rangeCtl.appendChild(row);
    cpBlock.appendChild(rangeCtl);

    const run = el("button", "btn primary", "Run ceteris paribus");
    run.disabled = cp.running || state.running || state.sal.running;
    run.addEventListener("click", () => runCeteris());
    cpBlock.appendChild(run);

    if (cp.status) cpBlock.appendChild(el("div", "seg-status", cp.status));

    // --- result ---
    if (cp.result) {
      const r = cp.result;
      const name = classes?.find((c) => c.value === r.classValue)?.name
        ?? r.classNames?.[r.classValue] ?? `class ${r.classValue}`;

      const title = el("div", "cp-title");
      title.appendChild(el("div", "cp-title-main", `Mean P(${name}) vs ${axisLabel(r.axis ?? "z")}`));
      title.appendChild(el("div", "lib-meta",
        `object #${r.instanceId} · ${fmtInt(r.objectPoints)} points · ` +
        `one request, ${fmtBytes(r.requestBytes)} out / ${fmtBytes(r.responseBytes)} back`));
      cpBlock.appendChild(title);

      const toggle = el("div", "segmented");
      for (const [key, caption] of [["chart", "Chart"], ["table", "Table"]]) {
        const b = el("button", cp.view === key ? "on" : "", caption);
        b.addEventListener("click", () => { cp.view = key; render(); });
        toggle.appendChild(b);
      }
      cpBlock.appendChild(toggle);

      const plot = el("div", "cp-plot");
      cpBlock.appendChild(plot);
      if (cp.view === "chart") drawChart(plot, r); else drawTable(plot, r);
      // Fetch the object's cloud now so the first hover has nothing to wait for.
      onPreload?.({ instanceId: r.instanceId });
      cpBlock.appendChild(el("div", "lib-meta",
        "Hover a point to see the object at that step, drawn translucent in the scene."));
    }

    renderSaliency(host);
    renderAblation(host);
    renderFeatureViz(host);
  }

  const openBlocks = new Set();
  function collapsible(block) {
    const head = block.querySelector(".seg-head-plain");
    if (!head) return;
    // Keyed by title: every render() rebuilds the block, so open state must outlive the DOM.
    const key = head.textContent;
    head.prepend(el("span", "seg-caret", "▾"));
    block.classList.toggle("collapsed", !openBlocks.has(key));
    head.addEventListener("click", () => {
      if (block.classList.toggle("collapsed")) openBlocks.delete(key); else openBlocks.add(key);
    });
  }

  /**
   * Saliency: ask the service for one scalar per point about the focused object.
   * How that number is arrived at -- gradients, occlusion, attention, whatever --
   * and how it is aggregated is the service's business; the viewer just turns it
   * into a scalar field you can colour by.
   */
  function renderSaliency(host) {
    const info = getSceneInfo();
    const cp = state.cp;
    const sal = state.sal;

    const block = el("div", "seg-block");
    block.appendChild(el("div", "seg-head-plain", "Saliency"));
    block.appendChild(el("div", "lib-meta",
      "One scalar per point for the focused object. The service decides what it " +
      "measures and how it is aggregated; it arrives as a scalar field in Colour by."));
    collapsible(block);

    block.appendChild(methodSelect(sal.method, (m) => { sal.method = m; }));

    const run = el("button", "btn", "Compute saliency");
    run.style.marginTop = "8px";
    run.disabled = sal.running || cp.running || state.running || cp.instanceId == null;
    run.addEventListener("click", () => runSaliency());
    block.appendChild(run);

    if (sal.status) block.appendChild(el("div", "seg-status", sal.status));

    // Every run this scene carries, newest first. A different method, object or
    // class is a different measurement, so it gets its own scale to colour by
    // rather than replacing the last one; running the same combination again
    // replaces that one.
    const runs = info?.saliencyRuns ?? (info?.saliency ? [info.saliency] : []);
    if (runs.length) {
      const list = el("div", "sal-runs");
      const head = el("div", "sal-runs-head");
      head.appendChild(el("span", null,
        runs.length === 1 ? "1 saliency field" : `${runs.length} saliency fields`));
      // They accumulate on purpose, so there has to be a way to take them off
      // again -- each one is 8 bytes a point in the octree.
      const clearAll = el("button", "link-btn", "clear all");
      clearAll.title = "Remove every analysis field from this scene";
      clearAll.disabled = sal.running || cp.running || state.running || state.abl.running;
      clearAll.addEventListener("click", () => dropAttributes(null, runs.length));
      head.appendChild(clearAll);
      list.appendChild(head);
      for (const r of runs) {
        const row = el("div", "sal-run");
        const txt = el("div", "lib-txt");
        txt.appendChild(el("div", "sal-run-name",
          `${METHODS[r.method]?.split(" (")[0] ?? r.method ?? "saliency"}`
          + ` · ${r.className ?? (r.classValue == null ? "top class" : `class ${r.classValue}`)}`));
        txt.appendChild(el("div", "lib-meta",
          `object #${r.instanceId} · ${r.range?.[1] != null ? `max ${r.range[1].toFixed(3)}` : ""}`
          + ` · ${new Date(r.at).toLocaleTimeString()}`));
        row.appendChild(txt);
        const show = el("button", "chip-btn", "Colour by");
        show.title = r.label ?? r.attribute;
        show.addEventListener("click", () => onSelectAttribute?.(r.attribute ?? "saliency"));
        row.appendChild(show);

        const drop = el("button", "eye", "✕");
        drop.title = `Remove ${r.label ?? r.attribute} from the scene`;
        drop.disabled = sal.running || cp.running || state.running || state.abl.running;
        drop.addEventListener("click", () => dropAttributes([r.attribute], 1));
        row.appendChild(drop);
        list.appendChild(row);
      }
      block.appendChild(list);
    }
    host.appendChild(block);
  }

  /**
   * The ablation experiment.
   *
   * Attribute the object for two classes, subtract the maps, take away the
   * points that argue hardest for the first, and segment it again. The MNIST
   * version erases pixels from an 8 until the network reads a 3; the question
   * here is whether a sofa stops being a sofa once the sofa-ish points are
   * gone, and the answer is the pair of numbers under the third frame.
   */
  function renderAblation(host) {
    const info = getSceneInfo();
    const cp = state.cp;
    const abl = state.abl;
    const classes = classChoices(info);

    const block = el("div", "seg-block");
    block.appendChild(el("div", "seg-head-plain", "Ablation: A minus B"));
    block.appendChild(el("div", "lib-meta",
      "Two heatmaps for the focused object, their difference, and the object " +
      "re-segmented without the points at the top of it."));
    collapsible(block);

    if (!classes?.length) {
      block.appendChild(el("div", "lib-meta", "This scene has no class names yet."));
      host.appendChild(block);
      return;
    }
    if (abl.classA == null) abl.classA = defaultClass(classes);
    if (abl.classB == null) {
      abl.classB = (classes.find((c) => c.value >= 0 && c.value !== abl.classA) ?? classes[0]).value;
    }

    const classPicker = (label, current, onChange) => {
      const ctl = el("div", "ctl");
      const lab = el("label");
      lab.appendChild(el("span", null, label));
      ctl.appendChild(lab);
      const sel = el("select");
      for (const c of classes) {
        const o = el("option", null, c.name);
        o.value = String(c.value);
        if (c.value === current) o.selected = true;
        sel.appendChild(o);
      }
      sel.addEventListener("change", () => { onChange(Number(sel.value)); render(); });
      ctl.appendChild(sel);
      return ctl;
    };
    block.appendChild(classPicker("Class A — what it is now", abl.classA, (v) => { abl.classA = v; }));
    block.appendChild(classPicker("Class B — what it might become", abl.classB, (v) => { abl.classB = v; }));
    block.appendChild(methodSelect(abl.method, (m) => { abl.method = m; }));
    if (abl.method === "deeplift") {
      block.appendChild(el("div", "lib-meta",
        "Note: on LitePT/ScanNet this ranking scored 0.9× against its own " +
        "opposite — no better than reversing it. Integrated gradients scored 5.5×."));
    }

    const objectPoints = cp.instances?.find((i) => i.id === cp.instanceId)?.points ?? null;
    const removeCtl = el("div", "ctl");
    const removeLab = el("label");
    removeLab.appendChild(el("span", null, "Points to remove"));
    removeLab.appendChild(el("span", "val", String(abl.remove)));
    removeCtl.appendChild(removeLab);
    const removeIn = el("input");
    removeIn.type = "range";
    removeIn.min = "0";
    removeIn.max = String(Math.max(50, Math.min(objectPoints ?? 2000, 5000)));
    removeIn.step = "10";
    removeIn.value = String(abl.remove);
    removeIn.addEventListener("input", () => {
      abl.remove = Number(removeIn.value);
      removeLab.querySelector(".val").textContent = String(abl.remove);
    });
    removeCtl.appendChild(removeIn);
    if (objectPoints) {
      removeCtl.appendChild(el("div", "lib-meta",
        `The object has ${fmtInt(objectPoints)} points.`));
    }
    block.appendChild(removeCtl);

    const run = el("button", "btn", "Run ablation");
    run.style.marginTop = "8px";
    run.disabled = abl.running || state.running || cp.running || state.sal.running || cp.instanceId == null
      || abl.classA === abl.classB;
    run.addEventListener("click", () => runAblation());
    block.appendChild(run);
    if (abl.classA === abl.classB) {
      block.appendChild(el("div", "lib-meta", "Pick two different classes."));
    }
    if (abl.status) block.appendChild(el("div", "seg-status", abl.status));

    if (abl.result) block.appendChild(renderAblationResult(abl.result));
    host.appendChild(block);
  }

  function renderAblationResult(r) {
    const wrap = el("div", "abl-result");
    const nameOf = (v) => classChoices(getSceneInfo())?.find((c) => c.value === v)?.name ?? `class ${v}`;
    const a = nameOf(r.classA), b = nameOf(r.classB);
    const p = r.preview;

    // One scale across all three frames, so the panels are comparable rather
    // than three independently stretched ramps -- and a high quantile rather
    // than the maximum, because attribution is long-tailed: a handful of points
    // an order of magnitude above the rest would map everything else to the
    // neutral midpoint and the heatmap would read as empty. Points past the
    // quantile clamp to the pole.
    const magnitudes = [];
    for (const arr of [p.a, p.b, p.diff]) for (const v of arr) magnitudes.push(Math.abs(v));
    magnitudes.sort((x, y) => x - y);
    const scale = magnitudes[Math.floor(magnitudes.length * 0.98)] || magnitudes.at(-1) || 1;

    const frames = [
      { title: a, values: p.a, skip: null },
      { title: b, values: p.b, skip: null },
      { title: `${a} − ${b}`, note: `−${fmtInt(r.removedCount)}`, values: p.diff, skip: p.removed },
    ];
    const row = el("div", "abl-frames");
    const canvases = [];
    for (const f of frames) {
      const cell = el("div", "abl-frame");
      const cap = el("div", "abl-frame-title");
      cap.appendChild(el("span", null, f.title));
      if (f.note) cap.appendChild(el("span", "abl-frame-note", f.note));
      cell.appendChild(cap);
      const canvas = el("canvas");
      canvas.width = 240; canvas.height = 200;
      cell.appendChild(canvas);
      row.appendChild(cell);
      canvases.push({ canvas, f });
    }
    wrap.appendChild(row);

    const redraw = () => {
      for (const { canvas, f } of canvases) {
        drawPointView(canvas, {
          xyz: p.xyz, values: f.values, skip: f.skip,
          yaw: state.abl.yaw, pitch: state.abl.pitch, scale,
        });
      }
    };
    for (const { canvas } of canvases) {
      orbitable(canvas, () => ({ yaw: state.abl.yaw, pitch: state.abl.pitch }), (next) => {
        state.abl.yaw = next.yaw; state.abl.pitch = next.pitch;
        redraw();
      });
    }
    requestAnimationFrame(redraw);

    // The ramp is signed, so it needs its poles named -- "more red" means
    // nothing on its own.
    const legend = el("div", "abl-legend");
    legend.appendChild(el("span", "abl-legend-end", "argues against"));
    const bar = el("div", "abl-legend-bar");
    bar.style.background = rampCss();
    legend.appendChild(bar);
    legend.appendChild(el("span", "abl-legend-end", "argues for"));
    wrap.appendChild(legend);
    wrap.appendChild(el("div", "lib-meta",
      `Drag a frame to orbit all three. The third has its ${fmtInt(r.removedCount)} ` +
      `highest-difference points taken away. Ramp saturates at ±${scale.toPrecision(2)} ` +
      `(98th percentile); ${fmtInt(p.count)} of ${fmtInt(r.objectPoints)} points drawn.`));

    // The actual answer: did it change its mind?
    const table = el("table", "abl-table");
    const head = el("tr");
    for (const h of ["", a, b, "majority"]) head.appendChild(el("th", null, h));
    table.appendChild(head);
    for (const [label, snap] of [["before", r.before], ["after", r.after]]) {
      if (!snap) continue;
      const tr = el("tr");
      tr.appendChild(el("td", "abl-when", label));
      for (const v of [r.classA, r.classB]) {
        tr.appendChild(el("td", null, (snap.per_class?.[v] ?? 0).toFixed(3)));
      }
      tr.appendChild(el("td", null, nameOf(snap.label)));
      table.appendChild(tr);
    }
    wrap.appendChild(table);

    if (r.before && r.after) {
      const flipped = r.before.label !== r.after.label;
      wrap.appendChild(el("div", flipped ? "abl-verdict flipped" : "abl-verdict",
        flipped
          ? `Removing ${fmtInt(r.removedCount)} points turned ${nameOf(r.before.label)} into ${nameOf(r.after.label)}.`
          : `Still ${nameOf(r.after.label)} after removing ${fmtInt(r.removedCount)} points.`));
    }
    return wrap;
  }

  /**
   * Feature visualisation: what the model wants a class to look like.
   *
   * Unlike everything else in this tab there is no scene and no object -- the
   * service starts from noise and optimises a cloud to maximise one logit.
   */
  /**
   * The ways of building a maximal cloud, and what each one is worth.
   *
   * Only the first two get anywhere; the rest are kept because the comparison
   * is the point, and because a method that fails tells you what the model
   * actually reads. Numbers are mean `chair` logit on LitePT/ScanNet, against a
   * real ScanNet chair at +4.8 to +5.8.
   */
  const FV_MODES = {
    occupancy: "occupancy on a lattice (gradient)",
    grow: "grow from seeds (no gradient)",
    plane: "grow on a surface (no gradient)",
    shell: "grow a hollow shell (no gradient)",
    prune: "carve a dense cube (no gradient)",
    search: "hill climb on positions (no gradient)",
    es: "evolution strategy (no gradient)",
  };

  const FV_NOTES = {
    occupancy:
      "Points sit one per voxel of a fixed cube; a learnable occupancy and their colours "
      + "are optimised by gradient. Positions never move — the backbone reads them only "
      + "through an integer voxel index. Reaches about +3.1.",
    grow:
      "Starts from a few points and adds neighbours of what is already there, keeping an "
      + "addition when it raises the logit. Locality is the whole trick: proposing points "
      + "anywhere instead ends at −6.8 against +3.0 here. Population > 1 makes it a "
      + "(1, λ) evolution strategy: that many different sets of new points per round, best "
      + "one kept. Seeds start in one cluster, so the cloud grows as a single body. "
      + "Reaches +4.9, which is a real ScanNet chair.",
    plane:
      "The same growth, but each individual carries a candidate surface normal and "
      + "proposes its points in that plane, letting only a little of the direction out of "
      + "it. The winner's normal passes to the next round, tilted. Plain growth draws "
      + "directions over the whole sphere, so it builds blobs and never flat surfaces; "
      + "this makes a plane reachable. Raise the out-of-plane share to go back to a solid.",
    shell:
      "The same, with the plane made local — which is what a scanned object is. A real "
      + "ScanNet chair at the model's 0.02 m has 12.5 neighbours within two voxels, what a "
      + "flat surface on that grid gives; a grown blob has 6.9, half-empty and "
      + "three-dimensional. So points are added only at the frontier, in their parent's own "
      + "tangent plane, one spacing away, and thrown away where the neighbourhood is already "
      + "full. The parent's normal goes into the point's normal feature, so geometry and "
      + "features agree for once. Keep some out-of-plane share: at 0 the tangent plane is "
      + "self-reinforcing, the sheet can never fold, and a perfectly flat patch is a wall "
      + "(−1.7). At 0.5 it reaches the real chair's neighbour count — but by then it is as "
      + "thick as a blob, and the logit is plain growth again.",
    prune:
      "Carves neighbourhoods out of the boundary of a dense noise cube. Works only once "
      + "most of the cube is gone, and tops out around −0.6: deleting cannot fix a local "
      + "neighbourhood, only remove it.",
    search:
      "A (1+1) hill climb jittering positions and colours. Stalls near −4.8: a few thousand "
      + "forward passes is nothing against ~37k free parameters.",
    es:
      "Antithetic NES over positions and colours. Never improved at this budget — the step "
      + "either falls below one voxel and changes nothing, or blows the cloud apart.",
  };

  const FV_SLIDERS = {
    // Side, not a point count: the lattice is side³, and asking for a count only
    // to round it to the nearest cube was a way to be surprised.
    occupancy: [["side", "Lattice side", 8, 64, 2],
                ["steps", "Optimiser steps", 50, 1500, 50],
                // Without pressure to switch voxels off, every occupancy
                // saturates at 1 and the "shape" is the whole cube.
                ["sparsity", "Sparsity", 0, 3, 0.1]],
    grow: [["seeds", "Seed points", 2, 64, 1],
           ["add", "Added per round", 1, 16, 1],
           ["radius", "Minimum spacing (m)", 0.005, 0.2, 0.005],
           ["growPop", "Population", 1, 32, 1],
           ["growSteps", "Rounds", 100, 3000, 100]],
    plane: [["seeds", "Seed points", 2, 64, 1],
            ["add", "Added per round", 1, 16, 1],
            ["radius", "Minimum spacing (m)", 0.005, 0.2, 0.005],
            ["growPop", "Population", 1, 32, 1],
            ["jitter", "Out-of-plane share", 0, 1, 0.05],
            ["growSteps", "Rounds", 100, 3000, 100]],
    shell: [["seeds", "Seed points", 2, 64, 1],
            ["add", "Added per round", 1, 16, 1],
            ["radius", "Minimum spacing (m)", 0.005, 0.2, 0.005],
            ["growPop", "Population", 1, 32, 1],
            ["saturation", "Neighbours when full", 4, 24, 1],
            ["shellJitter", "Out-of-plane share", 0, 1, 0.05],
            ["growSteps", "Rounds", 100, 3000, 100]],
    prune: [["points", "Starting points", 2048, 32768, 1024],
            ["pruneRadius", "Bite radius (m)", 0.05, 0.5, 0.01],
            ["keepFloor", "Keep at least", 0.01, 0.5, 0.01],
            ["pruneSteps", "Rounds", 100, 2000, 100]],
    search: [["points", "Points", 1024, 16384, 1024],
             ["steps", "Rounds", 100, 2000, 100],
             ["sigma", "Jitter (m)", 0.01, 0.3, 0.01],
             ["fraction", "Fraction moved", 0.01, 1, 0.01]],
    es: [["points", "Points", 1024, 16384, 1024],
         ["esSteps", "Rounds", 50, 500, 50],
         ["sigma", "Probe sigma (m)", 0.01, 0.3, 0.01],
         ["population", "Population", 4, 64, 2],
         ["lr", "Step", 0.1, 20, 0.1]],
  };

  /** What each mode sends; the service defaults the rest. */
  function fvPayload(fv) {
    const base = { classValue: fv.classValue, mode: fv.mode };
    if (fv.mode === "grow" || fv.mode === "plane" || fv.mode === "shell") {
      return { ...base, seeds: fv.seeds, add: fv.add, radius: fv.radius,
               population: fv.growPop, saturation: fv.saturation, steps: fv.growSteps,
               jitter: fv.mode === "shell" ? fv.shellJitter : fv.jitter };
    }
    if (fv.mode === "prune") {
      return { ...base, points: fv.points, radius: fv.pruneRadius,
               keepFloor: fv.keepFloor, steps: fv.pruneSteps };
    }
    if (fv.mode === "search") {
      return { ...base, points: fv.points, steps: fv.steps,
               sigma: fv.sigma, fraction: fv.fraction };
    }
    if (fv.mode === "es") {
      return { ...base, points: fv.points, steps: fv.esSteps,
               sigma: fv.sigma, population: fv.population, lr: fv.lr };
    }
    return { ...base, points: fv.side ** 3, steps: fv.steps, sparsity: fv.sparsity };
  }

  function renderFeatureViz(host) {
    const fv = state.fv;
    const classes = classChoices(getSceneInfo());

    const block = el("div", "seg-block");
    block.appendChild(el("div", "seg-head-plain", "Feature visualisation"));
    block.appendChild(el("div", "lib-meta",
      "Build a cloud that maximises one class's logit. Nothing from the scene is used."));

    if (!classes?.length) {
      block.appendChild(el("div", "lib-meta", "No class names yet — load a model or a scene."));
      host.appendChild(block);
      return;
    }
    if (fv.classValue == null) fv.classValue = defaultClass(classes);

    const ctl = el("div", "ctl");
    const lab = el("label");
    lab.appendChild(el("span", null, "Class to maximise"));
    ctl.appendChild(lab);
    const sel = el("select");
    for (const c of classes) {
      const o = el("option", null, c.name);
      o.value = String(c.value);
      if (c.value === fv.classValue) o.selected = true;
      sel.appendChild(o);
    }
    sel.addEventListener("change", () => { fv.classValue = Number(sel.value); });
    ctl.appendChild(sel);
    block.appendChild(ctl);

    const modeCtl = el("div", "ctl");
    const modeLab = el("label");
    modeLab.appendChild(el("span", null, "Method"));
    modeCtl.appendChild(modeLab);
    const modeSel = el("select");
    for (const [key, text] of Object.entries(FV_MODES)) {
      const o = el("option", null, text);
      o.value = key;
      if (key === fv.mode) o.selected = true;
      modeSel.appendChild(o);
    }
    modeSel.addEventListener("change", () => { fv.mode = modeSel.value; render(); });
    modeCtl.appendChild(modeSel);
    modeCtl.appendChild(el("div", "lib-meta", FV_NOTES[fv.mode]));
    block.appendChild(modeCtl);

    for (const [key, label, min, max, step] of FV_SLIDERS[fv.mode]) {
      const c = el("div", "ctl");
      const l = el("label");
      l.appendChild(el("span", null, label));
      l.appendChild(el("span", "val", String(fv[key])));
      c.appendChild(l);
      const input = el("input");
      input.type = "range";
      input.min = String(min); input.max = String(max); input.step = String(step);
      input.value = String(fv[key]);
      input.addEventListener("input", () => {
        fv[key] = Number(input.value);
        l.querySelector(".val").textContent = key === "side"
          ? `${fv.side}³ = ${fmtInt(fv.side ** 3)}` : String(fv[key]);
      });
      c.appendChild(input);
      if (key === "side") l.querySelector(".val").textContent = `${fv.side}³ = ${fmtInt(fv.side ** 3)}`;
      block.appendChild(c);
    }

    const run = el("button", "btn", "Visualise");
    run.style.marginTop = "8px";
    run.disabled = fv.running || state.running || state.cp.running
      || state.sal.running || state.abl.running;
    run.addEventListener("click", () => runFeatureViz());
    block.appendChild(run);
    if (fv.status) block.appendChild(el("div", "seg-status", fv.status));

    if (fv.result) {
      const r = fv.result;
      const name = classes.find((c) => c.value === r.classValue)?.name ?? `class ${r.classValue}`;
      // Only the lattice mode has voxels and a spacing to report.
      const lattice = r.mode === "occupancy" || !r.mode;
      const wrap = el("div", "abl-result");
      const cap = el("div", "abl-frame-title");
      cap.appendChild(el("span", null, `maximal ${name}`));
      cap.appendChild(el("span", "abl-frame-note",
        `${fmtInt(r.occupied)} ${lattice ? "voxels" : "points"}`));
      wrap.appendChild(cap);

      const canvas = el("canvas");
      canvas.width = 300; canvas.height = 240;
      canvas.style.width = "100%";
      wrap.appendChild(canvas);
      const occ = r.cloud.occupancy ?? [];
      const shown = () => occ.filter((v) => v > fv.threshold).length;
      const redraw = () => drawPointView(canvas, {
        xyz: r.cloud.xyz, values: null, rgb: r.cloud.rgb,
        skip: occ.map((v) => (v > fv.threshold ? 0 : 1)),
        yaw: fv.yaw, pitch: fv.pitch, size: fv.dot,
      });
      orbitable(canvas, () => ({ yaw: fv.yaw, pitch: fv.pitch }), (next) => {
        fv.yaw = next.yaw; fv.pitch = next.pitch; redraw();
      });
      requestAnimationFrame(redraw);

      // Drawing knobs: both only redraw, so they are free to move.
      const caption = el("div", "lib-meta");
      const recount = () => {
        caption.textContent = `Logit ${r.start?.toFixed(2)} → ${r.end?.toFixed(2)}. `
          + (lattice
              ? `${fmtInt(shown())} of ${fmtInt(r.points)} voxels shown on a ${r.side}³ `
                + `lattice at ${r.spacing?.toFixed(3)} m. `
              : `${fmtInt(shown())} points. `)
          + (r.dims
              ? `Size ${r.dims.map((v) => v.toFixed(2)).join(" × ")} m`
                + (r.minSpacing ? `, spaced ${r.minSpacing} m apart. ` : ". ")
              : "")
          + "Drag to orbit.";
      };
      recount();
      wrap.appendChild(caption);

      // The cut only means something where occupancy is a continuous quantity;
      // the search modes hand back a cloud that simply is what it is.
      const cuttable = lattice || r.mode === "prune";
      for (const [key, label, min, max, step, fmt] of [
        ...(cuttable ? [["threshold", "Occupancy cut", 0, 1, 0.02, (v) => v.toFixed(2)]] : []),
        ["dot", "Point size", 1, 8, 0.5, (v) => `${v} px`],
      ]) {
        const c = el("div", "ctl");
        const l = el("label");
        l.appendChild(el("span", null, label));
        l.appendChild(el("span", "val", fmt(fv[key])));
        c.appendChild(l);
        const input = el("input");
        input.type = "range";
        input.min = String(min); input.max = String(max); input.step = String(step);
        input.value = String(fv[key]);
        input.addEventListener("input", () => {
          fv[key] = Number(input.value);
          l.querySelector(".val").textContent = fmt(fv[key]);
          recount();
          redraw();
        });
        c.appendChild(input);
        wrap.appendChild(c);
      }
      if (lattice && r.occupied === r.points) {
        wrap.appendChild(el("div", "abl-verdict",
          "Every voxel stayed on at the default cut, so the shape is just the cube — "
          + "raise Sparsity and run again, or move the cut."));
      } else if (lattice && r.occupied === 0) {
        wrap.appendChild(el("div", "abl-verdict",
          "Every voxel was switched off — lower Sparsity."));
      }
      block.appendChild(wrap);
    }
    host.appendChild(block);
    collapsible(block);
  }

  async function runFeatureViz() {
    const fv = state.fv;
    if (!/^https?:\/\//i.test(state.endpoint)) { toast("Set an http(s) endpoint first", true); return; }
    onHoverEnd?.();
    fv.running = true;
    fv.status = "Starting…";
    render();
    try {
      const { jobId } = await fetchJson("/api/inference/featureviz", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          endpoint: state.endpoint, ...fvPayload(fv),
        }),
      });
      const result = await new Promise((resolve, reject) => {
        const es = new EventSource(`/api/jobs/${jobId}/events`);
        es.onmessage = (event) => {
          const msg = JSON.parse(event.data);
          fv.status = msg.message ?? "Working…";
          const box = [...document.querySelectorAll("#segmentation-body .seg-status")].pop();
          if (box) box.textContent = fv.status;
          if (msg.state === "done") { es.close(); resolve(msg.scene); }
          else if (msg.state === "error") { es.close(); reject(new Error(msg.error)); }
        };
        es.onerror = () => { es.close(); reject(new Error("lost contact with the job")); };
      });
      fv.running = false;
      fv.status = "";
      fv.result = result;
      render();
    } catch (err) {
      fv.running = false;
      fv.status = "";
      toast(`Feature visualisation failed: ${err.message}`, true);
      render();
    }
  }

  async function runAblation() {
    const info = getSceneInfo();
    const cp = state.cp;
    const abl = state.abl;
    if (!info) return;
    if (!/^https?:\/\//i.test(state.endpoint)) { toast("Set an http(s) endpoint first", true); return; }
    if (cp.instanceId == null) { toast("Pick an object first", true); return; }

    onHoverEnd?.();
    abl.running = true;
    abl.status = "Starting…";
    render();
    try {
      const { jobId } = await fetchJson(`/api/scenes/${encId(info.id)}/ablation`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          endpoint: state.endpoint,
          instanceId: cp.instanceId,
          classA: abl.classA,
          classB: abl.classB,
          remove: abl.remove,
          method: abl.method,
        }),
      });

      const result = await new Promise((resolve, reject) => {
        const es = new EventSource(`/api/jobs/${jobId}/events`);
        es.onmessage = (event) => {
          const msg = JSON.parse(event.data);
          abl.status = msg.message ?? "Working…";
          const box = [...document.querySelectorAll("#segmentation-body .seg-status")].pop();
          if (box) box.textContent = abl.status;
          if (msg.state === "done") { es.close(); resolve(msg.scene); }
          else if (msg.state === "error") { es.close(); reject(new Error(msg.error)); }
        };
        es.onerror = () => { es.close(); reject(new Error("lost contact with the ablation job")); };
      });

      abl.running = false;
      abl.status = "";
      abl.result = result;
      render();
    } catch (err) {
      abl.running = false;
      abl.status = "";
      toast(`Ablation failed: ${err.message}`, true);
      render();
    }
  }

  /**
   * Takes analysis fields back off the scene.
   *
   * @param names  which attributes, or null for every analysis field
   */
  async function dropAttributes(names, count) {
    const info = getSceneInfo();
    if (!info) return;
    const what = names
      ? "this saliency field"
      : `all ${count} analysis field${count === 1 ? "" : "s"}`;
    const ok = await confirmDialog({
      title: names ? "Remove this field" : "Remove the analysis fields",
      bodyNode: el("p", "modal-lead",
        `${names ? "It" : "They"} will be taken off ${info.name} and the octree rebuilt ` +
        `without ${names ? "it" : "them"}. The analysis itself is not re-run; nothing else ` +
        "about the scene changes."),
      note: `Removing ${what}. Running the analysis again puts it back.`,
      confirmText: "Remove",
      danger: true,
    });
    if (!ok) return;

    state.sal.status = "Removing…";
    render();
    try {
      const { jobId } = await fetchJson(`/api/scenes/${encId(info.id)}/attributes`, {
        method: "DELETE",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(names ? { names } : {}),
      });
      const scene = await new Promise((resolve, reject) => {
        const es = new EventSource(`/api/jobs/${jobId}/events`);
        es.onmessage = (event) => {
          const msg = JSON.parse(event.data);
          state.sal.status = msg.message ?? "Working…";
          if (msg.state === "done") { es.close(); resolve(msg.scene); }
          else if (msg.state === "error") { es.close(); reject(new Error(msg.error)); }
        };
        es.onerror = () => { es.close(); reject(new Error("lost contact with the job")); };
      });
      state.sal.status = "";
      const gone = scene.removedAttributes?.length ?? 0;
      toast(gone ? `Removed ${gone} field${gone === 1 ? "" : "s"}` : "Nothing to remove");
      if (reloadScene) await reloadScene(scene);
      render();
    } catch (err) {
      state.sal.status = "";
      toast(`Could not remove: ${err.message}`, true);
      render();
    }
  }

  async function runSaliency() {
    const info = getSceneInfo();
    const cp = state.cp;
    const sal = state.sal;
    if (!info) return;
    if (!/^https?:\/\//i.test(state.endpoint)) { toast("Set an http(s) endpoint first", true); return; }
    if (cp.instanceId == null) { toast("Pick an object first", true); return; }

    onHoverEnd?.();
    sal.running = true;
    sal.status = "Starting…";
    render();
    try {
      const { jobId } = await fetchJson(`/api/scenes/${encId(info.id)}/saliency`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          endpoint: state.endpoint,
          instanceId: cp.instanceId,
          classValue: cp.classValue,
          method: sal.method,
        }),
      });

      const scene = await new Promise((resolve, reject) => {
        const es = new EventSource(`/api/jobs/${jobId}/events`);
        es.onmessage = (event) => {
          const msg = JSON.parse(event.data);
          sal.status = msg.message ?? "Working…";
          const box = [...document.querySelectorAll("#segmentation-body .seg-status")].pop();
          if (box) box.textContent = sal.status;
          if (msg.state === "done") { es.close(); resolve(msg.scene); }
          else if (msg.state === "error") { es.close(); reject(new Error(msg.error)); }
        };
        es.onerror = () => { es.close(); reject(new Error("lost contact with the saliency job")); };
      });

      sal.running = false;
      sal.status = "";
      const added = scene.saliency?.attribute ?? "saliency";
      toast(`${METHODS[sal.method]?.split(" (")[0] ?? sal.method} saliency ready for object #${cp.instanceId}`);
      if (reloadScene) await reloadScene(scene);
      onSelectAttribute?.(added);
      await loadPreview(true);
    } catch (err) {
      sal.running = false;
      sal.status = "";
      toast(`Saliency failed: ${err.message}`, true);
      render();
    }
  }

  /**
   * Which model the service has loaded, and the others it offers.
   *
   * A model's class names come with it -- the head's width is intrinsic, but
   * what index 4 *means* is not in the checkpoint -- so switching here changes
   * the legend, the class pickers and the payload's meaning all at once.
   */
  function renderModels() {
    const host = $("#model-bar");
    if (!host) return;
    host.innerHTML = "";
    const m = state.models;
    if (!/^https?:\/\//i.test(state.endpoint)) return;   // nothing to ask

    host.appendChild(el("span", "bar-label", "Model"));

    // A note in place of the picker, with the full reason on hover.
    const note = (text, title) => {
      const n = el("span", "model-bar-note", text);
      n.title = title ?? text;
      host.appendChild(n);
    };
    if (m.list === null) {
      note(m.switching ? "asking the service…" : "not asked yet");
    } else if (m.error) {
      note("service unreachable", `Could not reach the service: ${m.error} — start it and hit re-scan.`);
    } else if (!m.list.length) {
      note("no catalogue", "This service was started without a model catalogue, so the "
        + "model cannot be switched from here.");
    } else {
      const sel = el("select");
      sel.disabled = m.switching || state.running || state.cp.running
        || state.sal.running || state.abl.running || state.fv.running;
      for (const entry of m.list) {
        // Only say "untrained" when the name has not already said it.
        const bare = !entry.weighted && !/untrained|random/i.test(entry.name);
        const o = el("option", null, entry.name + (bare ? " (untrained)" : ""));
        o.value = entry.id;
        o.selected = entry.id === m.active;
        sel.appendChild(o);
      }
      const chosen = m.list.find((e) => e.id === m.active);
      sel.title = (chosen?.description ? `${chosen.description} ` : "")
        + (m.numClasses ? `${m.numClasses} classes; they travel with the model, so switching `
           + "it switches the class pickers too." : "");
      sel.addEventListener("change", () => switchModel(sel.value));
      host.appendChild(sel);
    }

    // The catalogue is fetched once at startup, which is the wrong moment if
    // the service was not up yet -- and it is re-read by the service on every
    // request, so re-asking also picks up an edited models.json.
    const again = el("button", "link-btn", m.switching ? "loading…" : "re-scan");
    again.title = "Ask the service again for the models it can load";
    again.disabled = m.switching;
    again.addEventListener("click", () => {
      state.models = { ...state.models, error: null, switching: true };
      render();
      loadModels();
    });
    host.appendChild(again);
  }

  async function loadModels() {
    if (!/^https?:\/\//i.test(state.endpoint)) return;
    try {
      const doc = await fetchJson(
        `/api/inference/models?endpoint=${encodeURIComponent(state.endpoint)}`);
      state.models = {
        list: doc.models ?? [], active: doc.active ?? null,
        numClasses: doc.num_classes ?? null, classNames: modelClassList(doc),
        switching: false, error: null,
      };
    } catch (err) {
      state.models = { list: [], active: null, classNames: null, switching: false, error: err.message };
    }
    render();
  }

  async function switchModel(id) {
    state.models.switching = true;
    render();
    try {
      const doc = await fetchJson("/api/inference/models", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ endpoint: state.endpoint, model: id }),
      });
      state.models = {
        list: state.models.list, active: doc.model ?? id,
        numClasses: doc.num_classes ?? null, classNames: modelClassList(doc),
        switching: false, error: null,
      };
      for (const entry of state.models.list) entry.active = entry.id === state.models.active;
      toast(`Now serving ${doc.model} · ${doc.num_classes} classes`);
      // A different label space means the payload preview and the class pickers
      // are about something else now.
      state.cp.classValue = null;
      state.abl.classA = null;
      state.abl.classB = null;
      await loadPreview(true);
    } catch (err) {
      state.models.switching = false;
      toast(`Could not switch model: ${err.message}`, true);
      render();
    }
  }

  /**
   * How an attribution is formed. The maths lives in the service; this only
   * names which of its methods to ask for.
   */
  const METHODS = {
    gradient: "gradients (∂score/∂input)",
    input_x_gradient: "input × gradient",
    deeplift: "DeepLIFT (vs a noise baseline)",
    integrated: "integrated gradients (vs a noise baseline)",
  };

  function methodSelect(current, onChange) {
    const ctl = el("div", "ctl");
    const label = el("label");
    label.appendChild(el("span", null, "Method"));
    ctl.appendChild(label);
    const sel = el("select");
    for (const [key, text] of Object.entries(METHODS)) {
      const o = el("option", null, text);
      o.value = key;
      if (key === current) o.selected = true;
      sel.appendChild(o);
    }
    sel.addEventListener("change", () => { onChange(sel.value); render(); });
    ctl.appendChild(sel);
    ctl.appendChild(el("div", "lib-meta",
      "The baseline is a noise cloud of the same point count, built inside the " +
      "service from the scene's own statistics — it never crosses the network."));
    return ctl;
  }

  /**
   * The classes a sweep or a saliency map can be about, named.
   *
   * After a run, the prediction's own table: it knows exactly which ids came
   * back. Before one, the scene's semantic field -- the dataset names those ids
   * in its `classes.json`, and that is the same file the service is handed via
   * `--class-names`, so the two agree. Either way the user picks a name rather
   * than guessing a number.
   */
  /**
   * Which class to start on. The ignore class sorts first by value (-1) and is
   * never what anyone wants to track, so skip it.
   */
  const defaultClass = (classes) =>
    (classes?.find((c) => c.value >= 0) ?? classes?.[0])?.value ?? 0;

  function classChoices(info) {
    // The loaded model's own label space, first. Everything these pickers feed
    // -- the sweep's target, the ablation's A and B, the saliency target --
    // names a column of the model's output, and only the model says what its
    // columns mean. A scene's own labels describe its ground truth, which is a
    // different thing and may be a different label space entirely: serve an
    // S3DIS model while a ScanNet room is open and the scene's names would put
    // "chair" on the column the model uses for "column".
    if (state.models.classNames?.length) return state.models.classNames;

    const predicted = info?.prediction?.classes;
    if (predicted?.length) return predicted;
    // No service to ask: fall back to the dataset's whole label space, so a
    // class the room does not contain is still selectable -- "does it become a
    // lamp when I raise it" is a fair question in a scene with no lamp.
    return info?.classification?.labelSpace ?? info?.classification?.classes ?? null;
  }

  /** Where the names in the class pickers came from, so the panel can say. */
  function classSource(info) {
    if (state.models.classNames?.length) {
      return { kind: "model", label: state.models.active ?? "the loaded model" };
    }
    if (info?.prediction?.classes?.length) return { kind: "prediction" };
    if (info?.classification?.labelSpace) {
      return { kind: "dataset", label: info.classification.source };
    }
    return { kind: "scene", label: info?.classification?.source };
  }

  /** The service's `class_names` map, as the [{value, name}] the pickers want. */
  function modelClassList(doc) {
    const names = doc?.class_names;
    if (!names) return null;
    const entries = Array.isArray(names)
      ? names.map((name, value) => ({ value, name }))
      : Object.entries(names).map(([value, name]) => ({ value: Number(value), name: String(name) }));
    return entries.filter((c) => Number.isFinite(c.value)).sort((a, b) => a.value - b.value);
  }

  async function loadInstances() {
    const info = getSceneInfo();
    const cp = state.cp;
    if (!info) { cp.instances = null; return; }
    try {
      const lib = await fetchJson(`/api/scenes/${encId(info.id)}/instances`);
      cp.instances = (lib.instances ?? [])
        .filter((i) => !i.background)
        .sort((a, b) => b.points - a.points);
    } catch {
      cp.instances = [];
    }
    if (cp.instanceId == null && cp.instances.length) cp.instanceId = cp.instances[0].id;
    if (cp.classValue == null) cp.classValue = defaultClass(classChoices(info));
  }

  async function runCeteris() {
    const info = getSceneInfo();
    const cp = state.cp;
    if (!info) return;
    onHoverEnd?.();
    if (!/^https?:\/\//i.test(state.endpoint)) { toast("Set an http(s) endpoint first", true); return; }
    if (cp.instanceId == null) { toast("Pick an object first", true); return; }
    const range = sweepRange(info, cp.axis);
    if (![range.min, range.max].every(Number.isFinite) || !Number.isInteger(cp.steps)
        || cp.steps < 2 || cp.steps > 256) {
      toast("Enter finite coordinates and an integer from 2 to 256 steps", true);
      return;
    }

    cp.running = true;
    cp.status = "Starting…";
    render();
    try {
      const { jobId } = await fetchJson(`/api/scenes/${encId(info.id)}/ceteris`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          endpoint: state.endpoint,
          instanceId: cp.instanceId,
          classValue: cp.classValue,
          axis: cp.axis,
          range: { ...range, steps: cp.steps },
        }),
      });

      const result = await new Promise((resolve, reject) => {
        const es = new EventSource(`/api/jobs/${jobId}/events`);
        es.onmessage = (event) => {
          const msg = JSON.parse(event.data);
          cp.status = msg.message ?? "Working…";
          const box = $("#segmentation-body .seg-status");
          if (box) box.textContent = cp.status;
          if (msg.state === "done") { es.close(); resolve(msg.scene); }
          else if (msg.state === "error") { es.close(); reject(new Error(msg.error)); }
        };
        es.onerror = () => { es.close(); reject(new Error("lost contact with the analysis job")); };
      });
      if (getSceneInfo()?.id === info.id) cp.result = result;
      cp.status = "";
    } catch (err) {
      cp.status = "";
      toast(`Ceteris paribus failed: ${err.message}`, true);
    }
    cp.running = false;
    render();
  }

  // --------------------------------------------------------------- actions
  async function loadPreview(force = false) {
    const info = getSceneInfo();
    if (!info) { state.preview = null; render(); return; }
    if (state.preview && state.preview.scene === info.id && !force) { render(); return; }
    if (state.cp.scene !== info.id) {
      Object.assign(state.cp, {
        scene: info.id, instances: null, instanceId: null,
        ranges: {}, result: null, status: "",
      });
    }
    state.preview = null;
    render();
    // Ask the service what it can load, the first time the tab is opened against
    // an endpoint. Cheap, and it fails quietly on a service without a catalogue.
    if (state.models.list === null && state.models.error === null) loadModels();
    try {
      const p = await fetchJson(`/api/scenes/${encId(info.id)}/segment/preview`);
      p.scene = info.id;
      state.preview = p;
    } catch (err) {
      toast(`Could not inspect the scene: ${err.message}`, true);
    }
    await loadInstances();
    render();
  }
  api.loadPreview = loadPreview;

  async function confirmAndRun() {
    const info = getSceneInfo();
    if (!info || !state.preview) return;
    if (!/^https?:\/\//i.test(state.endpoint)) {
      toast("Set an http(s) endpoint first", true);
      return;
    }

    const included = state.preview.arrays.filter((a) => !state.excluded.has(a.name));
    const bytes = included.reduce((n, a) => n + a.nbytes, 0);

    const body = el("div");
    body.appendChild(el("p", "modal-lead",
      `${fmtInt(state.preview.numPoints)} points (${fmtBytes(bytes)}) will be sent to ` +
      `${state.endpoint} and the labels it returns written into ${info.name} ` +
      `as a "prediction" attribute.`));
    const list = el("div", "modal-list");
    for (const a of included) {
      const row = el("div", "modal-row");
      row.appendChild(el("span", "lib-name", a.name));
      row.appendChild(el("span", "lib-meta", `${a.dtype} (${a.shape.join(", ")})`));
      list.appendChild(row);
    }
    body.appendChild(list);

    const ok = await confirmDialog({
      title: "Send this scene for segmentation",
      bodyNode: body,
      note: "This rewrites the scene's cached octree to add the prediction. Re-converting " +
            "the scene from its PCD discards it, and running again replaces it.",
      confirmText: "Send",
    });
    if (!ok) return;

    state.running = true;
    render();
    const status = el("div", "seg-status", "Starting…");
    $("#segmentation-body").appendChild(status);

    try {
      const fields = state.preview.arrays
        .filter((a) => a.role !== "coordinates" && a.role !== "colour" && !state.excluded.has(a.name))
        .map((a) => a.name);

      const { jobId } = await fetchJson(`/api/scenes/${encId(info.id)}/segment`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ endpoint: state.endpoint, fields }),
      });

      const scene = await new Promise((resolve, reject) => {
        const es = new EventSource(`/api/jobs/${jobId}/events`);
        es.onmessage = (event) => {
          const msg = JSON.parse(event.data);
          status.textContent = msg.message ?? "Working…";
          if (msg.state === "done") { es.close(); resolve(msg.scene); }
          else if (msg.state === "error") { es.close(); reject(new Error(msg.error)); }
        };
        es.onerror = () => { es.close(); reject(new Error("lost contact with the inference job")); };
      });

      state.running = false;
      toast(`Segmentation returned ${scene.prediction?.numClasses ?? 0} classes`);
      if (reloadScene) await reloadScene(scene);
      onPrediction?.();
      await loadPreview(true);
    } catch (err) {
      state.running = false;
      toast(`Segmentation failed: ${err.message}`, true);
      render();
    }
  }

  return api;
}
