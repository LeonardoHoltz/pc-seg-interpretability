# Point Cloud Interpretability Tool

A [Potree](https://github.com/potree/potree) viewer for point clouds, built for looking at
*scalar fields* — especially **segmentation** ones. Reads **`.pcd` files** and
**directories of `.npy` arrays** (the shape Pointcept exports ScanNet and friends in).

Scenes live in `scenes/`. They are **mapped, not loaded**: the browser only reads headers,
so a folder of multi-gigabyte scans lists instantly. Picking a scene converts it to a
Potree 2.0 octree once (cached in `cache/`) and streams it into the viewer.

Node-only. No Python, and no runtime npm dependencies — the server is plain `node:http`.

For how the code is organised and why, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Contents

- [Quick start](#quick-start)
- [Configuration](#configuration)
  - [Field roles](#field-roles)
  - [Scene thumbnails](#scene-thumbnails)
  - [Datasets](#datasets)
  - [Downloading ScanNet](#downloading-scannet)
- [Colouring](#colouring)
  - [Segmentation fields](#segmentation-fields)
- [Object library](#object-library)
- [Segmentation inference](#segmentation-inference)
  - [Wire format](#wire-format)
  - [Serving a real model: Pointcept](#serving-a-real-model-pointcept)
  - [Interpretability: ceteris paribus](#interpretability-ceteris-paribus)
  - [Interpretability: ablation (A minus B)](#interpretability-ablation-a-minus-b)
  - [Interpretability: saliency](#interpretability-saliency)
  - [Interpretability: feature visualisation](#interpretability-feature-visualisation)
- [Commands](#commands)
- [Input formats](#input-formats)
- [How the conversion works](#how-the-conversion-works)
- [Layout](#layout)

---

## Quick start

**Prerequisites:** Node ≥ 20, git (for the Potree build step), Python ≥ 3.10 with numpy.

```bash
npm install              # Install dependencies
npm run build-viewer     # clone + build Potree, vendor it into web/vendor/  (once)
npm run demo             # generate a synthetic segmented street scene
npm run serve            # http://127.0.0.1:8080

# Mockup python service
# Use any python with numpy installed or use pixi install
python examples/segmentation_service.py --port 8500
```

`npm run setup` does install, build-viewer and demo together.

To serve a **real** model instead of the mock, the Pointcept fork is a submodule — so clone
with it, or fetch it after the fact:

```bash
git clone --recurse-submodules https://github.com/LeonardoHoltz/pc-seg-interpretability.git
git submodule update --init --recursive     # if you already cloned without it

docker/build_pointcept_image.sh             # once -> pcit-pointcept:latest
tools/serve_pointcept.sh --weight model_best.pth
```

Then set the **Endpoint** at the top right to `http://127.0.0.1:8500/`. Full details, including every
flag and what the service does and deliberately does not do, are in
[Serving a real model: Pointcept](#serving-a-real-model-pointcept).

The window is a full-width bar carrying the three tabs — **Scenes**, **Object library** and
**Segmentation** — with that tab's options in the left panel, the cloud in the middle, and
colouring and rendering on the right. Either side panel collapses (☰ and ⚙ in the
viewport) to give the cloud the whole width.

Then drop your own scenes into `scenes/` — `.pcd` files or folders of `.npy` arrays,
subfolders are fine — and hit ⟳ in the scene browser.

---

## Configuration

`config/app.json` holds the settings that would otherwise be literals in the source: where
the server listens, where datasets live, the default inference endpoint, conversion
defaults and request timeouts.

```jsonc
{
  "server":  { "host": "127.0.0.1", "port": 8080 },
  "paths":   { "scenes": "scenes", "cache": "cache", "config": "config" },

  "datasets": {
    "demo":           { "path": "scenes", "prefix": "" },
    "scannet":        { "path": "scenes/scannet", "primaryField": "segment20" }
  },

  "inference": {
    "endpoint": "http://127.0.0.1:8500/",
    "timeouts": { "predict": 900000, "saliency": 1800000, "ceteris": 1800000 }
  },

  "conversion": { "gridSize": 128, "instances": true }
}
```

Every key is optional — anything missing falls back to a built-in default, and deleting the
file entirely leaves the app working exactly as before. Values resolve highest-first:

```
--port 9000          CLI flag
PCIT_PORT=9000       environment
config/app.json      the file
                     built-in default
```

so one value can be overridden for a single run without editing anything. The recognised
variables are `PCIT_HOST`, `PCIT_PORT`, `PCIT_SCENES_DIR`, `PCIT_CACHE_DIR`,
`PCIT_CONFIG_DIR`, `PCIT_INFERENCE_ENDPOINT` and `PCIT_GRID_SIZE`. Relative paths resolve
against the repo root; absolute ones are used as given.

### Field roles

Datasets disagree about what to call things. ScanNet's Pointcept export has `segment20`,
`segment200` and `instance`; S3DIS has `segment` and `instance`; a PCD might have `label`
and `object_id`. The application does not care, because it works in terms of two **roles**:

| role | means | used for |
| --- | --- | --- |
| `semantic` | what kind of thing a point is | the class legend, per-class visibility, Potree's classification slot |
| `instance` | which particular object it belongs to | the object library, ceteris paribus, saliency |

Each dataset states its own nomenclature once and everything downstream speaks roles:

```jsonc
"datasets": {
  "s3dis_subset": {
    "path": "scenes/s3dis subset",
    "roles": { "semantic": "segment", "instance": "instance" }
  }
}
```

The same block works in a `classes.json`, at any level, so a folder or a single scene can
override one role and inherit the other. The older `primaryField` spelling still means
`roles.semantic`, and `instanceField` means `roles.instance`. A field keeps its own name
everywhere it is shown — only the role is translated.

**Undeclared datasets still work**, in three steps per role: what was declared, then a
conventional name (`classification`, `label`, `semantic`, `segment`, `segment20`, … for
semantic; `instance`, `object_id`, `cluster`, … for instance), then inference from the data.
Inference never reads field *order*, the one thing that carries no meaning — it reads
cardinality: a semantic field has a handful of classes, an instance field has one value per
object, so the fewest distinct values is semantic and the most is instance. A field named
like an object id is never the semantic one; a cloud whose only label is `instance` has no
classes to show, it has objects.

That last rule is not hypothetical. S3DIS ships `segment.npy` (13 classes) and
`instance.npy` (one id per object) side by side, and `instance` sorts first: taking the
first categorical field gave the class legend the object ids and the object library the
semantic classes, so the "library" was 13 blobs, each one every chair in the room at once.

Each converted scene records what it resolved to, and how, in `scene.json`:

```jsonc
"roles": {
  "semantic": { "field": "segment", "source": "segment", "classes": 13 },
  "instance": { "field": "instance", "source": "instance", "classes": 45 },
  "resolvedBy": { "semantic": "declared", "instance": "declared" }
}
```

`resolvedBy` is `declared`, `name` or `inferred` — so a scene that was guessed at says so.

### Scene thumbnails

Every converted scene gets a small picture on its card in the browser, drawn from the same
three-quarter view the object library uses so the two read as one set. It is generated
during conversion from the points already in memory (`src/scene/thumbnail.mjs`), stored in
`scene.json`, and served by `/api/scenes/:id/thumbnail`; a cache built before thumbnails
existed gets one computed from its octree on first request and written back, so no
reconversion is needed. Scenes that have not been converted show a placeholder — there is
nothing to draw without reading the file, and the browser stays instant precisely because it
does not.

Indoor scans get their **ceiling dropped**: viewed from above the horizon a room is a picture
of its lid, identical for every scene. The top slab of points is culled only when it really
is a lid — when it covers most of the scene's footprint — so furniture tops, walls and
outdoor scans keep every point. The colours are the scene's own, dimmed with distance and
lifted a little, because a 48-pixel card of an indoor scan at true exposure is unreadable.

### Datasets

A dataset is a **declared root**, which is what lets a large collection stay on the disk it
already lives on:

```jsonc
"datasets": {
  "demo":    { "path": "scenes", "prefix": "" },
  "scannet": { "path": "/mnt/data/scannet",
               "roles": { "semantic": "segment20", "instance": "instance" } }
}
```

Each dataset owns an **id namespace**: a scene's id is its `prefix` (defaulting to the
dataset name) plus its path inside the root, so `/mnt/data/scannet/val/scene0011_00`
becomes `scannet/val/scene0011_00`. Because the id does not mention the root, a dataset can
be moved to another disk without invalidating a single `cache/` entry — only `path` changes.
`prefix: ""` puts a dataset's scenes at the top level, which is how the bundled demo scenes
keep bare ids like `demo_street_binary`.

A dataset nested inside another's root belongs to the one that declares it, so `scenes/` and
`scenes/scannet_subset/` can both be datasets without the scans being listed twice.
`roles` says which field is the semantic one and which enumerates objects, for datasets
shipping several label sets; see [Field roles](#field-roles). With no `datasets` block at all, the whole scenes directory is one unnamed
dataset — the original behaviour.

Class names and colours are a separate, per-dataset concern; see
[Segmentation fields](#segmentation-fields) for `config/<id>/classes.json`.

### Downloading ScanNet

The [Pointcept/scannet-compressed](https://huggingface.co/datasets/Pointcept/scannet-compressed)
dataset on Hugging Face is what the ScanNet scenes here expect.

> **Access required.** The dataset is gated. Request access on the dataset page and
> wait for approval before attempting to download. Then authenticate:
> ```bash
> hf auth login   # or set the HF_TOKEN environment variable
> ```

Two ways to get it:

**git clone (git-xet)** — run from the repo root; clones to `./scenes/scannet/`.

```bash
# Install git-xet (https://hf.co/docs/hub/git-xet)
brew install git-xet
git xet install

# When prompted for a password, use an access token from https://huggingface.co/settings/tokens
git clone https://huggingface.co/datasets/Pointcept/scannet-compressed scenes/scannet
```

To fetch only the file pointers without downloading the large data files:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/Pointcept/scannet-compressed scenes/scannet
```

**Hugging Face CLI** — downloads to `./scenes/scannet/`.

```bash
# Install the hf CLI
curl -LsSf https://hf.co/cli/install.sh | bash

# Download directly into ./scenes/scannet/
hf download Pointcept/scannet-compressed --repo-type=dataset --local-dir ./scenes/scannet
```

The dataset is a single tarball — extract it in place:

```bash
tar -xzf ./scenes/scannet/scannet.tar.gz -C ./scenes/scannet
```

---

## Colouring

The converter inspects every field and sorts it into one of three buckets:

| Bucket | Detected from | How you colour by it |
| --- | --- | --- |
| **RGB** | `rgb` / `rgba` packed float, or `r`,`g`,`b` | true colour |
| **Continuous scalar** | any float field (`intensity`, `confidence`, `curvature`, …) | colour ramp + min/max range slider |
| **Categorical / segmentation** | integer fields named `label`, `classification`, `semantic`, `instance`, `seg`, … — or any integer field with few distinct values | flat colour bands + class legend |

### Segmentation fields

One categorical field becomes the scene's **class field** and is written into Potree's
`classification` slot. That unlocks the good stuff:

- a legend with class names, colours and point percentages,
- **per-class show/hide** and **“only”** (solo) buttons,
- **live recolouring** of any class with a colour picker.

Other categorical fields still get distinct flat colour bands and a legend, but not
per-class visibility — that is a limit of Potree's shader, which has exactly one class
LUT. The panel offers a **“Make *field* the class field”** button that reconverts the
scene so a different field takes that slot.

**Which field gets the slot** is the dataset's business to declare; see
[Field roles](#field-roles).

Class order, names and colours can be pinned with a config file. These live under
`config/`, keyed by **scene id** — so for the default single-root setup it mirrors the
`scenes/` layout, and for a dataset mounted elsewhere it follows the dataset's `prefix`
rather than its path on disk. They are tracked in git, because what a label *means* is part
of the repo while the points are bulk data. A `classes.json` at any level applies to
**everything beneath it**, so a whole dataset is described once:

```
config/scannet/classes.json             <- applies to every ScanNet scene
config/my_scan.classes.json             <- applies to that one scene
```

The dataset's own root is searched the same way afterwards, so a `classes.json` dropped
next to the points still wins — handy for a one-off scan you do not want to describe in the
repo, and it travels with the data if the dataset is on a shared mount.

Closer files win over further ones and a per-scene sidecar wins over all of them, merging
field by field — so a dataset config can name the classes while one scene overrides a
single field. A config may also nominate the **class field** with `primaryField`, which
matters for a dataset shipping several label sets (ScanNet has both `segment20` and
`segment200`).

`config/scannet/classes.json` is a worked example, generated from Pointcept's own
`scannet200_constants.py`, so the 20 and 200 class names and the official ScanNet colours
are the real ones rather than approximations. `segment20`/`segment200` store the *index*
into `VALID_CLASS_IDS_*` with `-1` for unlabelled, and the config maps that back to names.

The per-scene form mirrors the PCD's path under `config/`:

```jsonc
// config/my_scan.classes.json
{
  "description": "Shown in the viewer header",
  "fields": {
    "label": {
      "name": "Semantic class",
      "classes": {
        "0": { "name": "unlabeled", "color": [90, 90, 95] },
        "1": { "name": "road",      "color": [128, 64, 128] }
      }
    }
  }
}
```

Anything not listed gets a generated colour from a well-separated palette.

---

## Object library

When a scene has both a class field and a per-object id field (`instance`,
`object_id`, `cluster`, …), the converter also cuts every object out into its own
small Potree octree under `cache/<scene>/instances/<id>/`.

The **Object library** tab lists them all, across every converted scene, grouped **by class**
or **by scene**, each with a shaded three-quarter thumbnail, point count and real-world size. The
thumbnails are rendered at conversion time from the object's own points, with the aspect
ratio preserved — a pole looks like a pole, a tree like a tree.

Click one to place it:

- a live preview follows the cursor and **sits on whatever surface is under it** — it
  uses Potree's own GPU picking, so objects land on the road, a rooftop, or another
  object, not on an imaginary plane;
- click to drop, **Shift-click** to keep placing more, **Esc** to cancel.

Once placed, objects can be moved around:

| Action | How |
| --- | --- |
| Move | drag it in the viewport (follows the surface) |
| Move vertically | Shift-drag |
| Rotate | `[` / `]`, or the rotation slider |
| Scale | the scale slider |
| Nudge | arrow keys (Shift for fine steps) |
| Duplicate | `Ctrl+D` |
| Remove | `Delete` |
| Lock / unlock | `L`, or the 🔓 button |
| Exact placement | type X/Y/Z in the transform panel |
| Rest on what's below | “Drop to surface” |

**Locking.** Once an object is where you want it, lock it. A locked object cannot be
dragged, nudged, rotated, scaled or removed, its transform controls grey out, and its
outline turns amber. Dragging it passes straight through to the camera, so you can orbit
around your composition without knocking anything out of place. It stays selectable, so
unlocking is one click. "Remove all" skips locked objects.

Dragging an object suppresses the camera orbit for that drag only; dragging empty space
still orbits as usual.

### Grouping: by class, or by scene

Both views are the same three-level tree, differing only in the middle:

```
by class                          by scene
▾ s3dis_subset        (46)        ▾ s3dis_subset            (46)
  ▾ chair             (17)          ▾ conferenceRoom_1      (46)
      #14 · conferenceRoom_1            beam #0
      #18 · conferenceRoom_1            board #1
  ▸ clutter            (9)          ▸ office_1              (45)
▸ scannet_subset      (97)        ▸ scannet_subset          (97)
```

**The dataset is the outer level in both**, because a label space is the thing that makes
two objects comparable at all. S3DIS's chair is class 8 and grey, ScanNet's is class 4 and
yellow; `door` is class 6 in one and 7 in the other, with no colour in common. Pooling them
by the English word would show one dataset's objects under the other's legend.

**Everything folds.** 13 scenes of objects is 445 rows and nobody scrolls that. What opens
by itself is the path to the scene on screen — its dataset, and the scene inside it, since
those objects are the ones that can be inspected and detached in place rather than only
copied. Classes start closed; there are dozens. A lone dataset is always open, as there is
nothing to disambiguate. Each scene you load opens once, so a folder you deliberately closed
stays closed instead of springing open on the next render. Typing in the filter opens every
level it matched, and clearing it returns to the default.

Scene folders are keyed by scene **id**, not name, so two datasets that both contain a
`scene0011_00` stay separate; the full id is on the folder's tooltip.

**A scene with no objects still gets a folder**, saying why it is empty — ScanNet's test
split withholds the labels, so there is no instance field to cut objects from. A scene that
simply vanished from the list would read as a bug in the library rather than a fact about
the data.

### Inspecting and detaching what is already in the scene

Objects belonging to the scene you have open are marked **in scene** in the library and
get two extra actions:

- **Inspect** — highlights the object where it sits and frames the camera on it. Clicking
  an object directly in the viewport does the same thing. Identification is exact: Potree's
  GPU pick returns the picked point's `instance` value, so the object under the cursor is
  read from the data rather than guessed from bounding boxes (a long thin wall has a box
  that swallows half the scene). The panel lists its GT class and, once the scene has been
  segmented, the class most of its points were predicted as (with that share) and the top 3
  classes by softmax probability averaged over its points. The segmentation run computes
  these from the logits and stores them in `scene.json` under `prediction.instances`.
  These details sit in a floating card in the viewport's bottom-right corner; with nothing
  inspected the card shows the scene. Its **Show normals** checkbox draws arrows along the
  surface normal at a few hundred evenly spaced points of whatever is in focus (served by
  `GET /api/scenes/:id/normals?instance=<id>&n=<count>`).
- **Detach** — lifts the object out of the scene. The scene's octree is rebuilt without its
  points and a movable copy appears in its place, already selected. Move it and use
  **Attach** in its card to put it back. Until then it floats as a loose object,
  back at its original spot every time the scene opens. Removing it (✕, Delete, or Remove
  all) asks first and then **deletes** it: it is marked `deleted` in `scene.json`'s
  `detached` list and stops floating back. Detached objects are greyed out in the library,
  and re-converting the scene from its PCD restores them, deleted ones included.

### The Extra objects dock

Everything currently *loose* — lifted out of the scene, or dropped in from the library —
lives in its own area at the foot of the left panel, below the tabs rather than being one
of them, so it stays in view while you browse scenes, the library or segmentation. It is a
tree with the scene at the root:

```
▾ ◳ conferenceRoom_1                          2
    ● board #1     detached · 16.9, 0.9, 0.8      🔓 ✕
    ● tree #3      copy of demo_street · 4.1, …   🔓 ✕
```

The scene's *own* objects are deliberately not listed: they are in the octree, not in this
hierarchy, and the Object library is where they are browsed. What the tree shows is exactly
what a bake would change — so if it is empty, the scene on disk is what you see.

Each row says where the object came from, because it decides what happens on the way back:
something **detached** reclaims its original instance id, a **copy** is minted a new one.
Selecting a row (or clicking the object in the viewport) opens its controls in the floating
card at the viewport's bottom-right: position, rotation, scale, **Attach**, drop to
surface, duplicate and remove/delete. The dock itself only lists what is loose and holds
**Attach all** and **Remove all**.

The dock sits collapsed to a single line while there is nothing in it, and opens itself the
moment something is lifted out of the scene — that is when it has anything to say. After
that the header opens and closes it, and the count stays on the header either way.

### Reloading a scene

Reloading the scene you already have open — which happens after every detach and every
attach — is treated as a refresh, not a fresh start. Loose objects stay where they
are, the camera does not move, and the colour mode is kept. Switching to a *different*
scene clears placed objects and frames the new cloud as usual.

### Selection outline

Selection and inspection outlines come in two styles, switchable as **Selection outline**
in the Appearance panel's **Rendering** section, next to the other things that decide how
the scene is drawn:

- **Contour** (default) — follows the convex hull of the object's footprint, drawn at the
  base and at full height. Much tighter than a box for anything round or off-axis.
- **Bounding box** — the plain axis-aligned box.

Outlines are drawn in a scene of their own, rendered on the `render.pass.end` event.
Potree draws `viewer.scene.scene` *before* the eye-dome-lighting pass, and that pass
composites the point cloud over the whole frame — so an overlay added there is painted
over by the points regardless of `depthTest`. WebGL also ignores line width, so the
outline colours (white for selected, amber for locked, cyan for inspected) deliberately
avoid the class palette; a blue outline is invisible against a blue car.

A spawned instance is a **real `PointCloudOctree`** added to `viewer.scene.pointclouds`,
not an overlay — so it renders through the same pipeline as the scene and keeps eye-dome
lighting, adaptive point size and the shared point budget.

**Everything on screen is drawn identically.** `styleMaterial()` in `web/js/app.js` is the
single definition of how a cloud looks — colour mode, ramp, value ranges, point size, size
mode, shape, opacity, elevation range, bounding box — and it is applied to the scene and
every placed object together. Changing anything in the Rendering panel or the Mapping
panel re-styles them all, and the settings survive a scene rebuild rather than snapping
back to defaults.

**Scale resizes the object, not its points.** Potree's `getPointSize()` multiplies the
projection factor by the model matrix's scale, so scaling a placed object up would fatten
its points along with it — at 4x they bloat until the whole object fuses into one blob.
That term is cancelled out, so scale moves the points apart and nothing else; point size
stays frozen to the scene's. (Fixed size mode is in screen pixels and is untouched by the
model matrix, so it needs no compensation and gets none.) The trade-off is that scaling an
object up spreads its points, so a heavily enlarged object will look sparser rather than
blurrier — which is the honest depiction of what its data actually is.

Point *size* is the other half of looking identical. In adaptive mode Potree sizes a point
from its cloud's declared `spacing`, and the usual `cubeSize / gridSize` is only correct
when the root was actually grid-subsampled. An instance keeps every one of its points in a
single node, so for an elongated object — a wall spanning the whole scene — the bounding
cube is huge while the points are dense, and the cube-derived figure came out 4x too large:
its points rendered as oversized blobs next to the scene. Extracted objects therefore
**inherit the scene's finest-level spacing** (`sceneSpacing / 2^depth`) rather than being
given one derived from their own geometry.

Inheriting is the right rule, not measuring. What matters is not how dense an object
actually is but the size the scene draws those same points at: in the scene an object's
points sit in leaf nodes and are drawn at the finest level's spacing, so a copy cut out
into its own single-node octree has to use that same figure. Measuring the object's own
density gets this wrong for anything unusually sparse — a large, thinly-sampled object in
one real scan came out 6.5x oversized that way. Every extracted object now matches its
scene's finest spacing exactly.

`estimateSpacing()` in `src/octree/write.mjs` remains for clouds converted without a parent to
inherit from — a small scene whose root was never subsampled — where it finds the grid
resolution at which nearly every cell holds a single point.

That covers an object placed back into the scene it came from. An object placed into a
*different* scene needs one more step: its baked-in spacing belongs to its source, so a
tree cut from an 80 m street and dropped into an 8 m indoor scan renders its points ~8x
too big. `styleMaterial()` therefore also overrides `pcoGeometry.spacing` on every placed
object to match the scene currently open. Potree re-reads that from the geometry each
frame, which is why the override lives there rather than on the material.

### Resampling when scaling

Freezing point size means scaling only moves points apart, so an enlarged object turns
sparse and a shrunken one clots together. **Resample when scaling** (on by default, in the
transform panel) fixes that properly: on releasing the scale slider the object is rebuilt
at its new size with the scene's point density, and the new octree is swapped in.

Gaps are filled by inserting midpoints between neighbours — a midpoint of two nearby
surface points still lies on the surface, so nothing is invented — working coarse to fine,
halving the search radius each pass until the target spacing is reached. New points inherit
every attribute from the neighbour they came from rather than averaging, so class and
instance ids stay exact. Shrinking thins on a grid instead.

Measured nearest-neighbour distance across 0.5x to 4x stays within 0.65-1.2x of the
scene's spacing, where stretching alone would degrade it linearly (4x the gaps at 4x the
size). Results are cached per (object, scale, spacing) under
`cache/<scene>/instances/<id>/scaled/`, and merging uses the resampled geometry.

Turn the toggle off to get plain stretching, where scale only multiplies coordinates and
the object keeps exactly the points it started with.

The value ranges are the subtle part. An instance octree carries its own per-object
min/max, so a spawned car left to itself would stretch the colour ramp across only its own
values and render the same number as a different colour than the scene does. Every cloud
is given the *scene's* range instead; the instance's own range cancels out of Potree's
normalisation, so identical values come out identically coloured. The categorical ramp is
built once and shared, so per-class colour edits reach every cloud at the same time.

### Attaching objects to the scene

**Attach** in a selected object's card merges that one object into the scene's octree;
**Attach all** at the foot of the dock does the lot. Either way it asks first, showing how
many objects and points are involved, a breakdown by class for a batch, and what the
operation actually does.

Attaching one at a time is not a loop over the batch path — the bake only ever sees the
placements it is handed, so everything still loose keeps its position, scale and lock while
the scene reloads underneath it.

Each merged object keeps its class and is given a **new instance id**, so it stays a
distinct object in the segmentation rather than dissolving into the cloud. Class counts,
attribute ranges and the legend are all recomputed. Objects borrowed from another scene
are merged too — their class indices are remapped by value into the target scene's table.

Merged points are recovered from the instance octrees rather than by re-reading the
source PCD, so this works even when the object came from a different scene.

Every merged object is **re-cut as its own library entry** in its final pose, so it stays
a first-class object: click it, inspect it, detach it again. An object that was detached
from this scene reclaims its original instance id when it comes back, so its library
entry is refreshed rather than orphaned.

Because each merge rebuilds the octree from the PCD, objects merged by an *earlier* merge
are carried over automatically — integrating a second object does not discard the first.
`scene.json` records `baked` and `detached` as the octree's current state, not a history.
Each rebuild also drops the scene's segmentation and saliency results, since they no longer
line up with its points; run them again afterwards.

> **This rewrites the cached octree, not your PCD.** Re-converting the scene from its
> source file afterwards discards the merged objects. `scene.json` records what was
> merged under `baked`, and `tools/verify_octree.mjs` accounts for those points instead
> of reporting them as mismatches.

Objects rotate and scale about an **anchor** at the centre of their footprint, at their
lowest point, rather than about the corner of their bounding cube — that is what makes
dropping and spinning them feel right. (Potree puts an octree's origin at its bounding
cube's minimum corner, so `src/objects/instances.mjs` records `anchorLocal` and the viewer
compensates for it on every transform.)

Instances with fewer than 24 points are skipped.

**Backdrops** — the ground, a floor, a wall spanning the whole scan — are detected from
the data, never from the id: a group counts as a backdrop when its footprint covers more
than half the scene's, or it holds more than half the points. Backdrops still get a
library entry so they can be clicked and inspected, but they carry no instance octree, so
they cannot be placed or detached.

Judging by id would be wrong. `instance 0` is the unassigned bucket in some datasets and
a perfectly ordinary object in others — in one real scan here it is a 0.9 × 1.1 m object
of 3,367 points, while in the synthetic demo it is the entire road surface. The extent
test gets both right, and a long thin wall (spanning one axis but almost none of the
other) is correctly kept as an object.

Use `--no-instances` to skip extraction, or `--instance-field <field>` to pick the id
field yourself.

---

## Segmentation inference

The **Segmentation** tab sends the open scene's points to an external service and folds
the labels it returns back into the scene as a `prediction` attribute — which then behaves
like any other categorical field: colour bands, a legend, per-class counts, and a
`prediction_score` scalar if the service supplies one.

The points never pass through the browser. The viewer asks the server to run the request,
so the payload goes straight from the cached octree to the service as one binary body.

### Wire format

Both directions use the same framing:

```
[8]  uint64 little-endian   length of the JSON header
[H]  UTF-8 JSON header
[..] raw array bytes, back to back, each on an 8-byte boundary
```

The header names each array with a numpy dtype and a shape, so the receiving end wraps the
body in `np.frombuffer(...).reshape(...)` and gets real arrays with **no copying and no
per-point parsing**:

| array | dtype | shape |
| --- | --- | --- |
| `xyz` | float32 | `(3, N)` |
| `rgb` | uint8 | `(3, N)` — only if the scene has colour |
| `normal_x`, `normal_y`, `normal_z` | float32 | `(N,)` each — only if the scene has normals |

**Only the observations go out.** Coordinates, colour and normals — nothing else. A field
like `segment`, `instance`, `classification` or a previous `prediction` is an *answer*, not
an input: a service that can see the ground truth can score perfectly without looking at the
geometry, and an interpretability result measured that way says nothing about the model. It
also means the payload does not change shape depending on how well annotated a scene happens
to be, which is what makes two scenes comparable. The rule lives in one place,
`src/inference/payload.mjs`, and applies to all three requests — prediction, saliency and
ceteris paribus.

The payload panel lists what is being held back, so a missing `segment` reads as a decision
rather than a bug. Normals can still be unticked individually; coordinates and colour
cannot.

Reply with at least `labels` int32 `(N,)`, in the order the points were sent. `scores`
float32 `(N,)` and a `class_names` map in the header are used if present. A JSON reply is
accepted too, for convenience while developing.

**The requested shapes are also the fastest ones.** Three contiguous per-axis arrays laid
end to end already *are* a C-contiguous `[3, N]` array, so nothing is transposed or
interleaved on either side — `[N, 3]` would have been the slower choice. Coordinates go as
float32 rather than float64, halving that array for sub-micron precision on a scene of any
realistic size. A 760k-point scan is a single ~20 MiB POST — coordinates 8.7 MiB, colour 2.2 MiB, three
normals 2.9 MiB each.

`examples/segmentation_service.py` is a runnable reference receiver with the decode/encode
helpers; point the tab at it to try the whole path:

```bash
python examples/segmentation_service.py --port 8500
```

The endpoint is typed in the tab and remembered per browser. The tab shows exactly what
would be sent — every array with its dtype, shape and size — and normals can be excluded
before sending. Confirming rewrites the scene's cached octree to add the
prediction; running again replaces it, and re-converting from the PCD discards it.

Point positions are untouched: the rebuild reuses the octree's existing quantisation grid,
so coordinates come out bit-identical.

### Serving a real model: Pointcept

`examples/segmentation_service.py` is a mock. The real counterpart lives in the
[`pointcept/`](pointcept/) submodule and serves an actual trained segmentation model over
the same protocol.

Three steps, the first two once each:

```bash
git submodule update --init --recursive    # the fork itself, if you cloned without it
docker/build_pointcept_image.sh            # -> pcit-pointcept:latest
tools/serve_pointcept.sh --weight model_best.pth
```

`tools/serve_pointcept.sh` on its own serves the catalogue's default entry, weights and
all. **Without a catalogue** (`--models ""`) and without `--weight`, the config's
architecture is built and left **randomly initialised** — it answers with the right number
of logits and they mean nothing, which is useful for checking the plumbing and nothing
else. The service says so at startup:

    WARNING => No weight given; the model is randomly initialised.

Its options:

| flag | |
| --- | --- |
| `--weight NAME` | checkpoint in `pointcept/weights/`; a bare filename is enough |
| `--config PATH` | Pointcept config, relative to `pointcept/` (default: LitePT-v1 small) |
| `--class-names PATH` | class-name JSON; overrides the catalogue entry's |
| `--port N` | host port (default: 8500) |
| `--device D` | `cuda`, `cuda:N` or `cpu` |
| `--image REF` | docker image (default: the locally built one, else the published one) |
| `--allow-shuffle` | keep the backbone's random order shuffling — see below |
| `--` | everything after this goes straight to `serve_inference.py` |

`GET /` answers with the service, its class count and its device, which is the quickest way
to tell whether it is up:

```bash
curl -s http://127.0.0.1:8500/
{"service": "pointcept-inference", "num_classes": 20, "device": "cuda"}
```

[`docker/Dockerfile`](docker/Dockerfile) takes the published `pointcept/pointcept:v1.6.0`
and compiles the CUDA extensions it ships without. **`pointrope` is the one that matters
here**: LitePT wants it for its rotary position embedding and, when it is missing, logs
`[PointROPE] CUDA implementation unavailable ... Using slower Pytorch fallback` and quietly
runs that part in plain PyTorch. `--libs "pointrope pointops2 pointseg"` adds the other two
the base image leaves out. The build context is `pointcept/libs/` alone, which keeps
`weights/` out of it, and the build compiles from *this* checkout rather than the image's
bundled copy.

The same image installs the Python packages the published one ships without — `peft`, for
LoRA-style fine-tuning — with `--pip "peft==0.17.0"` to pin them. torch is constrained to
the exact build already in the image, local `+cuXXX` suffix and all, so pip cannot satisfy
a dependency by pulling a different torch off PyPI and breaking the ABI the extensions were
just compiled against.

[`tools/serve_pointcept.sh`](tools/serve_pointcept.sh) then picks `pcit-pointcept:latest` up
automatically, falling back to the published image if you have not built it. The repo is
mounted read-only with `PYTHONPATH` pointing at *this* checkout, so the image's own bundled
`/workspace/Pointcept` is shadowed and the code served is the code in `pointcept/`. It picks
up `config/scannet/classes.json` for the legend automatically and publishes on
`127.0.0.1:8500`.

The script finds the GPU three ways, in order: `--gpus all`, then `--runtime=nvidia`, then
mounting the device nodes and driver libraries by hand. The last one needs no root and works
when the NVIDIA container toolkit is missing, but it is a stopgap — the real fix is
`sudo apt install -y nvidia-container-toolkit && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
There is no CPU fallback worth having: spconv-based backbones (LitePT, PTv3, SpUNet) have no
CPU kernels and fail outright.

Checkpoints go in `pointcept/weights/` — already in Pointcept's own `.gitignore`, so large
files stay out of git. A bare filename is resolved against it, so `--weight model_best.pth`
is enough.

It also passes `model.backbone.shuffle_orders=False`. LitePT and PTv3 call
`serialization(shuffle_orders=True)`, which draws a `torch.randperm` on *every* forward —
at eval too — so each position of a sweep would otherwise carry a different permutation.
Pass `--allow-shuffle` to keep it. Note this removes the deliberate randomness but not all
of it: the sparse kernels accumulate with atomics, so two identical requests still differ.
On a 237k-point ScanNet scene that came to **0.6–1.4% of points changing predicted label**
between runs (single-scene accuracy 88.9 / 89.2 / 89.0%). Worth knowing before reading a
small difference between two sweep positions as signal.

Without docker, the entry point is the same:

```bash
cd pointcept && python tools/serve_inference.py \
    --config-file configs/scannet/semseg-pt-v3m1-0-base.py \
    --weight exp/.../model_best.pth \
    --class-names ../config/scannet/classes.json --port 8500
```

The model is built once, at startup, and then waits — a request costs a forward pass and
nothing else. Three pieces make it up:

| file | what it is |
| --- | --- |
| `pointcept/utils/pcit_protocol.py` | the wire format above, encode and decode. No torch. |
| `pointcept/engines/inference.py` | `InferenceEngine`: the resident model, plus `predict`, `ceteris_paribus` and `saliency` |
| `tools/serve_inference.py` | the HTTP entry point and CLI |

**One scene is one forward pass, and the reply carries raw logits.** A scene arriving on
the wire becomes the same `data_dict` a `Dataset` would hand a `DataLoader`, then goes
through that config's `transform` and `test_cfg.post_transform` — and nothing else.

Deliberately skipped are the two averaging steps `tools/test.py` performs: `test_cfg.voxelize`
in `"test"` mode, which splits a scene into fragments each holding one point per voxel
(repeating points to pad sparse cells), and `test_cfg.aug_transform`, which re-runs the
scene under several rotations. `SemSegTester` sums a softmax over all of that and reports
the vote. That is right for a benchmark number and wrong for inspecting a model: what comes
back is a mean over a dozen passes, not something the network ever produced. Here you get
the network's actual output.

A few things worth knowing:

- **`grid_coord` is derived, not sampled — on validation's exact lattice.** It is normally
  a by-product of `GridSample`, so the service reproduces that transform's arithmetic
  (`floor(coord / grid_size)`, rebased on the lowest occupied cell), taking `grid_size` from
  the config's `voxelize` block — read for that number only, never run — or `--grid-size`.
  Note this is *not* `Point.sparsify()`'s fallback, which anchors on the cloud's own minimum
  corner: that is a sub-voxel phase shift of the same lattice and puts only ~4% of a ScanNet
  scene's points in the cell validation used. Verified equal to `GridSample`'s output for
  every point of `scene0011_00`.
- **Every input point is kept**, with no per-voxel deduplication, which is what makes the
  output directly per-point. Backbones that serialize or attend over `grid_coord` (PTv3, and
  anything `Point`-based) are fine with that. A backbone that builds a
  `spconv.SparseConvTensor` expects *unique* voxel indices, so if you serve one of those and
  see nonsense, that is the reason.
- **Ceteris paribus canonicalises once, then moves the object.** Running the scene-level
  transform per step would let `CenterShift` re-centre the whole cloud as the object moves —
  which is exactly the confound the sweep exists to rule out. Everything except the masked
  points is bit-identical between positions.
- **The sweep replies with `logits`, not `probs`**, so the viewer applies the softmax itself
  when it plots a class.
- **Gradients go through spconv layers in training mode.** In eval mode spconv runs a raw
  inference kernel that records no autograd, so a SpUNet's saliency used to stop about a
  voxel past the object. Every gradient-based method (saliency, ablation, feature
  visualisation) flips only the sparse conv modules to training mode while it runs.
  BatchNorm stays in eval, so predictions don't change.
- **Saliency is input × gradient** of the object's mean logit for the chosen class, taken
  with respect to the input features, from one forward and one backward. That is Captum's
  `InputXGradient`, done directly in about fifteen lines rather than wrapping Pointcept's
  dict-in/dict-out forward in the tensor signature Captum expects. `--saliency-input coord`
  attributes to position instead, and `both` sums them. If the chosen input has no gradient
  path to the output the service says so rather than returning a flat field.
- `--class-names` accepts a plain list, an id→name map, or the viewer's own
  [`config/<id>/classes.json`](#segmentation-fields), so one file names the classes on both
  sides. Without it, ScanNet configs fall back to Pointcept's own label lists.

### Interpretability: ceteris paribus

The tab's **Interpretability** section holds the scene fixed and moves one object along
**X, Y or Z**, varying one coordinate at a time. It plots the object's **mean probability
for a class you choose** against that coordinate. A changing curve shows sensitivity to
position; a flat curve means no measured sensitivity along that axis over the sampled range.

The focus object can be chosen from the dropdown or by **clicking it in the viewport** —
press **◎ Pick**, then click the object; Esc cancels. Picking is armed explicitly rather
than always-on, so exploring the scene by clicking objects (which inspects them) never
quietly retargets an analysis you have already set up.

**Class to track** lists the dataset's classes **by name** — the whole label space from
`config/<id>/classes.json`, including classes this particular scene does not contain, since
the model predicts into all of them and "does it become a *lamp* up there?" is a fair
question in a room with no lamp. The names come from the sidecar at request time, so editing
`classes.json` is enough; no reconversion. After a segmentation has run the list comes from
the prediction itself instead, which is the set of ids the model actually returned.

Pick the object, the class, the **Sweep axis**, and a range (from / to / steps). X and Y
are absolute coordinates of the object's footprint centre; Z is the absolute height of
its lowest point, all in metres. The other two coordinates, object geometry, colour,
normals and background stay fixed. Each axis starts with the scene's bounds and remembers
its edited range while the scene is open. Z is selected by default.

The second row of the axis picker — **X / Y / Z rotation** — turns the object instead of
moving it: the range is an angle in degrees (default −180…180) about that axis, through
the object's bounding-box centre, and 0° is the object as scanned. Its normals turn with
it, since both colour and normals are model inputs and a turned object with unturned
normals would be a different object. Hovering a step draws the ghost at that angle.

The result appears as a line chart with a table view beside it, labelled with the axis
used for that run. Nothing is written to the scene — the octree is read but never rebuilt.
Sweeps accept 2–256 steps in the controls; explicit API position lists accept 1–256.

**Hovering a point on the curve draws the object where it actually was** when the model
scored it: a translucent copy at that XYZ position, outlined so it can be found inside a dense
cloud. Hovering or keyboard-focusing a table row does the same. The copy is
loaded once when the chart appears and only attached and detached as the pointer moves, so
tracing the curve reloads nothing. It is excluded from picking, so it can never be
mistaken for the scene or become a surface to drop objects onto.

**The whole sweep is one request.** The scene goes out once, together with

    mask         uint8    (N,)   1 for the points of the object being moved

and a `ceteris_paribus` block in the header carrying `direction` (the selected unit axis),
`offsets` along it, `axis`, absolute axis `positions`, and the original XYZ `anchor`.
The existing `heights` and `base` fields still describe the actual Z coordinates, so
heights stay constant during X/Y sweeps. Existing services continue to use `direction`
and `offsets` without changes. A rotation sweep (`axis` `rx`, `ry` or `rz`) adds a
`rotation` block — `axis` (unit vector), `angles` in radians, and the world `pivot` —
and sends all-zero `offsets`, so a service that does not know the block leaves the object
where it is. The reply must then carry `rotated: true` in its header, otherwise the viewer
reports that the service does not support rotation rather than plotting a flat curve.
The service moves the masked points itself and replies with

    logits       float32  (S, C, M)   sweep position, class, masked point

where M is `mask.sum()` and the columns follow the masked points in ascending index order
— exactly `xyz[:, mask.astype(bool)]`. Send `probs` with the same shape instead if your
model already normalises; the viewer applies the softmax otherwise.

Sending the scene once rather than once per position is what makes this affordable: a
nine-step sweep over a 422k-point scan is a single 23 MiB request with 11 MiB back, not
nine 23 MiB requests. The reply covers only the object rather than the whole cloud.

For example, `POST /api/scenes/:id/ceteris` accepts:

```json
{
  "endpoint": "http://127.0.0.1:8500/",
  "instanceId": 3,
  "classValue": 4,
  "axis": "x",
  "range": { "min": -2, "max": 2, "steps": 9 }
}
```

Use `positions: [-2, 0, 2]` instead of `range` for explicit coordinates. Omitting `axis`
defaults to Z; existing `heights: [...]` requests still work for Z. Each result step
includes `coordinate`, XYZ `position`, XYZ `translation`, signed `offset`, actual
`height`, XYZ Euler `rotation` in radians, and mean probability `value`. The bundled
mock uses height alone, so its X/Y curves are flat by design and it refuses rotation
sweeps; use a trained service to measure spatial sensitivity.

### Interpretability: ablation (A minus B)

The MNIST version of this experiment takes a handwritten 8, subtracts the attribution
heatmap for class 3 from the one for class 8, erases the ~90 pixels at the top of the
difference, and watches the 8 read as a 3. The point-cloud version asks the same thing of
an object: **attribute it for two classes, subtract the maps, delete the points that argue
hardest for A over B, and segment the scene again.**

Pick the object, class A ("what it is now"), class B ("what it might become"), a method and
how many points to take away. The result is three small clouds — attribution for A, for B,
and A − B with the removed points *absent* — over a shared diverging ramp, blue for "argues
against" and red for "argues for", with a grey midpoint so "no opinion" recedes. Drag any
frame to orbit all three. They use the same camera as the library thumbnails, so an object
faces the same way in both — a panel apart, two views that disagreed about handedness would
be a trap. Underneath, the object's mean probability for both classes before
and after, and the majority label each time: the claim "A turned into B" is a number, not an
impression.

Nothing is written to the scene. The attributions and the removal live in the panel until
the next run.

#### Switching the model without restarting

The service can carry a **catalogue** of models it is allowed to load,
[`config/models.json`](config/models.json), and expose two endpoints for it:

```bash
curl -s http://127.0.0.1:8500/models
{"active": "litept-scannet20", "num_classes": 20, "models": [ … ]}

curl -s -X POST -d '{"model":"ptv3-s3dis13"}' http://127.0.0.1:8500/models
{"model": "ptv3-s3dis13", "num_classes": 13, "class_names": {"0": "ceiling", …}}
```

The viewer proxies both as `GET`/`POST /api/inference/models`, and the app bar shows a
**Model** dropdown at its right end, beside the **Endpoint** field, so both are in view from every tab, with a
**re-scan** beside it: the catalogue is fetched when the page loads, which is the wrong
moment if the service was not up yet, and re-asking also picks up an edited `models.json` without a restart on either side. Each entry names its config, checkpoint and
class names:

```jsonc
"ptv3-s3dis13": {
  "name": "PTv3 · S3DIS 13",
  "config": "configs/s3dis/semseg-pt-v3m1-1-rpe.py",   // relative to pointcept/
  "weight": "weights/ptv3_s3dis.pth",                  // relative to pointcept/
  "classNames": "config/s3dis subset/classes.json"     // relative to the repo root
}
```

**Selecting a model selects its label space, everywhere.** The class pickers — the sweep's
target, the ablation's A and B — name a *column of the model's output*, so they are filled
from the loaded model's own names and relabel themselves when you switch. The scene's own
legend does not change: that describes the ground truth, which is a different thing and may
be a different label space entirely. Serve an S3DIS model while a ScanNet room is open and
the pickers read `ceiling, floor, wall, beam…` while the scene still shows
`wall, floor, cabinet…` — which is correct, and the panel says which it is showing.

**Class names are part of the model entry, and that is not redundant.** The *width* of the
head is intrinsic — a 20-class model answers with 20 logits whatever anyone configures, and
the viewer reads the count from the reply. What index 4 *means* is **not** in the
checkpoint: nothing in those weights says "chair". Two label spaces of the same width
disagree about it, and `fallback_class_names` can only guess from the config's dataset
class. So the names travel with the model, and switching model switches the legend with it
rather than leaving the old words over new numbers.

The catalogue is **re-read on every request**, so adding a checkpoint or fixing a wrong
config costs no restart. A failed load leaves the previous model serving — the new engine is
built before the old one is let go, and the error comes back to the caller:

```
POST /models {"model": "ptv3-s3dis13"}
-> 400 RuntimeError: Unexpected key(s) in state_dict: "...attn.rpe.rpe_table"   (0.4s)
   model: litept-scannet20     <- still loaded, still answering
```

That is a real example: the first version of the catalogue pointed that checkpoint at
`-0-base.py` when it wants `-1-rpe.py`. GPU memory is returned on a successful switch —
measured 11.8 GiB → 1.6 GiB going from PTv3 back to LitePT.

#### Methods

**Class to track** and the ablation both offer three ways of forming an attribution,
selected per run:

| method | what it computes | reference |
| --- | --- | --- |
| gradients | `∂score/∂input` — sensitivity alone | none |
| input × gradient | `input · ∂score/∂input` — sensitivity weighted by the signal present | none |
| DeepLIFT | `(input − reference) · ∂score/∂input`, the Rescale rule's single-reference linear form | noise cloud |
| integrated gradients | the gradient averaged along reference → input, times the difference | noise cloud |

Gradients and input × gradient are **not** the same method, though they are often spoken of
together: the first asks how much the score would move if the point's input moved, the
second weights that by what the input actually is — so a point with near-zero features
scores near zero however sensitive the model is to it. Saliency defaults to input × gradient,
which is what it has always computed.

The reference is **a noise cloud of the same point count**, built inside the service from
the scene's own per-channel statistics with a fixed seed. It never crosses the network —
the request names the baseline, the service makes it.

DeepLIFT here is *not* Captum's layer-wise propagation. Captum runs the input and the
reference as a batch of two along dim 0, and in a point cloud dim 0 is **points**, not
scenes: it would concatenate two clouds into one and attribute the result. The two agree
where the model is locally linear; integrated gradients is the honest check, and on this
model it is also the one that works — see below.

#### What it found

On ScanNet `val/scene0019_00`, sofa #3 (6,331 points), LitePT-small, attributing over
coordinates *and* features:

Every method, both directions, 3,000 of 6,331 points removed. The **control** removes the
points the same map ranks *least* sofa-ish; a method whose ranking means something should
hurt far more in the first direction than the second.

| method | P(sofa) drop, sofa−chair | control | separation |
| --- | --- | --- | --- |
| gradients | −0.028 | −0.017 | 1.6× |
| input × gradient | −0.037 | −0.009 | 4.2× |
| DeepLIFT | −0.015 | −0.017 | **0.9×** |
| integrated gradients | −0.048 | −0.009 | **5.5×** |

The control is what makes this readable. **Integrated gradients ranks best** — removing the
points it calls sofa-ish costs five and a half times what removing the ones it calls
chair-ish does. **DeepLIFT's single-backward form does not rank at all**: at 0.9× it is
indistinguishable from its own opposite, and that is not noise — repeat runs of this model
differ by ~10⁻³ on logits, two orders below the gap between 0.9× and 5.5×. So the ablation
defaults to integrated gradients and warns when you pick DeepLIFT. All four stay selectable;
the comparison is the point.

And the headline: **the sofa does not become a chair.** Pushed to 5,000 of 6,331 points,
P(sofa) falls 0.97 → 0.44 while P(chair) only ever reaches 2×10⁻³, and the majority label
never changes. Removing the evidence for *sofa* destroys sofa-ness without manufacturing
chair-ness. Unlike an 8 and a 3, which share most of their strokes, the two classes do not
sit on a shared manifold for this model — and a sofa with four fifths of its points gone is
a sparse blob, not a chair.

Attribution defaults to `both` (geometry and features) for this experiment rather than the
server's `--saliency-input`: removing a point takes away its position as well as its colour,
and a colour-only ranking measurably did not rank — it was the first version of the table
above, and the control beat it.

### Interpretability: feature visualisation

What does a class look like to the model? **Visualise** optimises a cloud with Adam to
maximise one class's mean logit — activation maximisation, with no scene involved at all.
Pick a class, a lattice size, a number of steps and a sparsity; the result is a cloud you
can orbit, and the logit before and after. It is the one request that sends no points: the
service builds the input itself, so the payload is a header and nothing else.

**Geometry is optimised as occupancy, not by moving points.** Moving them cannot work here:
the backbone turns coordinates into `grid_coord`, then an integer z-order code, then an
`argsort` — a permutation, which has no derivative with respect to position. So the points
sit one per voxel of a fixed cube and each carries a learnable occupancy in 0..1 that scales
its features; shape means which voxels carry weight, and that is differentiable. **Sparsity**
is the pressure to switch voxels off — at zero every occupancy saturates and the "shape" is
the whole cube.

**Every mode is selectable in the UI from the *Method* box.** Two of the gradient-free
ones do not work; they are kept because the negative result is the useful part. Measured on
LitePT/ScanNet, maximising `chair` from a noise cloud, against a **real** ScanNet chair at
+4.8 … +5.8 mean logit per instance:

| mode | what it does | logit |
| --- | --- | --- |
| (default, gradient) | occupancy + colours on a lattice | −3.1 → **+3.1** |
| `grow` | add 3–5 points beside existing ones, from 10 seeds | −7.54 → **+2.99** |
| `plane` | the same, but each individual proposes in its own plane | −5.11 → **+4.96** |
| `shell` | the same, plane made local, interior forbidden | −6.12 → **+4.7 … +6.6** |
| `prune` | carve neighbourhoods out of a dense cube's boundary | −5.30 → **−0.64** |
| `search` | (1+1) hill climb on positions and colours | −5.04 → −4.78 |
| `es` | antithetic NES on positions and colours | never improved |

Moving points fails on dimensionality: 4096 points is ~37k free parameters, and a few
thousand forward passes is nowhere near what a zeroth-order method needs.

**`grow` is the one that works.** Start from ten points and repeatedly propose three to
five new ones *in a ball around a point that is already there*, keeping them if the logit
improved. It reaches +2.99 with 350 points — level with the gradient route, from forward
passes alone, in 8 seconds.

Locality is the whole of it, and the control says so: widen the proposal radius to cover
the entire cube, so the new points are no longer neighbours, and the same search ends at
−6.79. A ~9.8 logit gap between "add beside" and "add anywhere". The radius matters in the
same direction as for carving — 0.05 m reaches +1.15, 0.10 m reaches +2.99 — and growing
past a few hundred points stops helping (0.20 m, 1,210 points, +2.66).

**`plane` is `grow` with an oriented proposal.** Plain growth draws its directions over
the whole sphere, which builds blobs: a run of coplanar additions is astronomically
unlikely, so flat surfaces never appear. In `plane` each individual of the population
carries a candidate surface normal, proposes its points in the plane orthogonal to it, and
lets only *out-of-plane share* of the direction back out of that plane; the winner's normal
goes into the next round with a small tilt. Setting the share to 1 recovers ordinary
growth.

It does come out flat. At 400 rounds, population 12, 0.02 m spacing, the ratio of the
smallest to the largest principal variance is **0.058** for `plane` against **0.366** for
`grow` — 32 x 22 x 10 cm versus a 15 cm ball — and the logit is no worse (+4.96 against
+4.72). The residual thickness is the plane drifting as the winner's normal tilts from
round to round, so the result is a gently curved sheet rather than a perfect one. Letting
any real amount out of the plane undoes it: 0.1 already measures 0.353, which is `grow`.

**`shell` builds a hollow surface, and it buys nothing.** Real objects in these datasets
are scans: shells, not solids. Voxelised at the model's 0.02 m, a real ScanNet chair has
**12.5** neighbours within two voxels — what a flat surface sampled on that grid gives,
π·2² ≈ 12.6 — with a local thickness (λ₃/Σλ) of 0.02…0.11. A cloud from `grow` has **6.9**
neighbours at thickness 0.19: half-empty *and* three-dimensional. So `shell` adds points
only at the frontier of the sheet, in the parent's own tangent plane (PCA of its
neighbours), exactly one spacing away, and refuses a candidate landing where *neighbours
when full* points already sit. The parent's tangent normal is written into the point's
`normal` feature, the one place in the whole method where geometry and features agree.

It does what it says and the logit does not care:

| | neighbours | thickness | logit |
| --- | --- | --- | --- |
| real chair | 12.5 | 0.024 | +4.8 … +5.8 |
| `shell`, out-of-plane 0 | 6.6 | **0.000** | **−1.72** |
| `shell`, out-of-plane 0.25 | 10.3 | 0.124 | +2.47 |
| `shell`, out-of-plane 0.5 | 12.1 | 0.176 | +4.7 … +6.6 |
| `grow` | 7.6 | 0.191 | +4.8 … +5.1 |

Two things to read there. With no out-of-plane share the sheet is a *perfect* plane —
thickness 0.000 — because the PCA normal is self-reinforcing: once flat, the tangent plane
never tilts and the surface can never fold. A flat patch is a wall, and it scores −1.72.
Letting enough of the direction out of the plane to fold it (0.5) reaches the real chair's
neighbour count, the statistic this mode was built to hit, but by then the thickness is
back in blob territory. Density and hollowness cannot both be had this way.

And across seeds the logit is `grow` again: +6.61 / +4.92 / +4.69 against grow's +4.83 /
+5.09 and plane's +5.28, where the +6.61 run simply grew 334 points to the others' ~145.
A control explains why there was little to win. Take a real chair and fill its interior
solid, keeping the shape: #4 goes +4.88 → +3.77, #5 goes +4.44 → +3.07. **Being hollow is
worth about 1.2 logit**, and constraining the search to guarantee it costs about as much
as it pays.

Why building beats carving: growth only ever creates neighbourhoods that the previous
step already approved, so structure accumulates. Carving starts from noise whose local
neighbourhoods are all wrong and can only delete, never fix them.

**`prune` does something, but less.** It deletes *regions*, not points: pick a point
on the outside of a dense cube, remove everything within a radius of it, keep the cut if
the logit improved — carving a stone rather than sieving sand. Deleting scattered points
buys nothing (an earlier version cut the 10% lowest-scoring points for +0.03), because a
per-point model reads each voxel's neighbourhood and scattering holes leaves those
neighbourhoods unchanged. Removing a region changes them, and leaves faces and edges, which
is what a surface scan is.

The bite has to be big: radius 0.05 m moved nothing, 0.10 m reached −4.96, 0.30 m reached
−0.64 with 281 of 16,384 points left. And it beats its controls at the small end — a random
subset of 830 points of the same cube scores −4.04 and a compact ball of 830 scores −4.19,
against −1.89 carved. At 5,429 points it is the other way round (carved −3.85, randomly
thinned −2.68), so most of the early gain is just "a sparser cloud scores better"; the
shape only starts paying once most of the stone is gone. Even so, −0.64 is a long way from
the gradient route's +3.1 and from a real chair's +4.8.

Two things to read it correctly. A voxel at occupancy 0 is not quite an empty voxel: it is
still in the sequence the attention runs over, just with null features. And the result of a
*segmentation* model is a texture, not an object — per-point supervision gives each point a
logit that depends on its own neighbourhood, so maximising the mean yields locally
class-like material spread through the cube rather than a silhouette.

### Interpretability: saliency

**Compute saliency** asks the service for one scalar per point about the focused object,
by one of the [four methods](#methods). It arrives as a scalar field and behaves like any
other — pick it in **Colour by**, get a ramp and a min/max range slider.

**One field per (method, object, class).** The attribute is named
`saliency_<method>_<object>[_c<class>]`, so switching method *adds* a scale rather than
overwriting the last one — comparing two attributions means having both on the scene at
once. Re-running the same combination replaces that one, which is what running it again
means. The Saliency block lists every field the scene carries with a **Colour by** button
each:

```
3 saliency fields
  integrated gradients · chair    object #3 · max 1.000 · 16:44:38   [Colour by]
  input × gradient · sofa         object #3 · max 1.000 · 16:44:36   [Colour by]
  integrated gradients · sofa     object #3 · max 1.000 · 16:44:35   [Colour by]
```

The scene goes out with the same `mask` marking the object, under
`request: "saliency"`, with the chosen class passed along as `target_class` in case the
method needs a target. Reply with

    saliency     float32  (N,)   one scalar per scene point
                 float32  (M,)   or just the masked points, in ascending index
                                 order; the rest of the scene reads as 0

#### Positive and negative

The field is **signed**: positive means the point pushed the model toward the class,
negative means it pushed away, zero means it did not matter. An absolute value would call
the last two the same thing, which is exactly the distinction an attribution exists to make.

Signed fields open on a **diverging ramp** — blue for *argues against*, grey for *no
opinion*, red for *argues for* — with the range **symmetric about zero**, because Potree
maps `[lo, hi]` linearly onto the ramp and an asymmetric range would put the neutral colour
somewhere other than zero. A **Centre on 0** button restores that after dragging. The two
poles are a validated pair (ΔE 19.2 protan, 29.0 normal against this surface), and the ramp
is generated by the same function the ablation frames use, so a map reads identically in
both places. Any field that spans zero gets this treatment, `normal_x` included.

It also opens on a **robust** range rather than the full one. Attribution is long-tailed:
on a real run the extremes were ±1.0 while the 98th percentile of magnitude was ±0.031, so
scaling to the extremes showed one grey cloud. The analysis records where the ramp should
open; the full span is still a drag away.

**Every scalar keeps its own ramp and its own range.** Setting `normal_x` to viridis leaves
a saliency field on diverging; the mapping is remembered per attribute for as long as the
scene stays open.

**What the scalar measures and how it is aggregated is entirely the service's business.**
The viewer makes no assumptions: it carries the numbers back, records their range, and
hands them to the colour pipeline. Both reply shapes are accepted, so a method that only
scores the object costs no more than one that scores the whole cloud.

`prediction`, `prediction_score` and every saliency field coexist happily — they are
separate attributes and any of them can be the active colour mode.

**Taking them off again.** Each field costs 8 bytes per point in the octree, so they are
worth clearing when you are done: **✕** on a row removes that one, **clear all** in the
block's header removes every analysis field the scene carries. Both rebuild the octree
without those columns — the same rewrite that adds them, run the other way — and prune the
records that described them, so nothing is left pointing at a field that no longer exists.
Removing the field the "latest" pointer referred to moves it to whatever survived.

Which fields count as removable comes from the scene's own records (`saliencyRuns`,
`prediction`), not from a name pattern: a scene knows what it was given because it wrote it
down, and a source field that happens to be called `prediction` is not the viewer's to
delete. Re-converting the scene also clears the lot.

---

## Commands

| Command | What it does |
| --- | --- |
| `npm run setup` | full bootstrap: install deps, build Potree, generate demo scene |
| `npm run serve` | start the viewer (`--port`, `--host`) |
| `npm run segmentation-example` | start the mock inference service on port 8500 |
| `npm run scan` | list mapped scenes and their conversion status |
| `npm run convert -- <scene-id>` | convert one scene (`--force`, `--grid N`, `--primary <field>`, `--instance-field <field>`, `--no-instances`) |
| `npm run convert -- --all` | convert everything |
| `npm run demo` | write synthetic demo scenes |
| `npm run build-viewer` | rebuild the vendored Potree bundle |
| `node tools/verify_octree.mjs <scene-id>` | decode a converted octree the way Potree does and check it against the source PCD |

Environment: `PCIT_SCENES_DIR`, `PCIT_CACHE_DIR`, `PORT`, `HOST`.

---

## Input formats

A scene is either a **`.pcd` file** or a **directory of `.npy` arrays**, one per field.
Both load through the same path, so everything downstream — field classification, the
octree, the object library, the interpretability tools — is unaware of the difference.

### PCD

All three PCL encodings are read natively in JS: `ascii`, `binary` and
`binary_compressed` (including the LZF decoder, cross-checked against reference liblzf).
Points with a non-finite coordinate — common in organised clouds — are dropped and
reported in the scene details panel.

### Directories of `.npy`

Any folder containing `coord.npy` is a scene. This is what Pointcept and similar
pipelines export for ScanNet, ScanNet200, S3DIS and friends:

```
scenes/scannet_subset/val/scene0011_00/
    coord.npy       float32 (N, 3)   ->  x, y, z
    color.npy       uint8   (N, 3)   ->  r, g, b        (becomes RGB colour)
    normal.npy      float32 (N, 3)   ->  normal_x/y/z   (three scalar fields)
    segment20.npy   int64   (N,)     ->  segment20      (categorical)
    segment200.npy  int64   (N,)     ->  segment200     (categorical)
    instance.npy    int64   (N,)     ->  instance       (drives the object library)
```

`coord`, `color` and `normal` get the names above; **any other array keeps its own
name**, with `_x/_y/_z` appended when it has several columns — so a dataset with extra
arrays loads without code changes. Multi-column arrays are de-interleaved into one
contiguous field each.

**Only the arrays that are there are used.** ScanNet's test split ships just
coord/color/normal with the labels withheld, and it loads fine: RGB and normals to colour
by, no class legend, no object library, and the interpretability panel says plainly that
the scene has no instance field.

The reader covers `.npy` v1/v2/v3 headers, little-endian numeric dtypes and both C and
Fortran order; `int64`/`uint64` come back as doubles, which hold point ids and labels
exactly. Every array read was checked element-for-element against numpy.

Files that carry both a packed `rgb` field *and* its unpacked `r`,`g`,`b` duplicates (some
exporters write both) get the duplicates dropped, after checking on a sample that they
really do match — that alone saved 24% of the octree size on a real 422k-point scan.
Integer fields that are not named like labels need 32 or fewer distinct values to be
treated as categorical, so things like voxel indices stay continuous instead of producing
a 200-entry legend.

---

## How the conversion works

`src/scene/convert.mjs` reads the PCD, classifies its fields, and hands a set of attributes to
`src/octree/write.mjs`, which writes a Potree 2.0 octree: `metadata.json`, `hierarchy.bin`
(22-byte breadth-first node records) and `octree.bin` (interleaved attributes per node).
Each node holds a grid-subsampled view of its subtree, so the viewer streams coarse
detail first.

Two encoding details are load-bearing, both dictated by Potree's decoder:

- **Generic scalars are written as `double`.** Potree only normalises an attribute into
  0..1 when its type is wider than 4 bytes, and the generic colour path assumes a
  normalised input. A `uint16` label would reach the shader raw and clamp to solid colour.
- **`classification` stays `uint8`.** Its shader path indexes a 256-entry LUT with the raw
  value, so it must *not* be normalised. Class values are remapped to a dense `0..N-1`
  index, which is why label ids like `10000` still work.

`tools/verify_octree.mjs` re-implements Potree's `parseHierarchy`, `createChildAABB` and
the decoder's position maths, then checks the result against the source PCD point by
point. Run it after touching the converter.

---

## Layout

```
scenes/          your scenes: .pcd files, or folders of .npy arrays  (untracked)
config/
  app.json       server, dataset roots, inference endpoint, conversion defaults
  <id>/classes.json   class names + colours, keyed by scene id
cache/           generated octrees, one folder per scene                (untracked)
examples/        reference segmentation service (documents the wire format)
tools/           viewer build, demo scenes, octree verifier

src/
  server.mjs     HTTP server: the API, SSE progress, Range-capable static files
  config.mjs     config/app.json + env + flags, merged over the defaults
  paths.mjs      where scenes, configs and the cache live

  io/            getting points off disk
    pcd.mjs        PCD reader (ascii / binary / binary_compressed)
    lzf.mjs        LZF decompressor for binary_compressed
    npy.mjs        NumPy .npy reader
    cloud.mjs      picks the reader; one shape out for either format

  octree/        the Potree 2.0 format itself
    write.mjs      builds and writes an octree
    read.mjs       reads one back into flat arrays

  scene/         a scene as the app understands it
    registry.mjs   discovery, ids, class configs
    fields.mjs     sorts raw fields into position / colour / scalar / categorical
    palette.mjs    colours for classes
    convert.mjs    source cloud -> octree + scene.json  (also the CLI)
    attributes.mjs adds scalar fields to an already-converted scene

  objects/       the object library
    instances.mjs  cuts objects out of a segmented scene
    resample.mjs   rescales one object to a target point density
    bake.mjs       merges placed objects back in, and detaches them

  inference/     talking to a segmentation service
    npbuffer.mjs   the binary wire format
    predict.mjs    segment the scene, fold labels back in
    saliency.mjs   per-point saliency for one object
    ceteris.mjs    sweep one object along X, Y or Z, one request

  workers/       thin worker_thread entry points, one per long job
    convert.mjs  bake.mjs  resample.mjs
    predict.mjs  saliency.mjs  ceteris.mjs

web/             front-end (vendor/potree is generated, not committed)
  js/app.js        scene browser, colouring, rendering controls
  js/instances.js  object library, placement, transforms, inspect and detach
  js/segmentation.js  the segmentation and interpretability tab
  js/util.js       DOM helpers, thumbnails, modal dialogs
```
