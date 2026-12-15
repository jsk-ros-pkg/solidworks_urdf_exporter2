import { viewer } from './dom.js';
import { applyPersistedColors } from './link-look.js';
import { openMassList, updateMassChip } from './mass-editor.js';
import { refreshMassHeat } from './mass-heatmap.js';
import { packageState } from './state.js';
import { buildJointRows } from './tree.js';
import {
  GLTFLoader, MTLLoader, OBJLoader, STLLoader, THREE, loadLinkFrameDae, mergeGeometries,
} from './three-setup.js';
// ---- screen recording: capture the whole tab (all UI + the keycast overlay)
// to a .webm via getDisplayMedia + MediaRecorder.  The browser asks "share
// this tab" once per recording (the required user gesture); after that it is
// hands-off.  Pairs with replay: Shift-click records a replay end to end. ------
export let _rec = null;                 // { recorder, chunks, stream } while recording
let _recStarting = false;        // guards the async gap before _rec is assigned
export async function startScreenRecording() {
  if (_rec || _recStarting) { return _rec; }   // already recording / share dialog open
  if (!navigator.mediaDevices?.getDisplayMedia || !window.MediaRecorder) {
    log(t('rec.unsupported'), 'err'); return null;
  }
  let stream;
  _recStarting = true;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: 30 }, audio: false });
  } catch { log(t('rec.cancelled'), 'wrn'); return null; }
  finally { _recStarting = false; }
  const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']
    .find(m => MediaRecorder.isTypeSupported(m)) || 'video/webm';
  const chunks = [];
  const recorder = new MediaRecorder(stream, { mimeType: mime });
  recorder.ondataavailable = e => { if (e.data.size) { chunks.push(e.data); } };
  recorder.onstop = () => {
    stream.getTracks().forEach(tr => tr.stop());
    const blob = new Blob(chunks, { type: mime });
    const pkg = (packageState.currentInfo?.name || 'sw2robot').replace(/[^\w.-]+/g, '_');
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `${pkg}-demo.webm`;
    document.body.appendChild(a); a.click(); a.remove();   // in-DOM click for Firefox
    URL.revokeObjectURL(url);
    log(t('rec.saved', { file: a.download, kb: Math.round(blob.size / 1024) }), 'ok');
  };
  // the browser's own "Stop sharing" chip ends the track -> finalise cleanly
  stream.getVideoTracks()[0].addEventListener('ended', stopScreenRecording);
  recorder.start();
  _rec = { recorder, chunks, stream };
  document.getElementById('record')?.classList.add('active');
  log(t('rec.on'), 'ok');
  return _rec;
}
export function stopScreenRecording() {
  if (!_rec) { return; }
  const r = _rec; _rec = null;
  document.getElementById('record')?.classList.remove('active');
  if (r.recorder.state !== 'inactive') { r.recorder.stop(); }  // onstop downloads
}

let compMetaGen = 0;     // only the newest /api/components answer is applied
let shownNotes = '';     // the build report last written to the log

// The last build's report (what it inferred or corrected on its own) goes to
// the log once per rebuild that changes it, as warnings.
function logBuildReport(notes) {
  const key = JSON.stringify(notes);
  if (key === shownNotes) { return; }
  shownNotes = key;
  for (const n of notes) { log(t('build.note', n), 'wrn'); }
}

let shownCompError = '';  // the /api/components failure last logged ('' = none since)

// GET /api/components, the per-link data the panels show; null when there is
// none.  Without an open package that is quiet; with one, a failure (a package
// file that cannot be read, the server's error) goes to the log as an error,
// once per distinct message (every edit refreshes this data), or the masses,
// colours and marks would just be missing.  `again` logs it even when it is the
// one last logged: the user asked for a panel this data fills.
export async function fetchComponents({ again = false } = {}) {
  let r;
  try {
    const resp = await fetch('/api/components');
    r = await resp.json();
    if (!resp.ok && !r?.error) { r = { error: `HTTP ${resp.status}` }; }
  } catch (e) {
    r = { error: e.message ?? String(e) };
  }
  if (!r.error) { shownCompError = ''; return r; }
  if (packageState.currentInfo && (again || r.error !== shownCompError)) {
    shownCompError = r.error;
    log(t('common.compFail', { e: r.error }), 'err');
  }
  return null;
}

// The per-link tables of the URDF the viewer shows: its mass-only links,
// masses, placeholder-mass links and mesh sizes, keyed by its link names.
// The one place they are stored -- from /api/components for the built robot,
// from /api/collapsed_preview_urdf for a variant's preview -- so the views
// that read them (mass total, heat map, tree) always speak about the robot
// on screen.
function setViewTables(r) {
  packageState.massOnlyLinks = new Set(r.mass_only ?? []);
  packageState.urdfMasses = r.urdf_masses ?? {};
  packageState.defaultMassLinks = r.default_mass_links ?? [];
  packageState.urdfMeshBytes = r.urdf_mesh_bytes ?? {};
  packageState.urdfMeshMissing = r.urdf_mesh_missing ?? [];
}

function repaintViewTables(r) {
  updateMassChip(r);
  refreshMassHeat();
}

// Show the tables of a URDF other than the built one (a variant preview).
// An /api/components answer still on its way is the built robot's: drop it.
export function showViewTables(r) {
  compMetaGen += 1;
  setViewTables(r);
  repaintViewTables(r);
}

export async function refreshCompMeta() {
  const gen = ++compMetaGen;
  const r = await fetchComponents();
  if (gen !== compMetaGen) { return; }   // a later call superseded this one
  if (r) {
    packageState.compMeta = r.links ?? {};
    packageState.linkColors = r.colors ?? {};   // keyed by viewer link name (composed too)
    applyPersistedColors();     // meta may arrive after geometry-loaded
    packageState.excludedList = r.excluded ?? [];
    setViewTables(r);
    // `mirror_limbs:` entries, so a link panel knows whether THIS link
    // already generates the limb on the other side
    packageState.mirrorLimbs = r.mirror_limbs ?? [];
    // joints whose joints.yaml mimic is on a ring the build dropped
    packageState.mimicRings = r.mimic_rings ?? {};
    packageState.buildReport = r.build_report ?? [];
    logBuildReport(packageState.buildReport);
    repaintViewTables(r);
    const chip = document.getElementById('exclchip');
    chip.style.display = packageState.excludedList.length ? '' : 'none';
    chip.textContent = t('excl.chip', { n: packageState.excludedList.length });
    chip.title = packageState.excludedList.join('\n') + '\n' + t('excl.restoreAll');
    // keep an open mass-editor popup in sync with mass-only / material edits
    // made from the main panel (both read the same /api/components data)
    if (document.getElementById('masslist')) { openMassList(); }
    // the tree rows show frame-only / mass-only / review state from this
    // data; a load draws them when the meshes arrive, which may be BEFORE
    // this answer, so redraw them now or they keep the previous state
    if (viewer.robot) { buildJointRows(viewer.robot); }
  }
}

// ---- centre loading bar --------------------------------------------------
const loadbarEl = document.getElementById('loadbar');
let loadbarTimer = null;

export function showLoadbar(text, { indet = false, delay = 0 } = {}) {
  clearTimeout(loadbarTimer);
  const show = () => {
    loadbarEl.querySelector('.lb-text').textContent = text;
    loadbarEl.querySelector('.lb-sub').textContent = '';
    // a plain loadbar has no stage checklist / log tail -- hide any left over
    // from a previous unified-progress run so it doesn't bleed through
    loadbarEl.querySelector('.lb-stages').style.display = 'none';
    loadbarEl.querySelector('.lb-log').style.display = 'none';
    clearProgressStop();          // a plain loadbar carries no cancel control
    loadbarEl.classList.toggle('indet', indet);
    if (indet) { loadbarEl.querySelector('.lb-fill').style.width = '30%'; }
    loadbarEl.style.display = 'block';
  };
  if (delay) { loadbarTimer = setTimeout(show, delay); }
  else { show(); }
}

function updateLoadbar(frac, sub, text) {
  if (loadbarEl.style.display === 'none') { return; }
  if (text != null) {
    loadbarEl.querySelector('.lb-text').textContent = text;
  }
  if (frac != null) {
    loadbarEl.classList.remove('indet');
    loadbarEl.querySelector('.lb-fill').style.width =
      `${Math.round(frac * 100)}%`;
  }
  if (sub != null) { loadbarEl.querySelector('.lb-sub').textContent = sub; }
}

export function hideLoadbar() {
  clearTimeout(loadbarTimer);
  loadbarTimer = null;
  clearProgressStop();
  loadbarEl.style.display = 'none';
}

// ---- unified progress: one bar + per-stage checklist + log tail (issue #21)
// Extract / export / limit-sweep all report into the server's single _prog
// object (GET /api/progress); renderProgress paints it into #loadbar and
// pollProgress drives one poll loop, resolving with the job's result.
const PROG_STAGE_KEY = {
  'connect SolidWorks': 'prog.s.connect',
  'extract assembly': 'prog.s.extract',
  'export meshes': 'prog.s.meshes',
  'build package': 'prog.s.build',
  'load model': 'prog.s.load',
  'sweep joints': 'prog.s.sweep',
  'collision': 'prog.s.collision',
  'convert meshes': 'prog.s.convert',
  'package + zip': 'prog.s.zip',
};
function stageLabel(name) {
  const k = PROG_STAGE_KEY[name];
  return k ? t(k) : name;
}
export function renderProgress(st) {
  loadbarEl.style.display = 'block';
  const q = s => loadbarEl.querySelector(s);
  // once stop is pressed, show a clear "cancelling" state until the job ends
  // (a step already running -- e.g. a CoACD part -- has to finish first)
  const cancelling = progressCancelling && st.running;
  q('.lb-text').textContent = cancelling ? t('prog.cancelling')
    : (st.label ? stageLabel(st.label) : t('prog.working'));
  if (cancelling || st.frac == null) {
    loadbarEl.classList.add('indet');
    q('.lb-fill').style.width = '30%';
  } else {
    loadbarEl.classList.remove('indet');
    q('.lb-fill').style.width = `${Math.round(st.frac * 100)}%`;
  }
  q('.lb-sub').textContent = st.sub || '';
  const stagesEl = q('.lb-stages');
  if (st.stages && st.stages.length) {
    stagesEl.style.display = 'block';
    stagesEl.replaceChildren();
    for (const s of st.stages) {
      const row = document.createElement('div');
      row.className = 'lb-stage ' + s.state;
      const ico = s.state === 'done' ? '✓' : s.state === 'active' ? '▸' : '○';
      const sp = document.createElement('span');
      sp.className = 'lb-ico'; sp.textContent = ico;
      row.append(sp, document.createTextNode(stageLabel(s.name)));
      stagesEl.append(row);
    }
  } else {
    stagesEl.style.display = 'none';
  }
  const logEl = q('.lb-log');
  const lines = st.log || [];
  if (lines.length) {
    logEl.style.display = 'block';
    logEl.replaceChildren();
    for (const ln of lines.slice(-8)) {
      const d = document.createElement('div');
      d.textContent = ln;
      logEl.append(d);
    }
  } else {
    logEl.style.display = 'none';
  }
}
let progressPoll = null;
// Poll /api/progress until the job ends.  onTick(st) runs each poll (e.g. to
// stream log lines into the console).  Resolves {result, cancelled}; rejects on
// a job error.  intervalMs defaults to 400.
export function pollProgress({ onTick, intervalMs = 400 } = {}) {
  return new Promise((resolve, reject) => {
    if (progressPoll) { clearInterval(progressPoll); }
    progressPoll = setInterval(async () => {
      let st;
      try { st = await (await fetch('/api/progress')).json(); }
      catch { return; }                         // transient: keep polling
      renderProgress(st);
      if (onTick) { try { onTick(st); } catch (_e) { /* non-fatal */ } }
      if (st.done) {
        clearInterval(progressPoll); progressPoll = null;
        if (st.error) { reject(new Error(st.error)); }
        else { resolve({ result: st.result, cancelled: !!st.cancelled }); }
      }
    }, intervalMs);
  });
}
// Shared cancel control on the unified panel: a cancellable job registers a stop
// callback (extract, collision preview); the #lbstop button runs it.  showLoadbar
// / hideLoadbar clear it, so it only shows while a cancellable job owns the panel.
const lbStop = document.getElementById('lbstop');
let progressStopFn = null;
let progressCancelling = false;      // stop pressed, job winding down
export function setProgressStop(fn) {
  progressStopFn = fn;
  progressCancelling = false;
  if (lbStop) { lbStop.disabled = false; lbStop.style.display = 'inline-block'; }
}
function clearProgressStop() {
  progressStopFn = null;
  progressCancelling = false;
  if (lbStop) { lbStop.style.display = 'none'; }
}
lbStop?.addEventListener('click', () => {
  if (!progressStopFn) { return; }
  lbStop.disabled = true;                    // one press; the job ends on its own
  // some steps can't stop instantly (CoACD is atomic per part), so show a clear
  // "cancelling" state right away rather than leaving the panel looking frozen
  progressCancelling = true;
  progressStopFn();
});

// ---- mesh loading with per-file progress -------------------------------
export const meshStats = { want: 0, done: 0, fail: 0 };
function meshTick(name, ok, detail) {
  if (ok) { meshStats.done += 1; } else { meshStats.fail += 1; }
  const i = meshStats.done + meshStats.fail;
  log(t('mesh.tick', { i, n: meshStats.want, mark: ok ? '✓' : '✗', name,
                       detail: detail ? ' — ' + detail : '' }),
      ok ? '' : 'err');
  statusEl.textContent = t('mesh.status', { i, n: meshStats.want,
    fail: meshStats.fail ? t('mesh.statusFail', { n: meshStats.fail }) : '' });
  updateLoadbar(i / (meshStats.want || 1),
                t('mesh.barText', { i, n: meshStats.want, name }),
                t('mesh.barSub'));
}

// glTF defaults missing metalness to 1. With no environment map, fully
// metallic CAD parts lose their diffuse colour. Keep the existing override
// for metalness 1 and preserve partial metalness. Use Lambert for non-metals
// so the camera headlight does not add a white specular highlight across
// flat faces.
//
// Trimesh writes CAD colour values as sRGB, although glTF base colour factors
// and vertex colours are defined as linear. Decode only trimesh assets.
// Process shared materials and colour attributes once before caching the
// scene, so repeat loads clone the already-corrected appearance.
function _unmetal(gltf) {
  const decode = /trimesh/i.test(gltf.asset?.generator ?? '');
  const materials = new Map();
  const colours = new Map();
  const decodedGeometries = new Set();
  const rgb = new THREE.Color();

  function cadMaterial(material) {
    if (materials.has(material)) return materials.get(material);
    if (decode) material.color?.convertSRGBToLinear();

    let result = material;
    if (material.isMeshStandardMaterial) {
      if (material.metalness === 1) material.metalness = 0;
      if (material.metalness === 0) {
        result = new THREE.MeshLambertMaterial();
        THREE.Material.prototype.copy.call(result, material);
        result.color.copy(material.color);
        result.map = material.map;
        result.emissive.copy(material.emissive);
        result.emissiveMap = material.emissiveMap;
        result.emissiveIntensity = material.emissiveIntensity;
        result.flatShading = material.flatShading;
      }
    }
    materials.set(material, result);
    return result;
  }

  gltf.scene.traverse(o => {
    if (o.material) {
      o.material = Array.isArray(o.material)
        ? o.material.map(cadMaterial) : cadMaterial(o.material);
    }
    const geometry = o.geometry;
    if (!decode || !geometry || decodedGeometries.has(geometry)) return;
    decodedGeometries.add(geometry);
    const colour = geometry.getAttribute('color');
    if (!colour) return;
    if (!colours.has(colour)) {
      const values = new Float32Array(colour.count * colour.itemSize);
      for (let i = 0; i < colour.count; i++) {
        // Getters normalize integer components and handle interleaved data.
        rgb.setRGB(colour.getX(i), colour.getY(i), colour.getZ(i))
          .convertSRGBToLinear();
        const offset = i * colour.itemSize;
        rgb.toArray(values, offset);
        if (colour.itemSize === 4) values[offset + 3] = colour.getW(i);
      }
      colours.set(colour, new THREE.BufferAttribute(values, colour.itemSize));
    }
    geometry.setAttribute('color', colours.get(colour));
  });
  return gltf.scene;
}

// urdf-loader assigns the visual material only when the mesh callback returns
// a single Mesh, so a mesh that loads as a Group (3DXML, glTF, COLLADA) keeps
// its embedded look.  Apply the explicit URDF colour to such a visual's child
// meshes after loading, leaving the cached object and its materials intact.
// The materials made here belong to one robot: the previous robot's are
// disposed when the next robot's are applied (three.js uploads a disposed
// material again should the reload cover still draw it for a frame).
let groupVisualMaterials = [];

export function applyGroupVisualColors(robot) {
  const made = [];
  robot?.traverse(visual => {
    if (!visual.isURDFVisual) return;
    const node = visual.urdfNode;
    const local = node?.querySelector(':scope > material');
    if (!local) return;
    // urdf-loader adds the loaded object as the visual's only child
    const loaded = visual.children[0];
    if (!loaded || loaded.isMesh) return;
    const name = local.getAttribute('name');
    const named = name && Array.from(node.closest('robot').children)
      .findLast(child => child.localName === 'material' && child.getAttribute('name') === name);
    const value = (named || local).querySelector(':scope > color')?.getAttribute('rgba');
    const rgba = value?.trim().split(/\s+/).map(Number);
    if (rgba?.length !== 4 || !rgba.every(Number.isFinite)) return;

    // CAD instance RGB is sRGB like the embedded 3DXML colours. Alpha is linear.
    const [r, g, b, opacity] = rgba.map(v => Math.min(1, Math.max(0, v)));
    const color = new THREE.Color().setRGB(r, g, b).convertSRGBToLinear();
    loaded.traverse(child => {
      if (!child.isMesh) return;
      const override = source => {
        const material = new THREE.MeshLambertMaterial({
          color,
          opacity,
          transparent: opacity < 1,
          depthWrite: opacity >= 1,
          side: source.side,
          flatShading: source.flatShading,
        });
        made.push(material);
        return material;
      };
      child.material = Array.isArray(child.material)
        ? child.material.map(override) : override(child.material);
    });
  });
  for (const material of groupVisualMaterials) material.dispose();
  groupVisualMaterials = made;
}

// NOTE: the element property is loadMeshFunc (NOT the loader's loadMeshCb)
// meshCache: a rebuild after a joint edit only changes the URDF, never the
// meshes -- serve repeat loads from memory (clone) so the reload is instant.
// The /pkg/<file> path is the same in every package and across extracts, so
// an entry is only reused while the server says the path is still the same
// file (meshIdentity); otherwise it is replaced.  Both maps hold one entry per
// path of the open package and are emptied when another package opens.
const meshCache = new Map();      // path -> { id, obj }
const objSidecars = new Map();    // path -> { id, text, url, shaded, failed }
let meshPackage = null;
let pendingIdentities = null;

function fetchMeshIdentities(batch) {
  fetch('/api/mesh_versions', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ paths: [...batch.keys()] }),
  }).then(async resp => {
    const r = await resp.json();
    if (!resp.ok || r.error) throw new Error(r.error ?? `HTTP ${resp.status}`);
    if (r.package !== meshPackage) {
      meshCache.clear();
      objSidecars.clear();
      meshPackage = r.package;
    }
    for (const [path, waiters] of batch) {
      const version = r.versions[path];
      const id = version ? `${r.package}\n${version}` : null;
      for (const w of waiters) w.resolve({ id, version });
    }
  }).catch(error => {
    for (const waiters of batch.values()) for (const w of waiters) w.reject(error);
  });
}

// Which file a mesh path names now: one request for all the meshes a URDF
// load asks for (urdf-loader asks for them in one synchronous pass).
function meshIdentity(path) {
  if (packageState.dropMode) {
    return Promise.resolve({ id: `drop\n${path}`, version: null });
  }
  const pathname = new URL(path, location.href).pathname;
  if (!pendingIdentities) {
    pendingIdentities = new Map();
    const batch = pendingIdentities;
    setTimeout(() => { pendingIdentities = null; fetchMeshIdentities(batch); }, 0);
  }
  return new Promise((resolve, reject) => {
    const waiters = pendingIdentities.get(pathname) ?? [];
    waiters.push({ resolve, reject });
    pendingIdentities.set(pathname, waiters);
  });
}

function withVersion(url, version) {
  if (!version) return url;
  return url + (url.includes('?') ? '&' : '?') + 'v=' + encodeURIComponent(version);
}

function flatObjMesh(group) {
  // A single Mesh lets urdf-loader apply inline and named URDF materials.
  group.updateMatrixWorld(true);
  const geometries = [];
  group.traverse(node => {
    if (!node.isMesh || !node.geometry) return;
    const geometry = node.geometry.clone();
    geometry.applyMatrix4(node.matrixWorld);
    for (const key of Object.keys(geometry.attributes)) {
      if (key !== 'position' && key !== 'normal') geometry.deleteAttribute(key);
    }
    if (!geometry.attributes.normal) geometry.computeVertexNormals();
    geometries.push(geometry);
  });
  const merged = geometries.length === 1 ? geometries[0]
    : geometries.length > 1 ? mergeGeometries(geometries, false) : null;
  return merged && new THREE.Mesh(merged,
    new THREE.MeshPhongMaterial({ color: 0x999999 }));
}

function splitObjMaterialGroups(loaded) {
  // OBJLoader supplies unindexed geometry. Give each material its own mesh
  // so the editor can tint, restore and inspect it like the other meshes.
  const grouped = [];
  loaded.traverse(node => {
    if (node.isMesh && Array.isArray(node.material)) grouped.push(node);
  });
  for (const node of grouped) {
    for (const { start, count, materialIndex } of node.geometry.groups) {
      const geometry = new THREE.BufferGeometry();
      for (const [key, attribute] of Object.entries(node.geometry.attributes)) {
        const { array, itemSize, normalized } = attribute;
        geometry.setAttribute(key, new THREE.BufferAttribute(
          array.slice(start * itemSize, (start + count) * itemSize), itemSize, normalized));
      }
      const mesh = node.clone(false);
      mesh.geometry = geometry;
      mesh.material = node.material[materialIndex];
      node.parent.add(mesh);
    }
    node.removeFromParent();
  }
  return loaded;
}

// MTL statements that name a texture file (MTLLoader lower-cases the key).
const MTL_TEXTURE_KEY = /^(map_\w+|bump|disp|decal|refl|norm)$/i;
// A URL with a scheme (http:, https:, data:, ...) or a protocol-relative one
// (`//host`, or `\\host`, which browsers read the same way) leaves the
// package; MTLLoader hands such a URL to the texture loader unchanged.
const ABSOLUTE_URL = /^(?:[a-z][a-z0-9+.-]*:|[\\/]{2})/i;

function localMtlText(text, url) {
  // An MTL comes with the robot package; a texture map that points at another
  // host would make the editor fetch from it.  Leave such a map out and keep
  // the relative ones, which resolve next to the MTL.
  return text.split(/\r?\n/).filter(line => {
    const [key, ...values] = line.trim().split(/\s+/);
    if (!MTL_TEXTURE_KEY.test(key ?? '') || !values.some(v => ABSOLUTE_URL.test(v))) {
      return true;
    }
    console.warn(`Ignoring an MTL texture map with an absolute URL in ${url}: ${line.trim()}`);
    return false;
  }).join('\n');
}

function mtlFailed(sidecar, error) {
  // The OBJ itself loaded, so its flat mesh stays; report the MTL once per
  // sidecar as one more failed mesh item, so the load log and status show it.
  if (sidecar.failed) return;
  sidecar.failed = true;
  const detail = error?.message ?? String(error);
  console.warn(`Could not use the MTL ${sidecar.url}; keeping the flat OBJ mesh:`, error);
  meshStats.want += 1;
  meshTick(sidecar.url.split('/').pop(), false, detail);
}

// The one way a cached mesh becomes a placed copy: Object3D.clone(true) copies
// nodes but shares materials, and a colour or dim painted on one placement must
// stay on that placement, so every copy gets its own materials.
export function placeMeshInstance(cached) {
  const instance = cached.clone(true);
  instance.traverse(node => {
    if (!node.isMesh) return;
    node.material = Array.isArray(node.material)
      ? node.material.map(m => m.clone())
      : node.material.clone();
  });
  return instance;
}

function useObjSidecar(flat, sidecar, manager) {
  // urdf-loader synchronously attaches the flat mesh inside its callback.
  // Its parent carries the source XML for this particular mesh placement,
  // which can differ even when another visual shares the same OBJ path.
  const visual = flat.parent;
  if (visual?.urdfNode?.localName !== 'visual'
      || [...visual.urdfNode.children].some(child => child.localName === 'material')) return;
  const apply = shaded => {
    flat.removeFromParent();
    visual.add(placeMeshInstance(shaded));
  };
  if (sidecar.shaded) {
    apply(sidecar.shaded);
    return;
  }
  if (sidecar.failed) return;
  // FileLoader coalesces matching URLs, possibly across loading managers.
  // This placement must count its MTL even when another request owns the fetch.
  const finish = () => manager.itemEnd(sidecar.url);
  manager.itemStart(sidecar.url);
  new THREE.FileLoader(manager).load(sidecar.url, text => {
    try {
      if (!sidecar.shaded) {
        const base = THREE.LoaderUtils.extractUrlBase(sidecar.url);
        const materials = new MTLLoader(manager).parse(localMtlText(text, sidecar.url), base);
        const shaded = new OBJLoader().setMaterials(materials).parse(sidecar.text);
        sidecar.shaded = splitObjMaterialGroups(shaded);
        sidecar.text = null;
      }
      apply(sidecar.shaded);
    } catch (error) {
      mtlFailed(sidecar, error);
    } finally {
      finish();
    }
  }, undefined, error => {
    mtlFailed(sidecar, error);
    finish();
  });
}

viewer.loadMeshFunc = (path, manager, done) => {
  const clean = path.split('?')[0];
  const name = clean.split('/').pop();
  const lower = clean.toLowerCase();
  // NEVER hand urdf-loaders a null object on failure: it calls .traverse() on
  // whatever we pass and a single null halts the ENTIRE model load.  A bad mesh
  // becomes an empty Group so the rest of the robot keeps loading.  Wrap done()
  // too, so a throw deeper in the loader can't take the whole load down either.
  const safeDone = obj => { try { done(obj); } catch (e) { /* keep loading */ } };
  meshStats.want += 1;
  const fail = err => {
    meshTick(name, false, err?.message ?? String(err));
    safeDone(new THREE.Group());      // empty placeholder, not null
  };
  // keep the loading manager open while the identity is asked for, so a
  // geometry-loaded event cannot fire before this mesh is placed
  const token = path + '#identity';
  manager.itemStart(token);
  meshIdentity(path).then(({ id, version }) => {
    loadIdentifiedMesh(path, clean, name, lower, id, version, manager, safeDone, fail);
  }, fail).finally(() => manager.itemEnd(token));
};

function loadIdentifiedMesh(path, clean, name, lower, id, version, manager, safeDone, fail) {
  const show = cached => {
    const instance = placeMeshInstance(cached);
    safeDone(instance);
    const sidecar = objSidecars.get(path);
    if (sidecar?.id === id) useObjSidecar(instance, sidecar, manager);
  };
  const hit = meshCache.get(path);
  if (id && hit?.id === id) {
    meshStats.done += 1;
    show(hit.obj);
    return;
  }
  if (hit) meshCache.delete(path);
  if (objSidecars.get(path)?.id !== id) objSidecars.delete(path);
  const ok = obj => {
    if (id) meshCache.set(path, { id, obj });
    meshTick(name, true);
    show(obj);
  };
  const url = withVersion(path, version);
  if (lower.endsWith('.3dxml')) {
    const glb = packageState.dropMode ? path : withVersion(path + '?glb=1', version);
    new GLTFLoader(manager).load(glb, g => ok(_unmetal(g)), null, fail);
  } else if (lower.endsWith('.glb') || lower.endsWith('.gltf')) {
    new GLTFLoader(manager).load(url, g => ok(_unmetal(g)), null, fail);
  } else if (lower.endsWith('.stl')) {
    new STLLoader(manager).load(url, geom => ok(new THREE.Mesh(geom,
      new THREE.MeshPhongMaterial({ color: 0x999999 }))), null, fail);
  } else if (lower.endsWith('.dae')) {
    loadLinkFrameDae(url, manager, ok, fail);
  } else if (lower.endsWith('.obj')) {
    new THREE.FileLoader(manager).load(url, text => {
      try {
        const parsed = new OBJLoader().parse(text);
        const flat = flatObjMesh(parsed);
        if (!flat) { fail(new Error(t('mesh.unsupported'))); return; }
        // The writer emits one sibling mtllib. Resolve its name relative to
        // the mesh while keeping unrelated paths out of the fallback lookup.
        const library = parsed.materialLibraries[0]?.trim();
        if (library && !/[/\\:]/.test(library) && /\.mtl$/i.test(library)) {
          const mtl = clean.slice(0, clean.lastIndexOf('/') + 1)
            + encodeURIComponent(library);
          // Placements that ask before the first load finishes load the
          // OBJ again; keep one sidecar so its MTL is read (and reported) once.
          if (objSidecars.get(path)?.id !== id) {
            objSidecars.set(path, { id, text, url: mtl, shaded: null });
          }
        }
        ok(flat);
      } catch (error) {
        fail(error);
      }
    }, null, fail);
  } else {
    fail(new Error(t('mesh.unsupported')));
  }
}
