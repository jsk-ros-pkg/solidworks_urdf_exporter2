import { queueEdit } from './edit-queue.js';
import { escAttr, markHelper } from './bootstrap.js';
import { pickHit } from './camera-reroot.js';
import { shownUrdfUrl, takeBuiltColliders } from './colliders.js';
import { viewer } from './dom.js';
import { keepPanelState } from './panel-state.js';
import { refreshHistory } from './root-frame.js';
import { op } from './session-log.js';
import { packageState, selectionState } from './state.js';
import {
  GLTFLoader, OBJLoader, STLLoader, THREE, TransformControls, loadLinkFrameDae,
} from './three-setup.js';
// ===== per-link collision geometry (joints.yaml `collision:`) ===============
// The link panel's "Collision" section: the link's collision SOURCE (mesh /
// hull / CoACD / a file / none) and its primitives (box, cylinder, sphere,
// capsule in the LINK frame), which replace or add to that source.  Each
// primitive is drawn in the 3D view under its link -- the link's own frame, so
// its local transform IS the config's xyz/rpy -- and edited with a
// TransformControls gizmo or the numeric fields.  Every change is one POST to
// /api/set_collision: validated server-side, one undo step, URDF rebuilt.
// Collision geometry does not change the visual, so no robot reload is needed.
//
// Units: the config is metres / radians; the panel shows millimetres / degrees.

const MM = 1000;
const DEG = 180 / Math.PI;
const PRIM_COLOR = 0xff9f1a;        // orange: distinct from the red self-hit tint
const PRIM_SELECTED_COLOR = 0x3fd0ff;
const SOURCE_COLOR = 0x2ec4b6;      // teal: a configured hull / CoACD / file mesh
// the comment the exporter puts in a configured <collision> (exporter.collision)
const CONFIG_MARKER = 'sw2robot: collision from joints.yaml';
const SOURCE_MODES = ['hull', 'coacd', 'file'];
const PRIM_OPACITY = 0.32;
const SPHERE_SEGMENTS = [24, 16];
const ROUND_SEGMENTS = 24;
const CAPSULE_CAP_SEGMENTS = 8;
const NEW_PRIM_SIZE_M = 0.01;       // a new primitive's size (1 cm)
const DEFAULT_LINE_OFFSET_MM = [20, 0, 0];
const DEFAULT_ARRAY_COUNT = 4;
const DEFAULT_ARC_ANGLE_DEG = 90;
const DEFAULT_FIT_COUNT = 12;
const DEFAULT_FIT_SEGMENTS = 4;
const DEFAULT_FIT_MAX_ERROR_MM = 2;
const DEFAULT_REGION_RADIUS_MM = 20;
const SNAP_TRANSLATE_M = 0.001;
const SNAP_ROTATE_DEG = 15;
const NUM_DIGITS = 3;
const ROTATION_EPS = 1e-9;          // rad: below this the gizmo did not turn it

export const collState = {
  data: null,            // /api/collision_config payload
  shown: false,          // the toolbar toggle: draw every link's primitives
  link: null,            // the link whose panel is mounted
  draft: null,           // that link's entry while it is edited
  sel: null,             // index of the selected primitive in draft.primitives
  tc: null,              // TransformControls of the selected primitive
  gizmoMode: 'translate',
  groups: {},            // link -> THREE.Group of its primitives (by index)
  sources: {},           // link -> THREE.Group of its hull / CoACD / file mesh
  urdfLinks: {},         // link -> its <link> element in the built URDF
  urdfUrl: null,         // the URL urdfLinks were read from
  pickArmed: false,      // the next click on the link sets the fit region
  region: null,          // {center: [x, y, z] link frame (m), radius (m)}
  fit: { method: 'spheres', by: 'count', count: DEFAULT_FIT_COUNT,
         segments: DEFAULT_FIT_SEGMENTS, maxErrMm: DEFAULT_FIT_MAX_ERROR_MM,
         radiusMm: DEFAULT_REGION_RADIUS_MM },
  array: { kind: 'line', count: DEFAULT_ARRAY_COUNT,
           offsetMm: [...DEFAULT_LINE_OFFSET_MM], pointMm: [0, 0, 0],
           axis: [0, 0, 1], angleDeg: DEFAULT_ARC_ANGLE_DEG },
  container: null,       // the panel's element
};

// ---- maths -----------------------------------------------------------------
function rpyToQuat(r, p, y) {      // URDF rpy = extrinsic XYZ = Euler 'ZYX'
  return new THREE.Quaternion().setFromEuler(new THREE.Euler(r, p, y, 'ZYX'));
}
function quatToRpy(q) {
  const e = new THREE.Matrix4().makeRotationFromQuaternion(q).elements;
  const r00 = e[0], r10 = e[1], r20 = e[2], r21 = e[6], r22 = e[10];
  return [Math.atan2(r21, r22), Math.atan2(-r20, Math.hypot(r00, r10)),
          Math.atan2(r10, r00)];
}
const round = v => Number(Number(v).toFixed(9));
const clone = o => JSON.parse(JSON.stringify(o));

function emptyEntry(meta) {
  return { mode: meta?.default_mode ?? 'mesh', primitives: [],
           combine: meta?.default_combine ?? 'replace' };
}
function entryOf(link) {
  const e = collState.data?.links?.[link]?.entry;
  const out = { ...emptyEntry(collState.data), ...(e ? clone(e) : {}) };
  out.primitives = out.primitives ?? [];
  return out;
}
// the entry as the config stores it: defaults left out
function cleanEntry(d) {
  const out = {};
  const prims = d.primitives ?? [];
  const replaced = prims.length && d.combine === 'replace';
  if (d.mode && d.mode !== collState.data.default_mode && !replaced) {
    out.mode = d.mode;
  }
  if (out.mode === 'file') { out.file = d.file ?? ''; }
  if (out.mode === 'coacd') { out.coacd = d.coacd ?? { quality: 'balanced' }; }
  if (prims.length) {
    out.combine = d.combine;
    out.primitives = prims;
  }
  return Object.keys(out).length ? out : null;
}
function uniqueName(base, taken) {
  let i = 0;
  while (taken.has(`${base}_${i}`)) { i += 1; }
  return `${base}_${i}`;
}

// ---- 3D overlay --------------------------------------------------------------
function primGeometry(p) {
  let g;
  if (p.type === 'box') {
    g = new THREE.BoxGeometry(...p.size);
  } else if (p.type === 'sphere') {
    g = new THREE.SphereGeometry(p.radius, ...SPHERE_SEGMENTS);
  } else if (p.type === 'cylinder') {
    g = new THREE.CylinderGeometry(p.radius, p.radius, p.length, ROUND_SEGMENTS);
    g.rotateX(Math.PI / 2);                     // three.js Y axis -> URDF Z
  } else {
    g = new THREE.CapsuleGeometry(p.radius, p.length, CAPSULE_CAP_SEGMENTS,
                                  ROUND_SEGMENTS);
    g.rotateX(Math.PI / 2);
  }
  return g;
}
function styled(geo, color) {
  const fill = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
    color, transparent: true, opacity: PRIM_OPACITY, depthWrite: false }));
  fill.renderOrder = 998;
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(geo, 30),
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9 }));
  edges.renderOrder = 998;
  return [fill, edges];
}
function primObject(p, selected) {
  const pose = new THREE.Group();
  pose.position.set(...(p.xyz ?? [0, 0, 0]));
  pose.quaternion.copy(rpyToQuat(...(p.rpy ?? [0, 0, 0])));
  pose.add(...styled(primGeometry(p),
                     selected ? PRIM_SELECTED_COLOR : PRIM_COLOR));
  pose.userData.collPrim = p.name;
  markHelper(pose);
  return pose;
}
// the configured hull / CoACD / file meshes of a link, as the built URDF has
// them (marked <collision> elements), loaded into `grp` in the source style
function addSourceMeshes(link, grp) {
  const urdfUrl = collState.urdfUrl;
  const node = collState.urdfLinks?.[link];
  if (!urdfUrl || !node) { return; }
  const base = new URL(urdfUrl, location.href);
  for (const col of node.children) {
    if (col.tagName !== 'collision') { continue; }
    const marked = [...col.childNodes].some(n =>
      n.nodeType === Node.COMMENT_NODE && n.textContent.includes(CONFIG_MARKER));
    const file = col.querySelector('geometry > mesh')?.getAttribute('filename');
    if (!marked || !file || file.includes('://')) { continue; }
    const url = new URL(file, base).pathname + `?v=${Date.now()}`;
    const o = col.querySelector('origin');
    const holder = new THREE.Group();
    const xyz = (o?.getAttribute('xyz') ?? '0 0 0').trim().split(/\s+/).map(Number);
    const rpy = (o?.getAttribute('rpy') ?? '0 0 0').trim().split(/\s+/).map(Number);
    holder.position.set(...xyz);
    holder.quaternion.copy(rpyToQuat(...rpy));
    grp.add(holder);
    const place = obj => {
      obj.updateMatrixWorld(true);
      obj.traverse(m => {
        if (!m.isMesh || !m.geometry) { return; }
        const g = m.geometry.clone();
        g.applyMatrix4(m.matrixWorld);
        holder.add(...styled(g, SOURCE_COLOR));
      });
      markHelper(holder);
      viewer.redraw?.();
    };
    const fail = e => log(t('coll.sourceFail', { file, e: e?.message ?? e }), 'wrn');
    const lower = file.toLowerCase();
    if (lower.endsWith('.stl')) {
      new STLLoader().load(url, g => place(new THREE.Mesh(g)), null, fail);
    } else if (lower.endsWith('.glb') || lower.endsWith('.gltf')) {
      new GLTFLoader().load(url, g => place(g.scene), null, fail);
    } else if (lower.endsWith('.3dxml')) {
      new GLTFLoader().load(url + '&glb=1', g => place(g.scene), null, fail);
    } else if (lower.endsWith('.dae')) {
      loadLinkFrameDae(url, undefined, place, fail);
    } else if (lower.endsWith('.obj')) {
      new OBJLoader().load(url, place, null, fail);
    }
  }
}
function disposeGroup(grp) {
  grp.parent?.remove(grp);
  grp.traverse(o => { o.geometry?.dispose?.(); o.material?.dispose?.(); });
}
export function renderCollisionOverlay() {
  detachGizmo();
  for (const grp of Object.values(collState.groups)) { disposeGroup(grp); }
  for (const grp of Object.values(collState.sources)) { disposeGroup(grp); }
  collState.groups = {};
  collState.sources = {};
  const robot = viewer.robot;
  if (!robot || !collState.data) { viewer.redraw?.(); return; }
  const links = new Set(Object.keys(collState.data.links));
  if (collState.link) { links.add(collState.link); }
  for (const link of links) {
    const lo = robot.links?.[link];
    if (!lo) { continue; }
    const editing = link === collState.link && collState.draft;
    const entry = editing ? collState.draft : entryOf(link);
    const saved = entryOf(link);       // what the built URDF already carries
    const source = SOURCE_MODES.includes(saved.mode)
      && !(saved.primitives.length && saved.combine === 'replace');
    if (!entry.primitives?.length && !source) { continue; }
    const visible = collState.shown || link === collState.link;
    const grp = new THREE.Group();
    grp.name = `collision-primitives:${link}`;
    entry.primitives.forEach((p, i) => {
      grp.add(primObject(p, editing && i === collState.sel));
    });
    grp.visible = visible;
    markHelper(grp);
    lo.add(grp);
    collState.groups[link] = grp;
    if (source) {
      const src = new THREE.Group();
      src.name = `collision-source:${link}`;
      src.visible = visible;
      markHelper(src);
      lo.add(src);
      collState.sources[link] = src;
      addSourceMeshes(link, src);
    }
  }
  if (collState.sel != null && collState.link) { attachGizmo(); }
  viewer.redraw?.();
}
// `saved`: a collision save just ended, so the URDF was built again
export async function refreshCollisionConfig(saved = false) {
  // `collision:` lives in a CAD package's joints.yaml; a URDF opened directly
  // has none, and the server refuses the request there (400)
  if (packageState.currentInfo?.mode !== 'cad') { collState.data = null; return; }
  try {
    const r = await fetch('/api/collision_config');
    const data = await r.json();
    if (!r.ok || data.error) { collState.data = null; return; }
    collState.data = data;
  } catch { collState.data = null; return; }
  // the built URDF: a collision save rebuilds it without reloading the robot,
  // so it is read again; otherwise it is the one the robot was loaded from
  // (kept in step by takeBuiltColliders)
  const robot = viewer.robot;
  let doc = null;
  if (robot && saved) {
    doc = await readShownUrdf();
  } else if (robot?.urdfRobotNode) {
    doc = robot.urdfRobotNode.ownerDocument;
    collState.urdfUrl = viewer.urdf;
  }
  collState.urdfLinks = {};
  for (const el of doc?.documentElement?.children ?? []) {
    if (el.tagName === 'link') { collState.urdfLinks[el.getAttribute('name')] = el; }
  }
  // an edit made while this was reading is newer than what it read: keep it
  // (the save queue re-reads once it drains)
  if (pendingSaves > 0) { return; }
  if (collState.link) { collState.draft = entryOf(collState.link); }
  renderCollisionOverlay();
  if (collState.container?.isConnected) { renderPanel(); }
  // the scene's collision shapes: those of the links the save changed are
  // made again from the built URDF (on a load, none differ)
  if (doc) { await takeBuiltColliders(robot, doc); }
}
// the URDF the shown robot is a load of, as the server has it now; null when
// it cannot be read: the panel still works and the scene keeps the collision
// shapes it has, which the warning tells the user
async function readShownUrdf() {
  const url = shownUrdfUrl();
  let resp;
  try {
    resp = await fetch(url, { cache: 'no-store' });
  } catch (e) {
    if (!(e instanceof TypeError)) { throw e; }      // fetch's network failure
    log(t('coll.sourceFail', { file: url, e: repr(e) }), 'wrn');
    return null;
  }
  if (!resp.ok) {
    log(t('coll.sourceFail', { file: url, e: `HTTP ${resp.status}` }), 'wrn');
    return null;
  }
  collState.urdfUrl = url;
  return new DOMParser().parseFromString(await resp.text(), 'application/xml');
}
const repr = e => `${e.name}: ${e.message}`;

// ---- gizmo -------------------------------------------------------------------
function detachGizmo() {
  const tc = collState.tc;
  if (!tc) { return; }
  try { tc.detach(); tc.dispose(); viewer.scene.remove(tc); } catch { /* gone */ }
  collState.tc = null;
  viewer.controls.enabled = true;
}
export function collGizmoActive() {
  return !!(collState.tc && (collState.tc.dragging || collState.tc.axis));
}
function selectedObject() {
  const grp = collState.groups[collState.link];
  return grp?.children?.[collState.sel] ?? null;
}
function attachGizmo() {
  const obj = selectedObject();
  if (!obj) { return; }
  const dom = viewer.renderer?.domElement || viewer.querySelector('canvas');
  const tc = new TransformControls(viewer.camera, dom);
  tc.setSize(0.8);
  tc.setSpace('local');
  tc.setMode(collState.gizmoMode);
  tc.attach(obj);
  viewer.scene.add(tc);
  tc.addEventListener('dragging-changed', e => {
    viewer.controls.enabled = !e.value;
    if (!e.value) { commitGizmo(); }
  });
  tc.addEventListener('objectChange', () => { syncFromGizmo(); viewer.redraw?.(); });
  tc.addEventListener('change', () => viewer.redraw?.());
  collState.tc = tc;
}
// the gizmo's pose (and scale) folded into the selected primitive
function primFromObject(p, obj) {
  // an unturned primitive keeps its angles as written (re-deriving them
  // from the quaternion re-picks them at a gimbal lock)
  const turned = obj.quaternion.angleTo(rpyToQuat(...p.rpy)) > ROTATION_EPS;
  const q = { ...p, xyz: obj.position.toArray().map(round),
              rpy: turned ? quatToRpy(obj.quaternion).map(round) : [...p.rpy] };
  const s = obj.scale;
  if (p.type === 'box') {
    q.size = p.size.map((v, i) => round(v * Math.abs([s.x, s.y, s.z][i])));
  } else if (p.type === 'sphere') {
    q.radius = round(p.radius * Math.max(Math.abs(s.x), Math.abs(s.y), Math.abs(s.z)));
  } else {
    q.radius = round(p.radius * Math.max(Math.abs(s.x), Math.abs(s.y)));
    q.length = round(p.length * Math.abs(s.z));
  }
  return q;
}
function syncFromGizmo() {
  const obj = selectedObject();
  if (!obj || collState.sel == null) { return; }
  const p = primFromObject(collState.draft.primitives[collState.sel], obj);
  fillPrimFields(p);
}
function commitGizmo() {
  const obj = selectedObject();
  if (!obj || collState.sel == null) { return; }
  const prims = collState.draft.primitives;
  prims[collState.sel] = primFromObject(prims[collState.sel], obj);
  save(`move ${prims[collState.sel].name}`);
}

// ---- save --------------------------------------------------------------------
// the entry of `link` that joints.yaml holds as the page knows it (null: no
// entry of its own; a mirror copy's shown entry is its source's)
function savedEntry(link) {
  const l = collState.data?.links?.[link];
  return l?.from === 'own' ? l.entry : null;
}
// take in what a kept save wrote, so the next queued save is made on it
function keepSaved(r) {
  const links = collState.data?.links;
  if (!links || !r?.link) { return; }
  if (r.entry && Object.keys(r.entry).length) {
    links[r.link] = { key: r.key, entry: r.entry, from: 'own' };
  } else if (links[r.link]?.from === 'own') {
    delete links[r.link];
  }
}
// saves go in the page's one line of edits (edit-queue.js)
let lastSave = Promise.resolve();
let pendingSaves = 0;      // saves queued or in flight
function save(label) {
  const link = collState.link;
  const entry = cleanEntry(collState.draft);
  const key = collState.data?.links?.[link]?.key;
  op('setCollision', { link });
  renderCollisionOverlay();
  renderPanel();
  pendingSaves += 1;
  lastSave = queueEdit(async post => {
    let failed = false;
    try {
      // the link's own entry as the page last read or saved it: the server
      // refuses the change when the file holds another one now (another
      // tab, a hand edit) instead of dropping what the page never showed
      const base = savedEntry(link);
      const r = await post('/api/set_collision', { link, key, entry, label, base });
      if (r.changed) { log(t('coll.saved', { link }), 'ok'); }
      keepSaved(r);
      refreshHistory();
    } catch (e) {
      failed = true;
      log(t('coll.saveFail', { e: e.message ?? e }), 'err');
    }
    pendingSaves -= 1;
    // re-read the server's state once the queue is drained (sooner, it would
    // put a draft the next queued edit already changed back in the panel)
    if (pendingSaves === 0 || failed) { await refreshCollisionConfig(true); }
  });
  return lastSave;
}
export function collisionSaveIdle() { return lastSave; }

// ---- panel -------------------------------------------------------------------
const num = (cls, v, scale, step = 'any') =>
  `<input type="number" step="${step}" class="cl-in ${cls}" ` +
  `value="${Number((v * scale).toFixed(NUM_DIGITS))}">`;
const btn = (cls, label, title = '') =>
  `<button class="cl-btn ${cls}" title="${escAttr(title)}">${label}</button>`;
const sel = (cls, options, cur) =>
  `<select class="cl-in ${cls}">` + options.map(([v, l]) =>
    `<option value="${escAttr(v)}"${v === cur ? ' selected' : ''}>${l}</option>`)
    .join('') + '</select>';

function sizeFields(p) {
  if (p.type === 'box') {
    return `<div class="cl-row">${t('coll.size')} ` +
      p.size.map((v, i) => num(`cl-size cl-size${i}`, v, MM)).join('') +
      ' mm</div>';
  }
  const r = `${t('coll.radius')} ${num('cl-radius', p.radius, MM)} mm`;
  if (p.type === 'sphere') { return `<div class="cl-row">${r}</div>`; }
  return `<div class="cl-row">${r} ${t('coll.length')} ` +
    `${num('cl-length', p.length, MM)} mm</div>`;
}
function primEditorHtml(p) {
  const a = collState.array;
  const modeBtn = m => btn(`cl-gm${collState.gizmoMode === m ? ' on' : ''}`,
    t(`coll.gizmo.${m}`), '').replace('class="cl-btn', `data-m="${m}" class="cl-btn`);
  return `<div class="cl-edit">` +
    `<div class="cl-row">${t('coll.name')} <input class="cl-in cl-name" ` +
      `value="${escAttr(p.name)}"> <b>${p.type}</b></div>` +
    `<div class="cl-row">xyz ${p.xyz.map((v, i) => num(`cl-xyz cl-xyz${i}`, v, MM))
      .join('')} mm</div>` +
    `<div class="cl-row">rpy ${p.rpy.map((v, i) => num(`cl-rpy cl-rpy${i}`, v, DEG))
      .join('')} °</div>` +
    sizeFields(p) +
    `<div class="cl-row">${modeBtn('translate')}${modeBtn('rotate')}` +
      `${modeBtn('scale')}</div>` +
    // the array and fit settings below are tool settings (data-session):
    // what "make" / "fit and add" produce is saved, the settings are not
    `<div class="cl-row cl-array" data-session>${t('coll.array')} ` +
      sel('cl-akind', [['line', t('coll.arrayLine')], ['arc', t('coll.arrayArc')]],
          a.kind) +
      ` ×<input type="number" min="2" step="1" class="cl-in cl-aval cl-acount" ` +
      `value="${a.count}"></div>` +
    (a.kind === 'line'
      ? `<div class="cl-row" data-session>${t('coll.arrayEnd')} ` +
        a.offsetMm.map((v, i) => `<input type="number" step="any" ` +
          `class="cl-in cl-aval cl-aoff${i}" value="${v}">`).join('') + ' mm</div>'
      : `<div class="cl-row" data-session>${t('coll.arcPoint')} ` +
        a.pointMm.map((v, i) => `<input type="number" step="any" ` +
          `class="cl-in cl-aval cl-apt${i}" value="${v}">`).join('') + ' mm</div>' +
        `<div class="cl-row" data-session>${t('coll.arcAxis')} ` +
        a.axis.map((v, i) => `<input type="number" step="any" ` +
          `class="cl-in cl-aval cl-aax${i}" value="${v}">`).join('') +
        ` ${t('coll.arcAngle')} <input type="number" step="any" ` +
          `class="cl-in cl-aval cl-aang" value="${a.angleDeg}">°</div>`) +
    `<div class="cl-row">${btn('cl-amake', t('coll.arrayMake'))}</div>` +
    `</div>`;
}
function fitHtml() {
  const f = collState.fit;
  const byOpts = f.method === 'spheres'
    ? [['count', t('coll.fitByCount')], ['error', t('coll.fitByError')]]
    : [['count', t('coll.fitBySegments')], ['error', t('coll.fitByError')]];
  const val = f.by === 'error' ? f.maxErrMm
    : (f.method === 'spheres' ? f.count : f.segments);
  const reg = collState.region;
  return `<div class="cl-fit" data-session><div class="cl-row">${t('coll.fit')} ` +
    sel('cl-fmethod', [['spheres', t('coll.fitSpheres')],
                       ['capsules', t('coll.fitCapsules')]], f.method) +
    sel('cl-fby', byOpts, f.by) +
    `<input type="number" step="any" min="0" class="cl-in cl-fval" ` +
      `value="${val}">${f.by === 'error' ? ' mm' : ''}</div>` +
    `<div class="cl-row">${btn(`cl-fpick${collState.pickArmed ? ' on' : ''}`,
                               t('coll.fitPick'), t('coll.fitPickTitle'))} ` +
    `r <input type="number" step="any" min="0" class="cl-in cl-frad" ` +
      `value="${f.radiusMm}"> mm ` +
    (reg ? `<span class="cl-note">${t('coll.fitRegion', {
      c: reg.center.map(v => (v * MM).toFixed(1)).join(', ') })}</span> ` +
      btn('cl-fclear', '✕', t('coll.fitRegionClear')) : '') +
    `</div><div class="cl-row">${btn('cl-fgo', t('coll.fitGo'))}` +
    `<span class="cl-note cl-freport"></span></div></div>`;
}
function renderPanel() {
  const el = collState.container;
  if (!el?.isConnected || !collState.draft) { return; }
  const meta = collState.data;
  const d = collState.draft;
  const prims = d.primitives;
  const replaced = prims.length && d.combine === 'replace';
  const modeOpts = meta.modes.map(m => [m, t(`coll.mode.${m}`)]);
  let modeSel = sel('cl-mode', modeOpts, replaced ? meta.default_mode : d.mode);
  if (replaced) { modeSel = modeSel.replace('<select ', '<select disabled '); }
  // a mirror_limbs: copy without an entry of its own holds its source's
  const held = meta.links?.[collState.link];
  let html = held?.from === 'source'
    ? `<div class="cl-row cl-from"><span class="cl-note">` +
      `${escAttr(t('coll.fromSource', { src: held.source }))}</span></div>`
    : '';
  html += `<div class="cl-row">${t('coll.source')} ` + modeSel;
  if (replaced) { html += ` <span class="cl-note">${t('coll.replaced')}</span>`; }
  html += '</div>';
  if (!replaced && d.mode === 'coacd') {
    const c = d.coacd ?? { quality: 'balanced' };
    html += `<div class="cl-row">` +
      sel('cl-cq', meta.coacd_qualities.map(q => [q, q]), c.quality) +
      ` ${t('coll.threshold')} <input type="number" step="any" min="0" ` +
        `class="cl-in cl-cth" value="${c.threshold ?? ''}" placeholder="preset">` +
      ` ${t('coll.maxHulls')} <input type="number" step="1" min="1" ` +
        `class="cl-in cl-cmx" value="${c.max_convex_hull ?? ''}" ` +
        `placeholder="preset"></div>`;
  }
  if (!replaced && d.mode === 'file') {
    html += `<div class="cl-row">${t('coll.file')} <input class="cl-in cl-file" ` +
      `value="${escAttr(d.file ?? '')}" placeholder="meshes/part_collision.stl">` +
      `</div>`;
  }
  html += `<div class="cl-row">${t('coll.primitives', { n: prims.length })} ` +
    (prims.length ? sel('cl-combine', meta.combines.map(c =>
      [c, t(`coll.combine.${c}`)]), d.combine) : '') + '</div>';
  html += `<div class="cl-row">` + Object.keys(meta.types).map(ty =>
    btn('cl-add', `+ ${ty}`, t('coll.addTitle', { type: ty }))
      .replace('class="cl-btn', `data-type="${ty}" class="cl-btn`)).join('') +
    '</div>';
  html += '<div class="cl-list">' + prims.map((p, i) =>
    `<div class="cl-item${i === collState.sel ? ' on' : ''}" data-i="${i}">` +
    `<span class="cl-pick" data-i="${i}">${escAttr(p.name)} ` +
    `<span class="cl-note">${p.type}</span></span>` +
    btn('cl-dup', '⧉', t('coll.duplicate')).replace('class="cl-btn',
      `data-i="${i}" class="cl-btn`) +
    btn('cl-del', '🗑', t('coll.delete')).replace('class="cl-btn',
      `data-i="${i}" class="cl-btn`) +
    '</div>').join('') + '</div>';
  if (collState.sel != null && prims[collState.sel]) {
    html += primEditorHtml(prims[collState.sel]);
  }
  html += fitHtml();
  keepPanelState(el, () => { el.innerHTML = html; });   // an edit's repaint
  wirePanel(el);
}
function fillPrimFields(p) {
  const el = collState.container;
  if (!el) { return; }
  const set = (cls, v, scale) => {
    const inp = el.querySelector('.' + cls);
    if (inp) { inp.value = Number((v * scale).toFixed(NUM_DIGITS)); }
  };
  p.xyz.forEach((v, i) => set(`cl-xyz${i}`, v, MM));
  p.rpy.forEach((v, i) => set(`cl-rpy${i}`, v, DEG));
  if (p.size) { p.size.forEach((v, i) => set(`cl-size${i}`, v, MM)); }
  if (p.radius != null) { set('cl-radius', p.radius, MM); }
  if (p.length != null) { set('cl-length', p.length, MM); }
}
function readPrimFields(p) {
  const el = collState.container;
  const val = cls => parseFloat(el.querySelector('.' + cls)?.value);
  const q = { ...p, name: el.querySelector('.cl-name')?.value.trim() || p.name };
  q.xyz = [0, 1, 2].map(i => round(val(`cl-xyz${i}`) / MM));
  q.rpy = [0, 1, 2].map(i => round(val(`cl-rpy${i}`) / DEG));
  if (p.type === 'box') { q.size = [0, 1, 2].map(i => round(val(`cl-size${i}`) / MM)); }
  if (p.radius != null) { q.radius = round(val('cl-radius') / MM); }
  if (p.length != null) { q.length = round(val('cl-length') / MM); }
  const nums = [...q.xyz, ...q.rpy, ...(q.size ?? []), q.radius ?? 0, q.length ?? 0];
  return nums.every(Number.isFinite) ? q : null;
}
function newPrimitive(type) {
  const taken = new Set(collState.draft.primitives.map(p => p.name));
  const p = { name: uniqueName(type, taken), type, xyz: [0, 0, 0], rpy: [0, 0, 0] };
  if (type === 'box') { p.size = [NEW_PRIM_SIZE_M, NEW_PRIM_SIZE_M, NEW_PRIM_SIZE_M]; }
  if (type !== 'box') { p.radius = NEW_PRIM_SIZE_M / 2; }
  if (type === 'cylinder' || type === 'capsule') { p.length = NEW_PRIM_SIZE_M * 2; }
  return p;
}
function addPrimitives(list, label, select = true) {
  const d = collState.draft;
  if (!d.primitives.length && d.mode !== collState.data.default_mode) {
    d.combine = 'add';            // keep the source the user already chose
  }
  d.primitives.push(...list);
  collState.sel = select ? d.primitives.length - 1 : null;
  return save(label);
}
// the array copies of primitive p (p itself excluded), along a line to an
// end pose or round an axis
function arrayCopies(p) {
  const a = collState.array;
  const n = Math.max(2, Math.round(a.count));
  const taken = new Set(collState.draft.primitives.map(q => q.name));
  const base = new THREE.Matrix4().compose(
    new THREE.Vector3(...p.xyz), rpyToQuat(...p.rpy), new THREE.Vector3(1, 1, 1));
  const out = [];
  for (let k = 1; k < n; k++) {
    const f = k / (n - 1);
    let M;
    if (a.kind === 'line') {
      M = new THREE.Matrix4().makeTranslation(
        ...a.offsetMm.map(v => (v / MM) * f)).multiply(base);
    } else {
      const axis = new THREE.Vector3(...a.axis);
      if (axis.lengthSq() === 0) { return []; }
      axis.normalize();
      const c = new THREE.Vector3(...a.pointMm.map(v => v / MM));
      M = new THREE.Matrix4().makeTranslation(c.x, c.y, c.z)
        .multiply(new THREE.Matrix4().makeRotationAxis(axis,
          (a.angleDeg / DEG) * f))
        .multiply(new THREE.Matrix4().makeTranslation(-c.x, -c.y, -c.z))
        .multiply(base);
    }
    const pos = new THREE.Vector3(), q = new THREE.Quaternion();
    M.decompose(pos, q, new THREE.Vector3());
    const name = uniqueName(p.name, taken);
    taken.add(name);
    out.push({ ...clone(p), name, xyz: pos.toArray().map(round),
               rpy: quatToRpy(q).map(round) });
  }
  return out;
}
async function runFit(el) {
  const f = collState.fit;
  const body = { link: collState.link, method: f.method,
                 taken: collState.draft.primitives.map(p => p.name) };
  if (f.by === 'error') { body.max_error = f.maxErrMm / MM; }
  else if (f.method === 'spheres') { body.count = Math.round(f.count); }
  else { body.segments = Math.round(f.segments); }
  if (collState.region) {
    const r = collState.region.radius;
    body.region = { center: collState.region.center, half_extents: [r, r, r] };
  }
  const report = el.querySelector('.cl-freport');
  if (report) { report.textContent = t('coll.fitting'); }
  op('fitCollision', { link: collState.link, method: f.method });
  try {
    const resp = await fetch('/api/collision/fit', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body) });
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    log(t('coll.fitOk', { n: r.primitives.length,
                          u: (r.report.uncovered * MM).toFixed(2),
                          o: (r.report.overreach * MM).toFixed(2) }), 'ok');
    await addPrimitives(r.primitives, `fit ${f.method} on ${collState.link}`,
                        false);
  } catch (e) {
    log(t('coll.fitFail', { e: e.message ?? e }), 'err');
    if (report?.isConnected) { report.textContent = ''; }
  }
}
function wirePanel(el) {
  const d = collState.draft;
  const on = (cls, ev, fn) => el.querySelectorAll('.' + cls)
    .forEach(n => n.addEventListener(ev, fn));
  on('cl-mode', 'change', e => {
    d.mode = e.target.value;
    if (d.mode === 'coacd' && !d.coacd) { d.coacd = { quality: 'balanced' }; }
    if (d.mode === 'file' && d.file == null) { d.file = ''; renderPanel(); return; }
    save(`collision source ${d.mode}`);
  });
  const coacd = () => {
    const c = { quality: el.querySelector('.cl-cq').value };
    const th = parseFloat(el.querySelector('.cl-cth').value);
    const mx = parseInt(el.querySelector('.cl-cmx').value, 10);
    if (Number.isFinite(th)) { c.threshold = th; }
    if (Number.isFinite(mx)) { c.max_convex_hull = mx; }
    d.coacd = c;
    save('CoACD settings');
  };
  on('cl-cq', 'change', coacd);
  on('cl-cth', 'change', coacd);
  on('cl-cmx', 'change', coacd);
  on('cl-file', 'change', e => { d.file = e.target.value.trim(); save('collision file'); });
  on('cl-combine', 'change', e => {
    d.combine = e.target.value;
    if (d.combine === 'replace') { d.mode = collState.data.default_mode; }
    save(`primitives ${d.combine}`);
  });
  on('cl-add', 'click', e => addPrimitives(
    [newPrimitive(e.currentTarget.dataset.type)], 'add primitive'));
  on('cl-pick', 'click', e => {
    const i = Number(e.currentTarget.dataset.i);
    collState.sel = collState.sel === i ? null : i;
    renderCollisionOverlay();
    renderPanel();
  });
  on('cl-dup', 'click', e => {
    const p = d.primitives[Number(e.currentTarget.dataset.i)];
    const taken = new Set(d.primitives.map(q => q.name));
    addPrimitives([{ ...clone(p), name: uniqueName(p.name, taken) }],
                  `duplicate ${p.name}`);
  });
  on('cl-del', 'click', e => {
    const i = Number(e.currentTarget.dataset.i);
    const [gone] = d.primitives.splice(i, 1);
    collState.sel = null;
    save(`delete ${gone.name}`);
  });
  const primChange = () => {
    const q = readPrimFields(d.primitives[collState.sel]);
    if (!q) { log(t('coll.badNumber'), 'err'); return; }
    d.primitives[collState.sel] = q;
    save(`edit ${q.name}`);
  };
  ['cl-name', 'cl-xyz', 'cl-rpy', 'cl-size', 'cl-radius', 'cl-length']
    .forEach(c => on(c, 'change', primChange));
  on('cl-gm', 'click', e => {
    collState.gizmoMode = e.currentTarget.dataset.m;
    collState.tc?.setMode(collState.gizmoMode);
    el.querySelectorAll('.cl-gm').forEach(b =>
      b.classList.toggle('on', b.dataset.m === collState.gizmoMode));
  });
  const a = collState.array;
  const arrayRead = () => {
    const v = cls => parseFloat(el.querySelector('.' + cls)?.value);
    a.count = Math.max(2, Math.round(v('cl-acount') || DEFAULT_ARRAY_COUNT));
    if (a.kind === 'line') {
      a.offsetMm = [0, 1, 2].map(i => v(`cl-aoff${i}`) || 0);
    } else {
      a.pointMm = [0, 1, 2].map(i => v(`cl-apt${i}`) || 0);
      a.axis = [0, 1, 2].map(i => v(`cl-aax${i}`) || 0);
      a.angleDeg = v('cl-aang') || 0;
    }
  };
  // keep each typed value in collState.array at once: the panel is rebuilt
  // from it whenever a save or rebuild lands, which would otherwise put the
  // fields back to their last stored values before "make" is pressed
  on('cl-aval', 'change', arrayRead);
  on('cl-akind', 'change', e => { arrayRead(); a.kind = e.target.value; renderPanel(); });
  on('cl-amake', 'click', () => {
    arrayRead();
    const p = d.primitives[collState.sel];
    const copies = arrayCopies(p);
    if (!copies.length) { log(t('coll.badNumber'), 'err'); return; }
    addPrimitives(copies, `array of ${p.name}`);
  });
  const f = collState.fit;
  on('cl-fmethod', 'change', e => { f.method = e.target.value; renderPanel(); });
  on('cl-fby', 'change', e => { f.by = e.target.value; renderPanel(); });
  on('cl-fval', 'change', e => {
    const v = parseFloat(e.target.value);
    if (!Number.isFinite(v)) { return; }
    if (f.by === 'error') { f.maxErrMm = v; }
    else if (f.method === 'spheres') { f.count = v; }
    else { f.segments = v; }
  });
  on('cl-frad', 'change', e => {
    const v = parseFloat(e.target.value);
    if (Number.isFinite(v) && v > 0) {
      f.radiusMm = v;
      if (collState.region) { collState.region.radius = v / MM; renderPanel(); }
    }
  });
  on('cl-fpick', 'click', () => {
    collState.pickArmed = !collState.pickArmed;
    if (collState.pickArmed) { log(t('coll.fitPickArmed'), 'wrn'); }
    renderPanel();
  });
  on('cl-fclear', 'click', () => { collState.region = null; renderPanel(); });
  on('cl-fgo', 'click', () => runFit(el));
}

// ---- the link panel hooks ----------------------------------------------------
// called by link-info.js each time it (re)builds the panel of `link`
export function mountCollisionPanel(container, link) {
  if (!container) { return; }
  if (collState.link !== link) {
    collState.sel = null;
    collState.region = null;
    collState.pickArmed = false;
  }
  collState.link = link;
  collState.container = container;
  if (!collState.data) {
    container.innerHTML = `<span class="cl-note">${t('coll.loading')}</span>`;
    refreshCollisionConfig();
    return;
  }
  collState.draft = entryOf(link);
  renderCollisionOverlay();
  renderPanel();
}
export function unmountCollisionPanel() {
  if (!collState.link) { return; }
  collState.link = null;
  collState.draft = null;
  collState.sel = null;
  collState.pickArmed = false;
  collState.container = null;
  renderCollisionOverlay();
}
// a click while the region pick is armed: the fit region's centre
export function collPickArmed() { return collState.pickArmed; }
export function collPick(ev) {
  collState.pickArmed = false;
  const ph = pickHit(ev);
  const lo = viewer.robot?.links?.[collState.link];
  if (!ph?.hit || !lo || ph.link !== collState.link) {
    log(t('coll.fitPickMiss', { link: collState.link }), 'wrn');
    renderPanel();
    return;
  }
  lo.updateMatrixWorld(true);
  const c = lo.worldToLocal(ph.hit.point.clone());
  collState.region = { center: c.toArray().map(round),
                       radius: collState.fit.radiusMm / MM };
  renderPanel();
}

// ---- toolbar toggle + reload hook -------------------------------------------
const toggleBtn = document.getElementById('collprims');
toggleBtn?.addEventListener('click', () => {
  collState.shown = !collState.shown;
  toggleBtn.classList.toggle('active', collState.shown);
  if (!collState.data) { refreshCollisionConfig(); return; }
  renderCollisionOverlay();
});
// a reload (undo/redo, any rebuild) gives the links new objects
viewer.addEventListener('urdf-processed', () => {
  if (!selectionState.selectedLink) { collState.link = null; }
  refreshCollisionConfig();
});
