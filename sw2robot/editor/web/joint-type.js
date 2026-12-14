import { addAxisMarkers, axisMemory } from './axis-markers.js';
import {
  hideLoadbar, pollProgress, refreshCompMeta, setProgressStop, showLoadbar,
} from './capture-progress.js';
import { viewer } from './dom.js';
import { queueEdit } from './edit-queue.js';
import { isMultiDof, playRows, rows } from './joint-rows.js';
import { URDF_DEFAULT_AXIS, atMostOneDof, takesAxis } from './joint-types.js';
import { selectLink } from './link-info.js';
import { fetchServedUrdf, loadRobot, ServedUrdfError } from './load.js';
import { buildPlayRows, withJointOpSuppressed } from './play-mode.js';
import { refreshHistory } from './root-frame.js';
import { op } from './session-log.js';
import { packageState, selectionState, treeState } from './state.js';
import { THREE } from './three-setup.js';
import { buildJointRows } from './tree.js';
// set joint type(s).  A type change is applied INSTANTLY to the edited joint
// in the live model and persisted (patch joints.yaml + rebuild URDF) in the
// BACKGROUND -- no full reload / mesh re-parse on the happy path, hence no lag.
// The page never guesses what the rebuild changed: once it is saved, the live
// model is compared with the served URDF, joint by joint (syncWithBuiltUrdf),
// and takes in place what it can, or loads the robot again.
// Same trust-the-client pattern as root-frame edits.  The sidebar dropdown /
// box-select / panel all funnel through here.

// best-known axis [x,y,z] for a joint being (re)enabled: this session's memory
// (stored whenever it was movable) -> the URDF's <axis> tag (present even on
// fixed joints) -> the live loader axis.  null only if truly unknown.
function jointAxisArray(j) {
  const m = axisMemory.get(j.name);
  if (m && m.length === 3 && m.every(n => Number.isFinite(n))) { return m; }
  const el = j.urdfNode && [...j.urdfNode.children]
    .find(e => e.tagName === 'axis');
  if (el) {
    const a = (el.getAttribute('xyz') ?? '').trim().split(/\s+/).map(Number);
    if (a.length === 3 && a.every(n => Number.isFinite(n))) { return a; }
  }
  if (j.axis) { return j.axis.toArray(); }
  return null;
}

// mutate the live urdf-loader joint so the 3D model + drag behave as the new
// type, WITHOUT reloading the URDF (topology is identical across a type flip).
function patchJointTypeLive(j, type) {
  if (j.jointType !== 'fixed' && j.jointType !== type) {
    // The type setter zeroes jointValue without resetting the transform.
    // Restore the old type's zero pose while its motion is still available.
    const ignoreLimits = j.ignoreLimits;
    j.ignoreLimits = true;
    try {
      withJointOpSuppressed(() => j.setJointValue(0));
    } finally {
      j.ignoreLimits = ignoreLimits;
    }
  }
  if (type === 'fixed') {
    if (j.jointType !== 'fixed') {
      axisMemory.set(j.name, j.axis.toArray());  // remember for un-fixing later
    }
    j.jointType = 'fixed';
    return;
  }
  // -> movable: ensure a usable axis (a freshly un-fixed joint may carry none)
  const arr = jointAxisArray(j) ?? URDF_DEFAULT_AXIS;
  if (!j.axis) { j.axis = new THREE.Vector3(); }
  j.axis.set(arr[0], arr[1], arr[2]).normalize();
  j.jointType = type;
  // the range and physics are the build's to decide: until the rebuild
  // answers (takeRebuiltJoint), the panel offers none of them
  j.awaitingFile = true;
  // A follower's pose is driven by its leader even when only its type changed.
  const leader = j.mimicJoint && viewer.robot.joints[j.mimicJoint];
  withJointOpSuppressed(() => {
    if (leader) {
      j.updateFromMimickedJoint(...leader.jointValue);
    } else {
      j.setJointValue(0);
    }
  });
}

// the joint elements the build writes for a joint's type: after a type flip
// the live joint takes every one of them from the rebuilt URDF
const JOINT_FILE_TAGS = ['limit', 'dynamics', 'safety_controller',
  'calibration', 'mimic', 'axis'];
// take what the rebuilt URDF says about joint `j` (`built`: its <joint>
// element in the served URDF) into the live joint: its URDF node, the
// loader's range and axis.  Meshes and the frame are left as they are.
function takeRebuiltJoint(j, built) {
  delete j.awaitingFile;
  if (!built || built.tagName !== 'joint' || !j.urdfNode) { return; }
  for (const tag of JOINT_FILE_TAGS) {
    kidEl(j, tag)?.remove();
    const el = [...built.children].find(e => e.tagName === tag);
    if (el) { j.urdfNode.append(j.urdfNode.ownerDocument.importNode(el, true)); }
  }
  const lim = kidEl(j, 'limit');
  j.limit = { lower: Number(lim?.getAttribute('lower') ?? 0),
              upper: Number(lim?.getAttribute('upper') ?? 0) };
  const ax = kidEl(j, 'axis');
  if (ax && j.axis) { j.axis.set(...three(ax.getAttribute('xyz'))).normalize(); }
  const mim = kidEl(j, 'mimic');
  if (mim && j.isURDFMimicJoint) {
    j.multiplier = Number(mim.getAttribute('multiplier') ?? 1);
    j.offset = Number(mim.getAttribute('offset') ?? 0);
  }
  withJointOpSuppressed(() => j.setJointValue(j.angle ?? 0));
}

// re-render everything that reads a joint's type WITHOUT touching the 3D scene
// or re-parsing meshes: sidebar tree, move-mode sliders, axis markers, and the
// open joint panel.  DOM-only -> this is what makes a type flip feel instant.
function refreshAfterTypeChange() {
  buildJointRows(viewer.robot);
  if (treeState.playMode) { buildPlayRows(viewer.robot); }
  addAxisMarkers(viewer.robot);
  if (selectionState.selectedLink && viewer.robot.links[selectionState.selectedLink]) {
    // rebuild the panel (type / limit / axis), keeping what the user typed
    // in it and has not sent yet
    const typed = typedPanelFields();
    selectLink(selectionState.selectedLink);
    restorePanelFields(typed);
  }
  viewer.redraw();
}

// panel number fields the user changed and has not applied: their value
// differs from the one the panel was built with (its defaultValue)
const PANEL_FIELDS = ['.jp-lo', '.jp-hi', '.jp-phys', '.jp-mim-mult', '.jp-mim-off']
  .map(c => `.jpanel input${c}`).join(', ');
function typedPanelFields() {
  const out = new Map();
  for (const inp of document.querySelectorAll(PANEL_FIELDS)) {
    if (inp.value !== inp.defaultValue) { out.set(fieldKey(inp), inp.value); }
  }
  return out;
}
function restorePanelFields(typed) {
  for (const inp of document.querySelectorAll(PANEL_FIELDS)) {
    const v = typed.get(fieldKey(inp));
    if (v !== undefined && !inp.disabled) { inp.value = v; }
  }
}
const fieldKey = inp => inp.dataset.key ?? inp.className;

// A fixed <-> movable flip keeps the links and joints, but the build aligns a
// moving joint's frame with its axis and a fixed one's with the part, so the
// child's frame can move -- and with it the offsets of everything the child
// link carries.  The live model takes the rebuilt frame in place, without a
// reload (a reload would drop the robot for a moment and lose edits made
// meanwhile): the joint ends D further on, everything the child link carries
// is re-expressed by D^-1, so no shape moves on screen.
const FRAME_TOL = 1e-6;
const ONE = new THREE.Vector3(1, 1, 1);
const three = s => {
  const a = String(s ?? '').trim().split(/\s+/).filter(Boolean).map(Number);
  return [0, 1, 2].map(i => a[i] ?? 0);
};
const kidEl = (j, tag) => [...(j.urdfNode?.children ?? [])].find(e => e.tagName === tag);
// URDF <origin>: rotate by rpy (R = Rz Ry Rx), translate by xyz
function originMatrix(xyz, rpy) {
  const [r, p, y] = three(rpy);
  return new THREE.Matrix4().compose(new THREE.Vector3(...three(xyz)),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(r, p, y, 'ZYX')), ONE);
}
// a local transform as URDF <origin> attributes
function matrixOrigin(m) {
  const p = new THREE.Vector3(), q = new THREE.Quaternion();
  m.decompose(p, q, new THREE.Vector3());
  const e = new THREE.Euler().setFromQuaternion(q, 'ZYX');
  return { xyz: p.toArray().join(' '), rpy: [e.x, e.y, e.z].join(' ') };
}
function setOriginAttrs(j, origin) {
  let el = kidEl(j, 'origin');
  if (!el && j.urdfNode) {
    el = j.urdfNode.ownerDocument.createElement('origin');
    j.urdfNode.prepend(el);
  }
  el?.setAttribute('xyz', origin.xyz);
  el?.setAttribute('rpy', origin.rpy);
}
// premultiply an object's local transform (and a joint's rest frame) by m
function premultiply(obj, m) {
  obj.updateMatrix();
  const s = obj.scale.clone();
  obj.matrix.premultiply(m).decompose(obj.position, obj.quaternion, obj.scale);
  obj.scale.copy(s);
  if (obj.isURDFJoint && obj.origPosition && obj.origQuaternion) {
    new THREE.Matrix4().compose(obj.origPosition, obj.origQuaternion, ONE)
      .premultiply(m).decompose(obj.origPosition, obj.origQuaternion, new THREE.Vector3());
  }
}
// move joint `j`'s child frame to where the rebuilt URDF has it (`built`:
// {xyz, rpy, axis} of its <joint> there).  Returns whether it moved.
function moveChildFrame(j, built) {
  const el = kidEl(j, 'origin');
  const live = [...three(el?.getAttribute('xyz')), ...three(el?.getAttribute('rpy'))];
  const want = [...three(built.xyz), ...three(built.rpy)];
  if (live.every((v, i) => Math.abs(v - want[i]) <= FRAME_TOL)) { return false; }
  const D = originMatrix(el?.getAttribute('xyz'), el?.getAttribute('rpy')).invert()
    .multiply(originMatrix(built.xyz, built.rpy));
  const Dinv = D.clone().invert();
  if (!j.origPosition || !j.origQuaternion) {
    j.origPosition = j.position.clone();
    j.origQuaternion = j.quaternion.clone();
  }
  // the joint: its rest frame and its current pose both end D further on,
  // and its axis (in its own frame) turns back by D
  new THREE.Matrix4().compose(j.origPosition, j.origQuaternion, ONE).multiply(D)
    .decompose(j.origPosition, j.origQuaternion, new THREE.Vector3());
  j.updateMatrix();
  j.matrix.multiply(D).decompose(j.position, j.quaternion, new THREE.Vector3());
  if (j.axis) {
    if (built.axis) { j.axis.set(...three(built.axis)).normalize(); }
    else { j.axis.applyQuaternion(new THREE.Quaternion().setFromRotationMatrix(Dinv)); }
  }
  setOriginAttrs(j, built);
  kidEl(j, 'axis')?.setAttribute('xyz', built.axis ?? j.axis.toArray().join(' '));
  // what the child link carries keeps its place on screen
  const link = j.children.find(c => c.isURDFLink);
  for (const c of link?.children ?? []) {
    if (!(c.isURDFVisual || c.isURDFCollider || c.isURDFJoint)) { continue; }
    if (c.isURDFJoint) {
      // its <origin> now says where it really is; the sync compares that
      // with the rebuilt URDF when it comes to this joint
      const o = kidEl(c, 'origin');
      setOriginAttrs(c, matrixOrigin(originMatrix(o?.getAttribute('xyz'),
        o?.getAttribute('rpy')).premultiply(Dinv)));
    }
    premultiply(c, Dinv);
  }
  j.matrixWorldNeedsUpdate = true;
  return true;
}

// ---- the page follows the served URDF ----------------------------------
// After an edit that changed the live model without reloading it, this is the
// one place that says what the page shows: the URDF the server just built.
// Every joint of the page is compared with it (type, parent, child, origin,
// axis, limit, mimic and the other joint elements).  What the loaded model
// can take in place is taken; anything else -- other links or joints, a joint
// hung elsewhere, a mimic coupling or a type urdf-loader builds as another
// class -- loads the robot again, with its pose.  A type is switched in place
// between the URDF types with at most one coordinate (atMostOneDof).
const childEl = (el, tag) => [...el.children].find(e => e.tagName === tag);
const linkOf = (el, tag) => childEl(el, tag)?.getAttribute('link') ?? null;
const serial = el => (el ? new XMLSerializer().serializeToString(el) : '');

// what the served URDF says, set against the live robot: the joints to take
// in place in tree order (parents first), or null when only a reload can
// show it
export function planBuiltSync(robot, doc) {
  const root = doc?.documentElement;
  if (!root || root.tagName !== 'robot') { return null; }
  const built = new Map([...root.children].filter(e => e.tagName === 'joint')
    .map(e => [e.getAttribute('name'), e]));
  const links = new Set([...root.children].filter(e => e.tagName === 'link')
    .map(e => e.getAttribute('name')));
  const live = Object.values(robot.joints);
  const sameSet = (a, b) => a.size === b.size && [...a].every(x => b.has(x));
  if (!sameSet(links, new Set(Object.keys(robot.links)))
      || !sameSet(new Set(built.keys()), new Set(live.map(j => j.name)))) {
    return null;
  }
  const todo = [];
  for (const j of live) {
    const el = built.get(j.name), node = j.urdfNode;
    if (!node) { return null; }
    if (linkOf(el, 'parent') !== linkOf(node, 'parent')
        || linkOf(el, 'child') !== linkOf(node, 'child')) { return null; }
    const type = el.getAttribute('type');
    if (type !== j.jointType
        && !(atMostOneDof(type) && atMostOneDof(j.jointType))) {
      return null;
    }
    const mim = childEl(el, 'mimic')?.getAttribute('joint') ?? null;
    if (mim !== (j.mimicJoint ?? null)) { return null; }
    todo.push(j);
  }
  // parents first: a joint's frame moved in place re-expresses its children
  const depth = j => { let d = 0; for (let p = j.parent; p; p = p.parent) { d++; } return d; };
  todo.sort((a, b) => depth(a) - depth(b));
  return todo.map(j => ({ joint: j, el: built.get(j.name) }));
}

// take the served URDF's joint `el` into live joint `j`; whether it changed
function takeBuiltJoint(j, el) {
  const type = el.getAttribute('type');
  const o = childEl(el, 'origin'), ax = childEl(el, 'axis');
  const differs = j.awaitingFile || type !== j.jointType
    || JOINT_FILE_TAGS.some(tag => serial(kidEl(j, tag)) !== serial(childEl(el, tag)));
  if (type !== j.jointType) { patchJointTypeLive(j, type); }
  const moved = moveChildFrame(j, { xyz: o?.getAttribute('xyz') ?? '0 0 0',
    rpy: o?.getAttribute('rpy') ?? '0 0 0', axis: ax?.getAttribute('xyz') ?? null });
  if (differs) { takeRebuiltJoint(j, el); }
  return differs || moved;
}

export async function syncWithBuiltUrdf() {
  const robot = viewer.robot, info = packageState.currentInfo;
  if (!robot || !info) { return; }
  let doc = null;
  try {
    doc = await fetchServedUrdf(info);
  } catch (e) {
    if (!(e instanceof ServedUrdfError)) { throw e; }
    // the robot is loaded again below, which reads the URDF once more and
    // shows the build's result, or says why it cannot
    log(t('urdf.rereadFail', { e: e.message }), 'wrn');
  }
  if (viewer.robot !== robot) { return; }    // loaded again meanwhile
  // a type change made meanwhile is not in this URDF; its save syncs
  if (typeSavesWaiting > 0) { return; }
  const plan = planBuiltSync(robot, doc);
  if (!plan) {
    await loadRobot(packageState.currentInfo, { keepPose: true });
    return;
  }
  let changed = false;
  for (const { joint, el } of plan) { changed = takeBuiltJoint(joint, el) || changed; }
  if (changed) { refreshAfterTypeChange(); }
}

// Type changes are shown at once and saved one after another, in the page's
// one line of edits (edit-queue.js).  Only the last
// save of the queue sets the page against what was built: an earlier one
// would compare the page with a URDF that lacks the changes still waiting,
// and put them back until their own save ends.  `typeSavesWaiting` counts the
// saves queued and not done; `afterTypeSaves` gathers what the saves done so
// far ask of the page (a reload, fresh component data), for that last save.
let typeSavesWaiting = 0;
let afterTypeSaves = { reload: false, compMeta: false };

// the one way a type change is queued for saving
function queueTypeSave(changes, opts) {
  typeSavesWaiting += 1;
  queueEdit(post => persistTypeChanges(post, changes, opts));
}

// POST one type change; what it asks of the page once the queue is saved
async function saveTypeChanges(post, changes, { reload = false } = {}) {
  try {
    const r = await post('/api/set_types', { changes });
    refreshHistory();
    if (r.missed?.length) {
      // each entry names the joint and its child link (server/joint_edits.py)
      const list = r.missed.map(m => m.name ?? m.child).join(', ');
      log(t('types.notFound', { list }), 'wrn');
    } else if (!r.applied?.length) {
      log(t('types.noneMatched'), 'err');
    } else {
      log(t('types.saved', { n: r.applied.length }), 'ok');
      // a mass-only toggle changes geometry (strip/restore + fold), so the
      // optimistic patch was skipped -- reload to show the new link set
      if (reload) { return { reload: true, compMeta: true }; }
      // the build's per-link data follows the type too (a joint turned
      // movable gets its motor class): take it as the build gives it
      return { reload: false, compMeta: true };
    }
    return { reload: false, compMeta: false };
  } catch (e) {
    log(t('types.applyFail', { e: e.message ?? e }), 'err');
    return { reload: true, compMeta: false };
  }
}

async function persistTypeChanges(post, changes, opts) {
  let need;
  try {
    need = await saveTypeChanges(post, changes, opts);
  } finally {
    typeSavesWaiting -= 1;
  }
  afterTypeSaves = { reload: afterTypeSaves.reload || need.reload,
                     compMeta: afterTypeSaves.compMeta || need.compMeta };
  if (typeSavesWaiting > 0) { return; }          // a later save shows the page
  const { reload, compMeta } = afterTypeSaves;
  afterTypeSaves = { reload: false, compMeta: false };
  if (!packageState.currentInfo) { return; }
  if (compMeta) { await refreshCompMeta(); }
  if (reload) {
    await loadRobot(packageState.currentInfo, { keepPose: true });
    return;
  }
  // the rebuild may change more than the edited joints (a mirrored copy,
  // links re-hung below a joint that turned fixed), and anything the
  // optimistic view changed but the file did NOT accept must go back: the
  // page takes what was built, whatever it is
  await syncWithBuiltUrdf();
}

export function applyTypeChanges(changes) {
  if (!changes.length || !packageState.currentInfo || !viewer.robot) {
    selectionState.reselectAfterLoad = null;
    return false;
  }
  // Reload mass-only changes and multi-DOF transitions from the rebuilt URDF.
  // These can change the geometry, joint frame, or pose coordinates.
  const massOnly = changes.some(ch => ch.type === 'mass_only'
      || packageState.massOnlyLinks.has(ch.child));
  if (massOnly || changes.some(ch => isMultiDof(ch.type)
      || isMultiDof(viewer.robot.joints[ch.name]?.jointType))) {
    // a mass-only toggle strips or restores the link's geometry: nothing to
    // reopen after the reload.  A joint panel that turned a joint planar or
    // floating reopens, now with its coordinate fields.
    if (massOnly) { selectionState.reselectAfterLoad = null; }
    log(t('types.applied', { n: changes.length }));
    queueTypeSave(changes, { reload: true });
    return true;
  }
  // 1. optimistic in-place patch (instant)
  const patched = [];
  for (const ch of changes) {
    const j = viewer.robot.joints[ch.name];
    if (!j) { continue; }
    patchJointTypeLive(j, ch.type);
    patched.push(ch);
  }
  selectionState.reselectAfterLoad = null;            // no reload -> nothing to reselect
  if (!patched.length) { return false; }
  refreshAfterTypeChange();
  log(t('types.applied', { n: patched.length }));
  // 2. persist + rebuild URDF in the background (serialized)
  queueTypeSave(changes);
  return true;                         // the panel/rows were rebuilt in place
}

// write one joint's travel range to joints.yaml (lower/upper, in NATIVE units:
// rad for revolute, m for prismatic) and rebuild -- shares /api/set_limits with
// the auto-limit sweep, so a joint with no SolidWorks limit mate is editable too
// `bounds` holds only the ends the user changed ({lower?, upper?}); the
// server keeps an end not sent as the file has it
export function applyJointLimits(child, bounds) {
  if (!packageState.currentInfo) {
    selectionState.reselectAfterLoad = null;
    return Promise.resolve();
  }
  return queueEdit(post => saveJointLimits(post, child, bounds));
}

async function saveJointLimits(post, child, bounds) {
  log(t('limits.applying'));
  statusEl.textContent = t('status.rebuilding');
  try {
    const r = await post('/api/set_limits',
                         { limits: [{ child, ...bounds, continuous: false }] });
    if (!r.applied?.length) {
      log(t('limits.noneMatched', { child }), 'err');
      selectionState.reselectAfterLoad = null;
      return;
    }
    log(t('limits.done'), 'ok');
    await loadRobot(packageState.currentInfo, { keepPose: true });
  } catch (e) {
    log(t('limits.fail', { e: e.message ?? e }), 'err');
    selectionState.reselectAfterLoad = null;
  }
}

// `t` key: toggle the target joint between fixed and revolute -- the common
// "is this joint rigid or does it turn?" pass.  Target = the selected link's
// joint, else the axis currently under the cursor.  Non-fixed types
// (continuous/prismatic) collapse to fixed; fixed becomes revolute.
export function toggleJointFixed() {
  let rec = null;
  if (selectionState.selectedLink) {
    rec = [...rows.values()].find(r => r.child === selectionState.selectedLink);
  } else if (selectionState.hoveredAxis) {
    rec = rows.get(selectionState.hoveredAxis);
  } else {
    // "move" mode: target the joint whose slider/value field is focused
    const pr = document.activeElement?.closest?.('.prow');
    const entry = pr && [...playRows.values()].find(r => r.row === pr);
    if (entry) { rec = [...rows.values()].find(r => r.child === entry.child); }
  }
  if (!rec) { log(t('jtype.noTarget'), 'wrn'); return; }
  const cur = rec.joint.jointType;
  const next = cur === 'fixed' ? 'revolute' : 'fixed';
  selectionState.reselectAfterLoad = rec.child;        // keep selection/panel after the rebuild
  log(t('jtype.toggle', { joint: rec.joint.name, from: cur, to: next }));
  applyTypeChanges([{ name: rec.joint.name, parent: rec.parent,
                      child: rec.child, type: next }]);
}

// reverse a joint's + direction: negate its axis AND swap/negate its limits,
// patched straight into the served URDF (frame untouched; self-inverse -- press
// again to revert).  No yaml rebuild, so it works on any loaded URDF and the
// export reads it as-is.  Target = the selected link's joint, else the hovered
// axis (mirrors `t`).
export function applyAxisFlip(jointName, child) {
  if (!packageState.currentInfo) { return Promise.resolve(); }
  return queueEdit(post => saveAxisFlip(post, jointName, child));
}

async function saveAxisFlip(post, jointName, child) {
  log(t('flip.applying', { joint: jointName }));
  try {
    const r = await post('/api/set_axis', { joints: [jointName] });
    if (!r.applied?.length) { log(t('flip.noneMatched'), 'err'); return; }
    log(t('flip.done', { joint: jointName }), 'ok');
    if (r.not_saved?.length) { log(t('flip.notSaved', { joint: jointName }), 'err'); }
    selectionState.reselectAfterLoad = child;            // keep selection/panel after reload
    await loadRobot(packageState.currentInfo, { keepPose: true });
  } catch (e) {
    log(t('flip.fail', { e: e.message ?? e }), 'err');
  }
}

export function flipTargetJointAxis() {
  let rec = null;
  if (selectionState.selectedLink) {
    rec = [...rows.values()].find(r => r.child === selectionState.selectedLink);
  } else if (selectionState.hoveredAxis) {
    rec = rows.get(selectionState.hoveredAxis);
  }
  if (!rec) { log(t('flip.noTarget'), 'wrn'); return; }
  if (!takesAxis(rec.joint.jointType)) { log(t('flip.notMovable'), 'wrn'); return; }
  applyAxisFlip(rec.joint.name, rec.child);
}

// ---- 🛠 auto joint limits via the self-collision sweep -------------------
const autolimitsBtn = document.getElementById('autolimits');
autolimitsBtn.addEventListener('click', async () => {
  if (!packageState.currentInfo || packageState.dropMode) {
    log(t('auto.needPkg'), 'wrn');
    return;
  }
  autolimitsBtn.disabled = true;
  op('autoLimits', {});
  log(t('auto.sweepStart'));
  // Start ASYNC, then watch the unified /api/progress panel (via pollProgress)
  // for per-joint progress.  (Safe now: the sweep runs in a child process, so
  // polling no longer steals its GIL the way the old in-process sweep did.)
  showLoadbar(t('auto.sweepBar'), { indet: true });
  try {
    const md = document.getElementById('marginDeg')?.value || '2';
    const mm = document.getElementById('marginMm')?.value || '2';
    const resp0 = await fetch(
      `/api/auto_limits?margin_deg=${encodeURIComponent(md)}`
      + `&margin_mm=${encodeURIComponent(mm)}`);
    const data = await resp0.json();
    if (!resp0.ok || data.error) { throw new Error(data.error ?? resp0.status); }
    // unified progress: the sweep reports stages (load model -> sweep joints)
    // and per-joint frac into _prog; pollProgress paints them + returns results
    setProgressStop(() => fetch('/api/auto_limits/cancel').catch(() => {}));
    const { result, cancelled } = await pollProgress();
    if (cancelled) {
      hideLoadbar();
      log(t('auto.cancelled'), 'wrn');
      autolimitsBtn.disabled = false;
      return;
    }
    const results = (result && result.results) || [];
    const limited = results.filter(r => !r.continuous);
    const cont = results.filter(r => r.continuous);
    log(t('auto.sweepDone', { l: limited.length, c: cont.length }), 'ok');
    if (!results.length) {
      log(t('auto.noRot'), 'wrn');
      hideLoadbar();
      autolimitsBtn.disabled = false;
      return;
    }
    showLoadbar(t('auto.writeBar'), { indet: true });
    // the sweep is a long job and did not wait; writing its result is an edit
    await queueEdit(async post => {
      try {
        const r = await post('/api/set_limits', { limits: results, sweep: true });
        if (r.missed?.length) {
          log(t('auto.notMatched', { list: r.missed.join(', ') }), 'wrn');
        }
        log(t('auto.applied', { n: r.applied.length }), 'ok');
        await loadRobot(packageState.currentInfo, { keepPose: true });
      } catch (e) {
        hideLoadbar();
        log(t('auto.fail', { e: e.message ?? e }), 'err');
      }
    });
  } catch (e) {
    hideLoadbar();
    log(t('auto.fail', { e: e.message ?? e }), 'err');
  } finally {
    autolimitsBtn.disabled = false;
  }
});

