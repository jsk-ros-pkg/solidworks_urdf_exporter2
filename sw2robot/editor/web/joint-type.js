import { addAxisMarkers, axisMemory } from './axis-markers.js';
import {
  hideLoadbar, pollProgress, refreshCompMeta, setProgressStop, showLoadbar,
} from './capture-progress.js';
import { viewer } from './dom.js';
import { isMultiDof, playRows, rows } from './joint-rows.js';
import { selectLink } from './link-info.js';
import { loadRobot } from './load.js';
import { buildPlayRows, withJointOpSuppressed } from './play-mode.js';
import { refreshHistory } from './root-frame.js';
import { op } from './session-log.js';
import { packageState, selectionState, treeState } from './state.js';
import { THREE } from './three-setup.js';
import { buildJointRows } from './tree.js';
// set joint type(s).  A fixed<->movable flip NEVER changes topology (same links,
// joint names and tree -- only the joint's type + <axis>/<limit> presence; the
// exporter even writes a ghost <axis> on fixed joints), so we apply it INSTANTLY
// in the live model and persist (patch joints.yaml + rebuild URDF) in the
// BACKGROUND -- no full reload / mesh re-parse on the happy path, hence no lag.
// The rebuild can still move the child's frame; once it is saved the live
// model takes the rebuilt frame in place too (see moveChildFrame).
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
  if (type === 'fixed') {
    if (j.jointType !== 'fixed') {
      axisMemory.set(j.name, j.axis.toArray());  // remember for un-fixing later
      withJointOpSuppressed(() => j.setJointValue(0));   // rest before locking
    }
    j.jointType = 'fixed';
    return;
  }
  // -> movable: ensure a usable axis (a freshly un-fixed joint may carry none)
  const arr = jointAxisArray(j) ?? [0, 0, 1];
  if (!j.axis) { j.axis = new THREE.Vector3(); }
  j.axis.set(arr[0], arr[1], arr[2]).normalize();
  j.jointType = type;
  // the range and physics are the build's to decide: until the rebuild
  // answers (takeRebuiltJoint), the panel offers none of them
  j.awaitingFile = true;
  withJointOpSuppressed(() => j.setJointValue(0));
}

// the joint elements the build writes for a joint's type: after a type flip
// the live joint takes every one of them from the rebuilt URDF
const JOINT_FILE_TAGS = ['limit', 'dynamics', 'safety_controller',
  'calibration', 'mimic', 'axis'];
// take what the rebuilt URDF says about joint `j` (`xml`: its <joint>
// element from /api/set_types) into the live joint: its URDF node, the
// loader's range and axis.  Meshes and the frame are left as they are.
function takeRebuiltJoint(j, xml) {
  delete j.awaitingFile;
  const built = xml && new DOMParser().parseFromString(xml, 'application/xml')
    .documentElement;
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
// move joint `j`'s child frame to where the rebuilt URDF has it; `origins` is
// /api/set_types' joint name -> {xyz, rpy, axis}.  Returns whether it moved.
function moveChildFrame(j, origins) {
  const built = origins[j.name];
  const el = kidEl(j, 'origin');
  if (!built) { return false; }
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
    premultiply(c, Dinv);
    if (c.isURDFJoint && origins[c.name]) { setOriginAttrs(c, origins[c.name]); }
  }
  j.matrixWorldNeedsUpdate = true;
  return true;
}

// serialize the background persists: the editor server is threaded, so two
// overlapping /api/set_types calls would race the shared joints.yaml + build()
export let typePersistChain = Promise.resolve();

async function persistTypeChanges(changes, { reload = false } = {}) {
  try {
    const resp = await fetch('/api/set_types', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ changes }) });
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    refreshHistory();
    if (r.missed?.length) {
      log(t('types.notFound', { list: r.missed.join(', ') }), 'wrn');
    } else if (!r.applied?.length) {
      log(t('types.noneMatched'), 'err');
    } else {
      log(t('types.saved', { n: r.applied.length }), 'ok');
      // a mass-only toggle changes geometry (strip/restore + fold), so the
      // optimistic patch was skipped -- reload to show the new link set
      if (reload && packageState.currentInfo) {
        await refreshCompMeta();
        loadRobot(packageState.currentInfo, { keepPose: true });
        return;
      }
      // the in-place patch kept each joint's old frame and offered none of
      // its range or physics: take the rebuilt frame where the rebuild moved
      // it, and everything the file says about each changed joint
      const origins = r.origins ?? {};
      for (const ch of changes) {
        const j = viewer.robot?.joints[ch.name];
        if (!j) { continue; }
        moveChildFrame(j, origins);
        takeRebuiltJoint(j, r.joints?.[ch.name]);
      }
      refreshAfterTypeChange();
      return;
    }
    // anything the optimistic view changed but the file did NOT accept -> resync
    // the live model from the server's URDF so the editor never drifts.
    if (packageState.currentInfo) { loadRobot(packageState.currentInfo, { keepPose: true }); }
  } catch (e) {
    log(t('types.applyFail', { e: e.message ?? e }), 'err');
    if (packageState.currentInfo) { loadRobot(packageState.currentInfo, { keepPose: true }); }
  }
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
    typePersistChain = typePersistChain
      .then(() => persistTypeChanges(changes, { reload: true }));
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
  typePersistChain = typePersistChain
    .then(() => persistTypeChanges(changes));
  return true;                         // the panel/rows were rebuilt in place
}

// write one joint's travel range to joints.yaml (lower/upper, in NATIVE units:
// rad for revolute, m for prismatic) and rebuild -- shares /api/set_limits with
// the auto-limit sweep, so a joint with no SolidWorks limit mate is editable too
// `bounds` holds only the ends the user changed ({lower?, upper?}); the
// server keeps an end not sent as the file has it
export async function applyJointLimits(child, bounds) {
  if (!packageState.currentInfo) {
    selectionState.reselectAfterLoad = null;
    return;
  }
  log(t('limits.applying'));
  statusEl.textContent = t('status.rebuilding');
  try {
    await typePersistChain;          // after any type change still being saved
    const resp = await fetch('/api/set_limits', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ limits: [{ child, ...bounds, continuous: false }] }) });
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    if (!r.applied?.length) {
      log(t('limits.noneMatched', { child }), 'err');
      selectionState.reselectAfterLoad = null;
      return;
    }
    log(t('limits.done'), 'ok');
    loadRobot(packageState.currentInfo, { keepPose: true });
    refreshHistory();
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
export async function applyAxisFlip(jointName, child) {
  if (!packageState.currentInfo) { return; }
  log(t('flip.applying', { joint: jointName }));
  try {
    const resp = await fetch('/api/set_axis', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ joints: [jointName] }) });
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    if (!r.applied?.length) { log(t('flip.noneMatched'), 'err'); return; }
    log(t('flip.done', { joint: jointName }), 'ok');
    if (r.not_saved?.length) { log(t('flip.notSaved', { joint: jointName }), 'err'); }
    selectionState.reselectAfterLoad = child;            // keep selection/panel after reload
    loadRobot(packageState.currentInfo, { keepPose: true });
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
  if (['fixed', 'floating'].includes(rec.joint.jointType)) { log(t('flip.notMovable'), 'wrn'); return; }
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
    const resp = await fetch('/api/set_limits', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ limits: results, sweep: true }) });
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    if (r.missed?.length) {
      log(t('auto.notMatched', { list: r.missed.join(', ') }), 'wrn');
    }
    log(t('auto.applied', { n: r.applied.length }), 'ok');
    loadRobot(packageState.currentInfo, { keepPose: true });
    refreshHistory();
  } catch (e) {
    hideLoadbar();
    log(t('auto.fail', { e: e.message ?? e }), 'err');
  } finally {
    autolimitsBtn.disabled = false;
  }
});

