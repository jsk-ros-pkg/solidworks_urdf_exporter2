import { refreshCompMeta } from './capture-progress.js';
import { queueEdit } from './edit-queue.js';
import { viewer } from './dom.js';
import { cancelEndcoords } from './endcoords-gizmo.js';
import { originTriad } from './frames.js';
import {
  fetchServedUrdf, loadGeneration, loadRobot, ServedUrdfError,
} from './load.js';
import { op } from './session-log.js';
import { packageState, treeState } from './state.js';
import { THREE } from './three-setup.js';
import { refreshRootCompLabels } from './tree.js';
// ---- root frame box: +-90 deg buttons + numeric rpy(deg)/xyz(mm) --------
// Root-frame edits do not reload the robot: the model's internal geometry is
// unchanged, so we re-pose the robot object so the new root frame sits on
// the world origin (seatRobot) -- the same picture a rebuild or a reload
// of the new URDF gives.  The camera stays put.  The server rebuild
// (persisting the URDF) happens in the background.  The one exception is a
// mirrored limb whose plane the server renamed for the new root frame (see
// rootPoseApplied).
const D2R = Math.PI / 180;
let rootAtLoad = new THREE.Matrix4();   // yaml root offset when URDF loaded
let rootDelta = new THREE.Matrix4();    // load frame -> CURRENT root frame (urdfFrameOf)

function rootMat(rpy, xyz) {
  // URDF semantics: rotate, then translate in the rotated frame
  const m = new THREE.Matrix4().makeRotationFromEuler(
    new THREE.Euler(rpy[0], rpy[1], rpy[2], 'ZYX'));
  const t = new THREE.Vector3(...xyz)
    .applyMatrix4(new THREE.Matrix4().extractRotation(m));
  m.setPosition(t);
  return m;
}

function setRootFields(rpy, xyz) {
  ['r_r', 'r_p', 'r_y'].forEach((id, i) => {
    document.getElementById(id).value = (rpy[i] / D2R).toFixed(1);
  });
  ['r_x', 'r_yy', 'r_z'].forEach((id, i) => {
    document.getElementById(id).value = (xyz[i] * 1000).toFixed(1);
  });
}

export async function refreshRootBox({ resetBaseline = false } = {}) {
  try {
    const r = await (await fetch('/api/root_pose')).json();
    if (r.error) { return; }
    setRootFields(r.rpy, r.xyz);
    packageState.rootBaseName = r.base ?? null;
    refreshRootCompLabels();
    if (resetBaseline) {
      rootAtLoad = rootMat(r.rpy, r.xyz);
      rootDelta.identity();
    }
  } catch { /* no package yet */ }
}

// Pose the loaded robot so its CURRENT root frame sits on the world origin --
// exactly where a rebuild or a reload of the new URDF draws it.  The robot's
// local frame stays the LOAD-time root frame (rootDelta maps between them).
// This is the one place the drawn robot moves without a reload, so it tells
// every view derived from the drawn robot (world boxes, markers, highlights)
// with the viewer event ROBOT_REPOSED; a reload rebuilds those views itself.
export const ROBOT_REPOSED = 'robot-reposed';
export function seatRobot() {
  if (!viewer.robot) { return; }
  rootDelta.clone().invert().decompose(viewer.robot.position,
                                       viewer.robot.quaternion, viewer.robot.scale);
  viewer.robot.scale.set(1, 1, 1);
  viewer.robot.updateMatrixWorld(true);
  viewer.dispatchEvent(new Event(ROBOT_REPOSED));
}

// The frame a link's URDF numbers are written in -- its <inertial>, the
// origin of a port added to it, the planes of the root frame -- as a matrix in
// the drawn link's own frame.  The drawn robot keeps the link frames of the
// URDF it was loaded from; an in-place root pose (applyRootPose) moves only
// the root link's, which IS the root frame: rootDelta.  Every view that
// places a link's URDF numbers in the scene asks here.
export function urdfFrameOf(link) {
  return link && link === viewer.robot ? rootDelta.clone() : new THREE.Matrix4();
}

// re-pose the drawn model so the new root frame is the world origin, which is
// what the next rebuild / reload shows too (keeping the model still here made
// it jump at the next, unrelated, rebuild).  `builtRoot` is the root link's
// <link> element in the URDF rebuilt for that root frame: the root link's
// inertial is written in its frame, so the drawn root link takes it with the
// frame (the rest of the link, its meshes and joints, stays as drawn).
function applyRootPose(rpy, xyz, builtRoot) {
  const node = viewer.robot.urdfNode;
  [...node.children].filter(e => e.tagName === 'inertial').forEach(e => e.remove());
  const inertial = [...builtRoot.children].find(e => e.tagName === 'inertial');
  if (inertial) { node.append(node.ownerDocument.importNode(inertial, true)); }
  rootDelta = rootAtLoad.clone().invert().multiply(rootMat(rpy, xyz));
  if (originTriad) {
    rootDelta.decompose(originTriad.position, originTriad.quaternion,
                        originTriad.scale);
    originTriad.scale.set(1, 1, 1);
  }
  seatRobot();
  viewer.redraw();
  setRootFields(rpy, xyz);
}

// After /api/set_root_pose: re-seat the drawn robot.  A mirrored limb is
// reflected through a plane of the root frame, so the server names the same
// plane in the new frame to keep the copy in place; the generated links'
// frames and meshes follow the plane's name, so the robot is read again.
// `made` is the load generation the request was sent for (loadGeneration):
// `rootDelta` is relative to the root frame of that load, so when the robot
// was loaded again meanwhile, or the view did not show that load (null: on
// its way, failed or stalled), the pose is not applied in place but read with
// the new URDF.
// In place, the page's link data become the rebuilt URDF's: the root link's
// inertial from the served URDF (applyRootPose), the server's per-link
// tables (mass list, heat map) from refreshCompMeta, and the views drawn from
// them follow ROBOT_REPOSED.  An open port placement is relative to the old
// root link frame and ends, as a reload ends it.
export async function rootPoseApplied(r, made) {
  const info = packageState.currentInfo;
  if (!info) { return; }
  const reload = () => loadRobot(info, { keepPose: true });
  if (made === null || made !== loadGeneration() || r.mirror_planes_renamed?.length) {
    await reload();
    return;
  }
  let doc;
  try {
    doc = await fetchServedUrdf(info);
  } catch (e) {
    if (!(e instanceof ServedUrdfError)) { throw e; }
    // the reload reads it once more and shows the result, or says why not
    log(t('urdf.rereadFail', { e: e.message }), 'wrn');
    await reload();
    return;
  }
  const rootName = viewer.robot?.name;
  const builtRoot = [...doc.documentElement.children].find(e =>
    e.tagName === 'link' && e.getAttribute('name') === rootName);
  // loaded again while the URDF was read, or another root link: read it all
  if (made !== loadGeneration() || !builtRoot) {
    await reload();
    return;
  }
  cancelEndcoords();
  applyRootPose(r.rpy, r.xyz, builtRoot);     // in-place: no reload, no flash
  await refreshCompMeta();
}

function postRootPose(body, what) {
  op('rootPose', { what });
  return queueEdit(async post => {
    if (!packageState.currentInfo) {
      log(t('root.needPkg'), 'wrn');
      return;
    }
    log(t('root.doing', { what }));
    try {
      const made = loadGeneration();
      const r = await post('/api/set_root_pose', body);
      await rootPoseApplied(r, made);
      refreshHistory();             // an in-place pose loads no robot
      log(t('root.ok'), 'ok');
      statusEl.textContent = t('root.okStatus');
    } catch (e) {
      log(t('root.fail', { e: e.message ?? e }), 'err');
      // the fields show the server's root frame again, not the refused one
      await refreshRootBox();
    }
  });
}

document.querySelectorAll('#rootbox .rot').forEach(b =>
  b.addEventListener('click', () => {
    const rpy = [0, 0, 0];
    rpy[Number(b.dataset.ax)] = Number(b.dataset.s) * Math.PI / 2;
    postRootPose({ rpy }, t('root.rotating', { dir: b.textContent }));
  }));
// numeric fields apply LIVE (Enter / focus-out), no Set button needed
function applyRootFields() {
  const deg = id => (parseFloat(document.getElementById(id).value) || 0);
  postRootPose({ absolute: {
    rpy: [deg('r_r') * D2R, deg('r_p') * D2R, deg('r_y') * D2R],
    xyz: [deg('r_x') / 1000, deg('r_yy') / 1000, deg('r_z') / 1000] } },
    t('root.settingNumeric'));
}
['r_r', 'r_p', 'r_y', 'r_x', 'r_yy', 'r_z'].forEach(id =>
  document.getElementById(id).addEventListener('change', applyRootFields));

// ---- undo / redo (server-side yaml snapshots) ----------------------------
const undoBtn = document.getElementById('undo');
const redoBtn = document.getElementById('redo');

// Called by loadRobot for every robot it loads (a reload, another package or
// variant, a fresh page), and after an edit that loads none.
export async function refreshHistory() {
  try {
    const h = await (await fetch('/api/history')).json();
    undoBtn.disabled = !h.undo?.length;
    redoBtn.disabled = !h.redo?.length;
    undoBtn.title = h.undo?.length
      ? t('hist.undoTitle', { label: h.undo[h.undo.length - 1] })
      : t('hist.undoEmpty');
    redoBtn.title = h.redo?.length
      ? t('hist.redoTitle', { label: h.redo[h.redo.length - 1] })
      : t('hist.redoEmpty');
  } catch { /* no package yet */ }
}

export function doHistory(which) {
  op(which);
  // in the line of edits: a type flip still being saved is answered first
  return queueEdit(async post => {
    if (!packageState.currentInfo) { return; }
    try {
      const r = await post('/api/' + which);
      log(t('hist.done', { which, label: r.label }), 'ok');
      await loadRobot(packageState.currentInfo, { keepPose: true });
      refreshRootBox();
      // the open sub-assembly card shows yaml state the undo just changed
      treeState.refreshSubasmCard?.();
    } catch (e) {
      log(t('hist.fail', { which, e: e.message ?? e }), 'wrn');
    }
  });
}
undoBtn.addEventListener('click', () => doHistory('undo'));
redoBtn.addEventListener('click', () => doHistory('redo'));
window.addEventListener('keydown', ev => {
  if (document.querySelector('dialog:modal')
      || /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName)
      || document.activeElement?.isContentEditable) {
    return;
  }
  if ((ev.ctrlKey || ev.metaKey) && !ev.shiftKey
      && ev.key.toLowerCase() === 'z') {
    ev.preventDefault();
    doHistory('undo');
  } else if ((ev.ctrlKey || ev.metaKey)
             && (ev.key.toLowerCase() === 'y'
                 || (ev.shiftKey && ev.key.toLowerCase() === 'z'))) {
    ev.preventDefault();
    doHistory('redo');
  }
});

