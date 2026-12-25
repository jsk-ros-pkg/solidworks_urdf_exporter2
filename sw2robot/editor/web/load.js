import { queueEdit } from './edit-queue.js';
import {
  addAxisMarkers, applyPoseDrag, axisGlyphs, axisMarkers,
} from './axis-markers.js';
import { buildGrid, fitView } from './batch-look.js';
import { clearBoxSelection } from './box-select.js';
import { setView } from './camera-reroot.js';
import {
  applyGroupVisualColors, hideLoadbar, meshStats, refreshCompMeta, showLoadbar,
} from './capture-progress.js';
import {
  alignBtn, jointsEl, mimicBar, portBtn, tfBtn, viewer,
} from './dom.js';
import { collPreviewClearOverlay, collPreviewReattach } from './coacd-preview.js';
import { cancelEndcoords, ecTool } from './endcoords-gizmo.js';
import { cancelExtraction, extracting } from './export-box.js';
import { refreshExportName } from './export-names.js';
import { clearFaceOverlay } from './face-pick.js';
import {
  addOriginTriad, addPortMarkers, clearPortMarkers, savedMats, setTF, tfOn,
  undimAll,
} from './frames.js';
import { isMultiDof, rows } from './joint-rows.js';
import { selectLink } from './link-info.js';
import {
  applyLinkVisibility, applyPersistedColors, hiddenLinks, initCollision,
} from './link-look.js';
import {
  syncClearMeshButton, syncSubassemblyAccessButton, syncSw2urdfButton,
} from './lists.js';
import { cancelMimic } from './mimic.js';
import { buildPlayRows, withJointOpSuppressed } from './play-mode.js';
import { refreshRootBox } from './root-frame.js';
import { refreshMassHeat } from './mass-heatmap.js';
import { mimicFollowers } from './selection.js';
import { _cancelTweens, _resetSessionLogs, op } from './session-log.js';
import {
  collisionState, loadState, mimicState, packageState, selectionState,
  treeState, viewState,
} from './state.js';
import { THREE } from './three-setup.js';
import { buildJointRows } from './tree.js';
viewer.addEventListener('urdf-processed', () => {
  if (treeState.pendingRobotViewMode) {
    treeState.robotViewMode = treeState.pendingRobotViewMode;
    treeState.pendingRobotViewMode = null;
  }
  const n = buildJointRows(viewer.robot);
  if (treeState.playMode) { buildPlayRows(viewer.robot); }   // keep the move panel in sync
  log(t('urdf.parsed', { n: Object.keys(viewer.robot.links).length, m: n }), 'ok');
});

function captureJointAngles(robot) {
  const angles = {};
  for (const [n, j] of Object.entries(robot?.joints ?? {})) {
    if (j.jointType !== 'fixed' && !j.mimicJoint) {
      angles[n] = { type: j.jointType, values: j.jointValue.slice() };
    }
  }
  return angles;
}

// the same angles keyed by each joint's CHILD link: a joint rename keeps the
// child's name, so the restore can still find the joint by it
function childLinkOf(j) { return j.children.find(c => c.isURDFLink)?.name ?? null; }
function captureAnglesByChild(robot) {
  const byChild = {};
  for (const j of Object.values(robot?.joints ?? {})) {
    const c = childLinkOf(j);
    if (c && j.jointType !== 'fixed' && !j.mimicJoint) {
      byChild[c] = { type: j.jointType, values: j.jointValue.slice() };
    }
  }
  return byChild;
}

// a captured pose fits a joint of the same type, or one scalar joint another
function poseFits(j, pose) {
  return j.jointType !== 'fixed' && !j.mimicJoint && (j.jointType === pose.type
    || (!isMultiDof(j.jointType) && !isMultiDof(pose.type)));
}

function removeLoadCover() {
  if (loadState.loadCover) {
    loadState.loadCover.removeFromParent();
    loadState.loadCover = null;
    viewer.redraw();
  }
}

viewer.addEventListener('geometry-loaded', () => {
  const gen = startedGen;
  if (!viewer.robot) {           // the viewer ended this load with no robot
    loadFailed(gen, t('urdf.seeConsole'));
    return;
  }
  try {
    showLoadedRobot(gen);
  } catch (e) {
    endLoad(gen, false);         // a broken handler must not hold the load open
    throw e;
  }
});

function showLoadedRobot(gen) {
  applyGroupVisualColors(viewer.robot);
  hideLoadbar();
  document.getElementById('loadbackdrop').style.display = 'none';  // new model in
  log(t('mesh.allLoaded'), 'ok');
  _cancelTweens();               // a replay ease must not keep driving the NEW robot
  const restore = loadState.pendingRestore;
  loadState.pendingRestore = null;
  const loaded = viewer.robot;
  // urdf-viewer has already put the new robot in the scene, but its pose, the
  // camera follow and the cover removal wait for the frame below -- and the
  // viewer's own render loop runs first in that frame.  Drawn now, the new
  // robot (unposed, before the camera follows a re-root) would share a frame
  // with the cover clone of the old one, and on a busy machine that frame stays
  // up for the whole setup.  Keep it out of the picture until the callback
  // shows it and drops the cover in the same task: one frame shows the old
  // model, the next the new one.
  if (loadState.loadCover) { loaded.visible = false; }
  requestAnimationFrame(() => {
    // A reload can start between this event and the frame (clearing viewer.robot
    // or swapping in the next model): this robot is gone, and the next load's own
    // geometry-loaded will set its scene up.  Hand it the pending restore.
    if (!viewer.robot || viewer.robot !== loaded) {
      if (restore && !loadState.pendingRestore) { loadState.pendingRestore = restore; }
      endLoad(gen, false);       // cleared away; a newer load ends with its own
      return;
    }
    let shown = false;
    try {
      setUpLoadedRobot(restore);
      shown = true;
    } finally {
      // even if a step above threw (the error still surfaces), never leave the
      // new robot hidden behind a stale cover, nor the load open
      loaded.visible = true;
      removeLoadCover();
      endLoad(gen, shown);
    }
  });
  statusEl.textContent = t('status.summary', {
    links: Object.keys(viewer.robot.links).length,
    joints: buildJointRows(viewer.robot),
    done: meshStats.done, want: meshStats.want,
    tail: meshStats.fail ? t('status.summaryFail', { n: meshStats.fail })
                         : t('status.summaryOk') });
}

// scene setup for a robot urdf-viewer has just finished loading; runs in the
// first frame after geometry-loaded, while the robot is still hidden (above)
function setUpLoadedRobot(restore) {
  addAxisMarkers(viewer.robot);
  addOriginTriad(viewer.robot);
  addPortMarkers(viewer.robot);  // dummy_link ports (mesh-less, else unseen)
  applyPoseDrag();               // keep orbit/pose mode across reloads
  buildGrid();
  hiddenLinks.forEach(n => applyLinkVisibility(n));
  viewState.tfNodes = [];                  // old robot's TF nodes died with it
  undimAll();                    // restore shared (cached) materials!
  applyPersistedColors();        // re-paint server-saved colour overrides
  refreshMassHeat();             // ...then re-apply the heat view over them
  collisionState.collisionLinks = new Set();    // fresh meshes wear no stale red
  initCollision();
  collPreviewReattach();
  if (tfOn()) { setTF(true); }
  if (restore) {
    // joint edit reload: keep the camera, put the pose back
    let n = 0;
    withJointOpSuppressed(() => {
      for (const [name, pose] of Object.entries(restore.angles)) {
        const j = viewer.robot.joints[name];
        if (j && poseFits(j, pose)) {
          viewer.setJointValue(name, ...pose.values);
          n += 1;
        }
      }
      // joints the names above missed (renamed): find them by child link
      for (const [name, j] of Object.entries(viewer.robot.joints)) {
        const pose = restore.byChild?.[childLinkOf(j)];
        if (!(name in restore.angles) && pose !== undefined && poseFits(j, pose)) {
          viewer.setJointValue(name, ...pose.values);
          n += 1;
        }
      }
    });
    if (restore.linkWorlds) {
      // the model jumped in scene space (re-root / root frame change):
      // move the CAMERA by the same rigid transform so the view looks
      // unchanged.  Any link present before and after gives it to us.
      viewer.robot.updateMatrixWorld(true);
      for (const [name, oldW] of restore.linkWorlds) {
        // 'base_link' names a DIFFERENT physical link after a re-root
        if (name === 'base_link') { continue; }
        const l = viewer.robot.links[name];
        if (!l) { continue; }
        const S = l.matrixWorld.clone()
          .multiply(oldW.clone().invert());
        viewer.camera.position.applyMatrix4(S);
        viewer.controls.target.applyMatrix4(S);
        const R = new THREE.Matrix4().extractRotation(S);
        viewer.camera.up.transformDirection(R);
        viewer.camera.updateProjectionMatrix();
        viewer.controls.update();
        log(t('reroot.camFollow'), 'ok');
        break;
      }
    }
    buildJointRows(viewer.robot);
    viewer.redraw();
    log(t('pose.restored', { n }), 'ok');
  } else {
    fitView();
  }
  if (selectionState.reselectAfterLoad) {
    const rl = selectionState.reselectAfterLoad; selectionState.reselectAfterLoad = null;
    if (viewer.robot.links[rl]) { selectLink(rl); }   // keep the panel open
  }
}
// the load ended with no robot (its URDF was not fetched or not parsed, see
// three-setup.js): say so where the user looks; the next edit still goes on
function loadFailed(gen, detail) {
  try {
    treeState.pendingRobotViewMode = null;
    removeLoadCover();
    hideLoadbar();
    document.getElementById('loadbackdrop').style.display = 'none';
    const msg = t('urdf.error', { detail });
    log(msg, 'err');
    statusEl.textContent = msg;
  } finally {
    endLoad(gen, false);         // the failure is what the view shows now
  }
}
viewer.addEventListener('urdf-error', e => {
  loadFailed(startedGen, e.detail ?? t('urdf.seeConsole'));
});

export function resetPose() {
  let n = 0;
  withJointOpSuppressed(() => {
    for (const j of Object.values(viewer.robot?.joints ?? {})) {
      if (j.jointType !== 'fixed' && !j.mimicJoint) {
        viewer.setJointValue(j.name, ...j.jointValue.map(() => 0));
        n += 1;
      }
    }
  });
  if (n) { op('resetPose', { n }); }   // one action, not n joint edits
}
document.getElementById('reset').addEventListener('click', resetPose);

// reset the VIEWER to the just-loaded state -- neutral pose, default camera,
// nothing selected, every transient tool/overlay closed.  NOT a data reload:
// joint TYPE/limit edits persist (they live in the URDF); only the live view
// state is cleared.
export function resetView() {
  if (mimicState.mimicMode) { cancelMimic(); }
  if (ecTool) { cancelEndcoords(); }
  resetPose();
  selectLink(null);
  clearBoxSelection();
  alignBtn.classList.remove('active');
  portBtn.classList.remove('active');
  clearFaceOverlay();
  viewState.orbitBaseLink = null;          // orbit base back to the robot centre
  setView('iso');
  log(t('view.reset'), 'ok');
}
document.getElementById('resetview').addEventListener('click', resetView);

// Empty the viewer entirely (unlike resetView, which only returns the loaded
// robot to its initial pose/camera).  The server package stays open, so 🗄 /
// the recent list re-open it.  Markers (axis meshes, TF triads) are parented to
// the robot's joints/links, so removing the robot drops them too; we only have
// to undim the SHARED materials TF may have dimmed and clear the JS-side state.
function clearViewer() {
  if (extracting) { cancelExtraction(); return; }  // interrupt a running extract
  if (!viewer.robot) { return; }                 // already empty
  op('clearViewer', {});
  if (mimicState.mimicMode) { cancelMimic(); }
  if (ecTool) { cancelEndcoords(); }
  selectLink(null);
  clearBoxSelection();
  clearFaceOverlay();
  clearPortMarkers();
  collPreviewClearOverlay();
  alignBtn.classList.remove('active');
  portBtn.classList.remove('active');
  undimAll();                                    // restore TF-dimmed materials
  tfBtn.classList.remove('active');
  viewState.tfNodes = [];                                  // gone with the robot tree
  axisMarkers.clear();                           // gone with the robot tree
  axisGlyphs.clear();                            // gone with the robot tree
  clearTimeout(collisionState.colPoll); collisionState.colPoll = 0;            // stop self-collision polling
  // The in-flight collision request releases its slot when it completes.
  collisionState.colReady = false; collisionState.colQueued = false;
  removeLoadCover();
  const r = viewer.robot;
  if (r && r.parent) { r.parent.remove(r); }
  viewer.robot = null;
  treeState.robotViewMode = 'normal';
  treeState.pendingRobotViewMode = null;
  jointsEl.innerHTML = '';
  rows.clear();
  document.getElementById('selbar').style.display = 'none';
  document.getElementById('linkinfo').style.display = 'none';
  hideLoadbar();
  document.getElementById('emptyprompt').style.display = '';
  packageState.currentInfo = null;
  syncSubassemblyAccessButton();
  syncSw2urdfButton();
  document.getElementById('title').textContent = t('ui.title');
  document.title = 'sw2robot';
  statusEl.textContent = t('view.cleared');
  viewer.redraw();
  _resetSessionLogs();           // emptied the viewer -> start a fresh recording
  log(t('view.cleared'), 'ok');
}
document.getElementById('clearview').addEventListener('click', clearViewer);

// ---- saved configurations -----------------------------------------------
// A package extracted with --all-configurations lists its saved
// configurations; picking one rebuilds the package from that snapshot on the
// server (no SolidWorks) and reloads the robot.
function syncOfflineConfigurations(info) {
  const picker = document.getElementById('offline-config');
  const names = info.offline_configurations || [];
  picker.hidden = names.length < 2;
  const warning = document.getElementById('configuration-warning');
  warning.textContent = info.configuration_warning || '';
  warning.hidden = !info.configuration_warning;
  picker.title = t('cfg.offline');
  picker.setAttribute('aria-label', picker.title);
  picker.replaceChildren(...names.map(name => new Option(name, name)));
  picker.value = info.configuration || '';
  picker.onchange = async () => {
    picker.disabled = true;
    const configuration = picker.value;
    await queueEdit(async post => {
      try {
        const updated = await post('/api/configuration', { configuration });
        log(t('cfg.switched', { c: updated.configuration }), 'ok');
        await loadRobot(updated);
      } catch (err) {
        picker.value = info.configuration || '';
        log(String(err.message || err), 'err');
        statusEl.textContent = String(err.message || err);
      } finally {
        picker.disabled = false;
      }
    });
  };
}

// ---- loading entry points -----------------------------------------------
// Each load counts one generation and ends in one place, endLoad, for every
// way it can end: set up in the scene, its URDF not fetched or not parsed
// (urdf-error), no robot from the viewer, an exception in our own setup,
// cleared away, or replaced by a later load (which ends it with its own end).
// loadRobot's promise resolves once the view has taken the load in (the robot
// set up, or its failure shown, and the root box holding the root frame it was
// loaded with) -- or once LOAD_STALL_MS pass with no progress at all, which
// is said in the log: with no animation frame (a hidden tab) or a URDF
// request never answered, the load does not end, and an edit waiting for it
// (edit-queue.js) must not keep the next ones from being sent.
// loadGeneration() is the generation the view shows, null while the last
// load is on its way or did not show: an edit that changes the view in place
// applies only to the generation it was made for (rootPoseApplied).
const LOAD_STALL_MS = 10000;
let loadGen = 0;
let startedGen = 0;              // the load the viewer last started to fetch
let shownGen = null;
let loadWaiters = [];
export function loadGeneration() { return shownGen; }
viewer.addEventListener('urdf-change', () => { startedGen = loadGen; });
function endLoad(gen, shown) {
  if (gen !== loadGen) { return; }   // replaced: the later load ends it
  const w = loadWaiters;
  loadWaiters = [];
  w.forEach(resolve => resolve(shown));
}
// `tookIn`, or LOAD_STALL_MS without a mesh requested or answered, said once
function boundedWait(tookIn) {
  return new Promise(resolve => {
    const progress = () => meshStats.want + meshStats.done + meshStats.fail;
    let seen = progress();
    const timer = setInterval(() => {
      if (progress() !== seen) { seen = progress(); return; }
      clearInterval(timer);
      log(t('load.stalled', { s: LOAD_STALL_MS / 1000 }), 'wrn');
      resolve();
    }, LOAD_STALL_MS);
    tookIn.then(() => { clearInterval(timer); resolve(); });
  });
}
export function loadRobot(info, { drop = false, keepPose = false,
                           followCamera = false, previewOnly = false,
                           restoreAngles = null, renamed = false } = {}) {
  // a keepPose reload is the SAME session (edit rebuild); anything else is a
  // fresh package -> drop the old actions/camera so they can't replay onto it
  if (!keepPose) { _resetSessionLogs(); }
  // a fresh package must not inherit another robot's collision overlay (it
  // would be reattached by link name); only keepPose reloads reattach it
  if (!keepPose) { collPreviewClearOverlay(); }
  op('loadRobot', { name: info?.name, keepPose, drop, previewOnly });
  treeState.pendingRobotViewMode = previewOnly ? 'collapsed_preview' : 'normal';
  cancelEndcoords();        // a rebuild invalidates any open placement session
  document.getElementById('emptyprompt').style.display = 'none';
  if (((keepPose || followCamera) && viewer.robot) || restoreAngles) {
    const angles = restoreAngles || captureJointAngles(viewer.robot);
    let linkWorlds = null;
    if (followCamera) {
      viewer.robot.updateMatrixWorld(true);
      linkWorlds = new Map();
      for (const [n, l] of Object.entries(viewer.robot.links)) {
        linkWorlds.set(n, l.matrixWorld.clone());
      }
    }
    // only a rename keeps every joint's child link: after a re-root a link
    // may hang from a different joint
    const byChild = renamed && viewer.robot ? captureAnglesByChild(viewer.robot) : null;
    loadState.pendingRestore = { angles, byChild, linkWorlds };
  }
  packageState.dropMode = drop;
  if (drop) {
    packageState.currentInfo = null;
    viewer.urlModifierFunc = null;
  } else {
    viewer.urlModifierFunc = null;
    if (!previewOnly) {
      // a freshly opened package starts on the variant it was opened with
      // (--variant), an edit reload keeps the one the panels show
      if (!keepPose && info?.urdf !== packageState.currentInfo?.urdf) {
        treeState.variant = info?.variant ?? null;
      }
      packageState.currentInfo = info;
    }
  }
  syncSubassemblyAccessButton();
  syncSw2urdfButton();
  syncClearMeshButton();
  refreshExportName();          // export field placeholder follows the open pkg
  // cover the reload gap with a display-only clone of the current robot
  // (same world pose -> the swap is pixel-invisible); geometry/materials
  // are shared so this costs milliseconds
  const coverable = !drop && keepPose && viewer.robot?.parent;
  // A robot still hidden by geometry-loaded (this reload came before its setup
  // frame) is not what the screen shows: the cover in place is, so keep it.
  if (!(coverable && loadState.loadCover && !viewer.robot.visible)) {
    removeLoadCover();
    if (coverable) {
      loadState.loadCover = viewer.robot.clone(true);
      loadState.loadCover.traverse(c => { c.raycast = () => {}; });
      viewer.robot.parent.add(loadState.loadCover);
    }
  }
  meshStats.want = meshStats.done = meshStats.fail = 0;
  jointsEl.innerHTML = '';
  rows.clear();
  savedMats.clear();              // old robot's meshes are discarded anyway
  selectionState.selectedLink = null;
  selectionState.jpSync = null;                  // the old #linkinfo panel died with robot
  selectionState.selVis = null;                  // died with the old robot
  selectionState.selAxisJoint = null;            // markers are rebuilt by addAxisMarkers
  if (mimicState.mimicMode) {                // a reload ends any open mimic session
    mimicState.mimicMode = false; mimicState.mimicMaster = mimicState.mimicMasterChild = null;
    mimicFollowers.clear(); mimicBar.style.display = 'none';
  }
  clearFaceOverlay();
  document.getElementById('selbar').style.display = 'none';
  document.getElementById('linkinfo').style.display = 'none';
  document.getElementById('title').textContent = info.name;
  syncOfflineConfigurations(info);
  document.title = `${info.name} — sw2robot`;
  loadGen += 1;
  const gen = loadGen;
  shownGen = null;
  // a dropped file may set the same URL again, which the viewer ignores
  const shown = drop ? null : new Promise(resolve => loadWaiters.push(resolve));
  let rootBox = null;
  if (!drop) {
    rootBox = refreshRootBox({ resetBaseline: true });
    if (!previewOnly) { refreshCompMeta(); }
  }
  statusEl.textContent = t('status.loadingUrdf');
  log(t('urdf.loading', { urdf: info.urdf }));
  // centre bar only when the load is actually noticeable (300 ms grace:
  // cached edit-reloads finish before it ever appears)
  showLoadbar(t('urdf.loadingBar', { name: info.name }), { indet: true, delay: 300 });
  // cache-bust so a rebuilt URDF is never served stale by the browser
  viewer.urdf = drop ? info.urdf : servedUrdfUrl(info);
  return boundedWait(Promise.all([shown, rootBox]).then(([ok]) => {
    if (ok && gen === loadGen) { shownGen = gen; }
  }));
}

// the URL of the URDF the server builds for `info`, as the viewer loads it
// (cache-busted, so a rebuilt URDF is never served stale)
export function servedUrdfUrl(info) {
  return info.urdf + '?v=' + Date.now() + (viewState.mergedView ? '&merged=1' : '');
}

