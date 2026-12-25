// ---- CAD sub-assembly groups in the link tree (issue #596) -----------------
// The "subassembly" tree mode shows one collapsible header row per CAD
// sub-assembly instance, nested as in the FeatureManager tree, with the link
// rows inside.  It changes only the view: the build never reads any of this.
//
// Each link's CAD path comes from /api/components (compMeta[link].cad_path,
// Name2 segments from the top assembly down to the link's own component).  A
// link without one (a coordinate-system frame, a generated link) sits in the
// group of its kinematic parent.
//
// The fold state, the tree mode and the frame toggle are remembered per
// package in localStorage, so they survive reloads and rebuilds.
import { viewer } from './dom.js';
import { jointLinkOf } from './joint-rows.js';
import { packageState, treeState } from './state.js';
import { buildJointRows } from './tree.js';

// models with more links than this open with their groups folded
export const MANY_LINKS = 50;

const PREFIX = 'sw2robot.tree.';
let prefsFor = null;          // package the prefs below were read for
let prefs = { mode: null, open: {}, hideFrames: false };
let lastLayout = null;        // the groups of the last CAD render

function packageId() {
  const info = packageState.currentInfo;
  return info ? `${info.name ?? ''}|${info.urdf ?? ''}` : null;
}

// load the open package's remembered state, once
export function readPrefs() {
  const id = packageId();
  if (id === prefsFor) { return; }
  prefsFor = id;
  prefs = { mode: null, open: {}, hideFrames: false };
  if (!id) { return; }
  try {
    const raw = JSON.parse(localStorage.getItem(PREFIX + id) || 'null');
    if (raw && typeof raw === 'object') {
      prefs.mode = ['expanded', 'subassembly'].includes(raw.mode) ? raw.mode : null;
      prefs.open = raw.open && typeof raw.open === 'object' ? raw.open : {};
      prefs.hideFrames = !!raw.hideFrames;
    }
  } catch { /* storage blocked or bad JSON: start fresh */ }
  restoreTreeViewMode();
}

// back to the mode the user chose for this package (the preview card shows its
// own tree while it is open)
export function restoreTreeViewMode() {
  treeState.treeViewMode = prefs.mode ?? 'expanded';
}

function savePrefs() {
  const id = packageId();
  if (!id) { return; }
  try {
    localStorage.setItem(PREFIX + id, JSON.stringify(prefs));
  } catch { /* storage blocked: the state lasts for this page only */ }
}

// whether the open package reports any link inside a sub-assembly
export function hasCadGroups() {
  return Object.values(packageState.compMeta || {})
    .some(m => Array.isArray(m?.cad_path) && m.cad_path.length > 1);
}

export function setTreeViewMode(mode) {
  readPrefs();
  treeState.treeViewMode = mode;
  prefs.mode = mode;
  savePrefs();
}

export function hideFrames() { readPrefs(); return prefs.hideFrames; }

// a group's fold state: remembered, else open on a small model and folded on
// a large one (frame-only sub-groups always start folded)
export function isOpen(key, linkCount) {
  readPrefs();
  if (Object.prototype.hasOwnProperty.call(prefs.open, key)) {
    return !!prefs.open[key];
  }
  return !key.endsWith('#frames') && linkCount <= MANY_LINKS;
}

export function setOpen(key, on) {
  readPrefs();
  prefs.open[key] = !!on;
  savePrefs();
}

// a link has nothing to show: exported as a bare frame, or no <visual>
export function isFrameLink(robot, link) {
  if (packageState.compMeta[link]?.frame_only) { return true; }
  const node = robot?.links?.[link]?.urdfNode;
  if (!node) { return false; }
  return ![...node.children].some(el => el.tagName === 'visual');
}

// Group the robot's links by CAD sub-assembly.
//
// Returns { groups: Map(key -> group), top: group, groupOf(link) } where a
// group is { key, name, path, depth, parent, kids: [group], links: [link],
// frames: [link], total }.  The top level is the group with key ''.  Links
// keep kinematic (depth-first) order inside each group.
export function cadLayout(robot) {
  const meta = packageState.compMeta || {};
  const parentOf = new Map();
  const kids = new Map();
  for (const j of Object.values(robot.joints)) {
    const p = jointLinkOf(j, 'parent');
    const c = jointLinkOf(j, 'child');
    parentOf.set(c, p);
    if (!kids.has(p)) { kids.set(p, []); }
    kids.get(p).push(c);
  }
  const cmp = (a, b) => a.localeCompare(b, undefined, { numeric: true });
  kids.forEach(list => list.sort(cmp));
  const memo = new Map();
  function groupOf(link) {
    if (memo.has(link)) { return memo.get(link); }
    memo.set(link, '');                       // guards a cyclic parent map
    const path = meta[link]?.cad_path;
    let key = '';
    if (Array.isArray(path) && path.length) {
      key = path.slice(0, -1).join('/');
    } else if (parentOf.has(link)) {
      key = groupOf(parentOf.get(link));
    }
    memo.set(link, key);
    return key;
  }
  const groups = new Map();
  function ensure(key) {
    if (groups.has(key)) { return groups.get(key); }
    const path = key ? key.split('/') : [];
    const g = { key, name: path[path.length - 1] ?? '', path,
                depth: path.length - 1, parent: null, kids: [], links: [],
                frames: [], total: 0 };
    groups.set(key, g);
    if (key) {
      g.parent = ensure(path.slice(0, -1).join('/'));
      g.parent.kids.push(g);
    }
    return g;
  }
  const top = ensure('');
  const roots = Object.keys(robot.links).filter(n => !parentOf.has(n)).sort(cmp);
  const order = [];
  const stack = roots.slice().reverse();
  while (stack.length) {
    const link = stack.pop();
    order.push(link);
    const ch = kids.get(link) ?? [];
    for (let i = ch.length - 1; i >= 0; i--) { stack.push(ch[i]); }
  }
  for (const link of order) {
    if (!parentOf.has(link)) { continue; }    // roots get their own header
    const g = ensure(groupOf(link));
    (isFrameLink(robot, link) ? g.frames : g.links).push(link);
  }
  for (const g of groups.values()) { g.kids.sort((a, b) => cmp(a.name, b.name)); }
  (function count(g) {
    g.total = g.links.length + g.frames.length
      + g.kids.reduce((s, k) => s + count(k), 0);
    return g.total;
  })(top);
  lastLayout = { groups, top, groupOf, parentOf };
  return lastLayout;
}

// every link inside a group, sub-groups included
export function groupLinks(g) {
  const out = [...g.links, ...g.frames];
  for (const k of g.kids) { out.push(...groupLinks(k)); }
  return out;
}

// open the groups that hold `link`; true when anything changed
export function revealInGroups(link) {
  if (!lastLayout) { return false; }
  const key = lastLayout.groupOf(link);
  let changed = false;
  const parts = key ? key.split('/') : [];
  for (let i = 1; i <= parts.length; i++) {
    const k = parts.slice(0, i).join('/');
    if (!isOpen(k, Infinity)) { setOpen(k, true); changed = true; }
  }
  const g = lastLayout.groups.get(key);
  if (g?.frames.includes(link)) {
    const fk = (key || '') + '#frames';
    if (!isOpen(fk, Infinity)) { setOpen(fk, true); changed = true; }
  }
  return changed;
}

function allKeys() {
  if (!lastLayout) { return []; }
  const out = [];
  for (const g of lastLayout.groups.values()) {
    if (g.key) { out.push({ key: g.key, depth: g.depth }); }
    if (g.frames.length && (g.links.length || g.kids.length)) {
      out.push({ key: g.key + '#frames', depth: g.depth + 1 });
    }
  }
  return out;
}

function rebuild() {
  if (viewer.robot) { buildJointRows(viewer.robot, { keepPicks: true }); }
}

// the depth the groups are unfolded to: Infinity when all are open, null when
// single groups were folded or unfolded by hand
function shownDepth(levels) {
  const nLinks = Object.keys(viewer.robot.links).length;
  const keys = allKeys();
  return [Infinity, ...levels, 0].find(
    n => keys.every(({ key, depth }) => isOpen(key, nLinks) === depth < n)) ?? null;
}

// open the groups above `depth` levels and fold the rest (Infinity: all)
export function foldToDepth(depth) {
  readPrefs();
  for (const { key, depth: d } of allKeys()) { prefs.open[key] = d < depth; }
  savePrefs();
  rebuild();
}

// ---- toolbar ---------------------------------------------------------------
const toolsEl = document.getElementById('cadtools');
const depthEl = document.getElementById('treedepth');
const framesBtn = document.getElementById('treehideframes');

// `usable`: the grouped list is on screen, so folding it shows
export function syncCadTools(active, usable = false) {
  toolsEl.style.display = active ? 'flex' : 'none';
  for (const el of toolsEl.children) { el.disabled = !usable; }
  if (!active || !usable) { return; }
  const deepest = Math.max(0, ...allKeys().map(({ depth }) => depth + 1));
  const levels = Array.from({ length: Math.min(deepest, 6) }, (_, i) => i + 1);
  const depth = shownDepth(levels);
  const option = (value, label) => new Option(label, value, false, value === depth);
  depthEl.replaceChildren(option(Infinity, t('tree.depthAll')),
                          ...[0, ...levels].map(n => option(n, t('tree.depthN', { n }))));
  if (depth === null) {
    const custom = new Option(t('tree.depthN', { n: '–' }), '', false, true);
    custom.hidden = true;
    depthEl.append(custom);
  }
  framesBtn.style.display =
    [...lastLayout.groups.values()].some(g => g.frames.length) ? '' : 'none';
  framesBtn.classList.toggle('active', hideFrames());
  framesBtn.style.opacity = hideFrames() ? '1' : '.6';
}

document.getElementById('treecollapseall').addEventListener('click',
  () => foldToDepth(0));
document.getElementById('treeexpandall').addEventListener('click',
  () => foldToDepth(Infinity));
depthEl.addEventListener('change', () => foldToDepth(Number(depthEl.value)));
framesBtn.addEventListener('click', () => {
  readPrefs();
  prefs.hideFrames = !prefs.hideFrames;
  savePrefs();
  rebuild();
});
