// Stateful UI fuzzer for the sw2robot web editor.
//
// Starts `sw2robot.editor.webserver` on a scratch copy of each example and
// drives the REAL page (puppeteer clicks, selects, typing, shortcuts) with
// seeded random sequences of the actions the UI offers.  The action list is
// read from the DOM at every step -- every visible, enabled control -- so a
// new control is fuzzed without touching this file.  After each action it
// checks:
//
//   page        no uncaught page error, console.error or unhandled rejection
//   http        no 5xx; a 4xx comes with a message the user can see
//   config      joints.yaml still loads strictly and adds no validate() problem
//   persist     after a page reload the control shows the value that was set
//               (controls inside [data-session] hold view / tool state the
//               editor never saves, so an Apply click does not cover them)
//   stale       after an edit, what the page shows (tree, selected link's
//               panel, counters, the 3D scene) is what a fresh load of the
//               same files shows -- for a share of the edits, see STALE_SHARE
//   undo        undo restores the file bytes, redo brings the edit back
//   kinematics  an edit that must not move the robot leaves the link poses
//   urdf        after a rebuild the viewer's URDF matches the CLI build
//   covered     a mouse click or hover lands on the control it aims at, not on
//               an element drawn over it (see TRANSIENT for the overlays
//               that may cover a control)
//   newtab      no action opens a new tab or hides the editor's tab
//
// A failure saves the seed, the action log, screenshots, the console and
// joints.yaml before/after, shrinks the action list (delta debugging) and
// writes a replay under tests/e2e/repros/.
//
// Prereqs: `uv sync --extra ui` at the repo root, `npm i` here, Chrome.
// Run:
//   node fuzz.mjs --smoke                        # the fixed PR-CI set
//   node fuzz.mjs --seeds 30 --steps 40          # long local run, all examples
//   node fuzz.mjs --examples jefy --seed 7 --steps 40
//   node fuzz.mjs --replay repros/<file>.json    # re-run a saved sequence
// Env: CHROME_PATH, CHROME_ARGS (comma-separated), FUZZ_PYTHON (default
// "uv run python"; CI sets "python"), FUZZ_SW2ROBOT_SRC (a checkout to run
// the editor from instead of this one).
import puppeteer from 'puppeteer-core';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..');

// ---- examples ---------------------------------------------------------------
// every CAD example under examples/, plus the URDF-input fixture
export function allExamples() {
  const cad = fs.readdirSync(path.join(REPO, 'examples'), { withFileTypes: true })
    .filter(d => d.isDirectory()
      && fs.existsSync(path.join(REPO, 'examples', d.name, 'graph.json')))
    .map(d => ({ name: d.name, src: path.join(REPO, 'examples', d.name), cad: true }));
  const fixtures = path.join(HERE, 'fixtures');
  const urdf = fs.readdirSync(fixtures, { withFileTypes: true })
    .filter(d => d.isDirectory()
      && fs.existsSync(path.join(fixtures, d.name, 'urdf')))
    .map(d => ({ name: d.name, src: path.join(fixtures, d.name), cad: false }));
  return [...cad, ...urdf].sort((a, b) => a.name.localeCompare(b.name));
}

// The PR-CI smoke set: deterministic seeds that pass today.  Keep the whole
// run under ~4 minutes on a GitHub runner (the job's timeout is 5).
export const SMOKE = [
  { example: 'fingertip', seed: 1, steps: 30 },
  { example: 'quadruped', seed: 201, steps: 30 },
  { example: 'hook_robot', seed: 202, steps: 25 },
  { example: 'boxbot', seed: 2, steps: 20 },
];

// ---- tunables -----------------------------------------------------------------
const SETTLE_QUIET_MS = 600;     // no request in flight for this long = idle
const SETTLE_TIMEOUT_MS = 90000; // an action that never settles is a failure
const NEWTAB_WAIT_MS = 2000;     // for the tab that hid the editor to show up
const POSE_TOL = 1e-4;           // m / rotation-matrix element
const URDF_TOL = 1e-6;           // origin / axis components
const LANG = 'en';
// the share of landed edits the `stale` oracle checks (a reload each); drawn
// from its own stream of the seed, so the actions a seed makes stay the same
const STALE_SHARE = 0.3;

// Controls the fuzzer never touches: they leave the editor (file browser,
// SolidWorks, downloads of logs, recording), wait on hardware, or only change
// the display language or text size.  Everything else visible and enabled is
// fair game.
const DENY = [
  '#fsmodal', '#fsmodal *', '#cfgmodal', '#cfgmodal *', '#fsbrowse', '#picker',
  '#useactive', '#swstat', '#clearmesh', '#bug', '#savelog', '#replay',
  '#record', '#replayfile', '#updateBar', '#updateBar *', '#backendDown',
  '#backendDown *', '#langbar', '#langbar *', 'label[for=langbar]', '#textsize', '#lbstop',
  '#launchitcmd',
  '#clearview', '#coacdgen', '#log', '#log *', '#hint', '#hint *',
  '#keycast', '#keycast *', 'input[type=file]', '#sw2urdfbtn', '#verChip',
];

// Overlays a user opens on purpose and that sit over the rest of the UI until
// they are closed: the pop-up lists, the modal dialogs, and the progress
// panel of a load.  A control one of them covers is out of reach for now --
// the overlay doing its job -- so the fuzzer notes it and skips the action.
// Anything else drawn over a control (a banner, a toolbar, a chip) is a
// layout bug: the click lands on whatever is on top, e.g. a link that opens
// a new tab, so the `covered` oracle fails on it.
const TRANSIENT = [
  '#renamelist', '#masslist', '#exclpop', '#fsmodal', '#cfgmodal',
  '#loadbar', '#loadbackdrop', 'dialog', '[role=dialog]', '[role=menu]',
  '[role=tooltip]',
];

// Groups of controls that are drawn over one another on purpose: the six
// knobs of the axis widget (view-nav.js), where a near knob lies in front of
// a far one in an oblique view and the user turns the view to reach it.  A
// member covered by another member of its own group is out of reach for now,
// like a control under a TRANSIENT overlay; anything else over it, or a member
// over any other control, is still a layout bug.
const STACKED = ['#navgizmo [data-axis]'];

// findings already reported upstream: noted, not fatal (see the file)
const KNOWN = (() => {
  const f = path.join(HERE, 'fuzz-known.json');
  if (process.env.FUZZ_NO_KNOWN === '1' || !fs.existsSync(f)) { return []; }
  return JSON.parse(fs.readFileSync(f, 'utf8')).known ?? [];
})();

// endpoints whose edits must leave every link where it is
const NONKIN = new Set([
  '/api/set_color', '/api/set_material', '/api/set_masses',
  '/api/set_mass_reviewed', '/api/set_joint_reviewed', '/api/set_collision',
  '/api/collision_config', '/api/rename', '/api/reset_names',
  '/api/set_physics', '/api/set_frame_only', '/api/set_inertial',
  '/api/client_log', '/api/collision', '/api/components',
]);
// read-only or polling endpoints: they say nothing about what an action did
const READONLY = /^\/api\/(collision|components|progress|swstatus|info|history|root_pose|subassemblies|collapse_preview|collapsed_preview_urdf|mirror_attach_suggest|version|recent|list|client_log|configurations|collision_config$)/;

const KEYS = ['t', 'f', 'm', '0', 'c', 'v', 'r', 'Delete', 'Escape', 'Enter',
              'Control+z', 'Control+y', 'Control+Shift+z'];

// ---- small utils --------------------------------------------------------------
export function rng(seed) {             // mulberry32
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    int: n => Math.floor(next() * n),
    pick: arr => arr[Math.floor(next() * arr.length)],
    chance: p => next() < p,
  };
}
// the first editor script frame of a stack: "bulk-edit.js:223"
const whereOf = stack => String(stack ?? '').match(/\/([\w.-]+\.m?js):(\d+)/)?.slice(1, 3).join(':') ?? null;
const readOr = (p, d = null) => { try { return fs.readFileSync(p); } catch { return d; } };
const nowS = () => new Date().toISOString().slice(11, 19);
const slug = s => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-')
  .replace(/^-|-$/g, '').slice(0, 60);

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
    srv.on('error', reject);
  });
}

// FUZZ_SW2ROBOT_SRC: run the editor (and the CLI build) from another
// checkout, e.g. to see whether a repro fails on main too
const PY_CWD = process.env.FUZZ_SW2ROBOT_SRC ? path.resolve(process.env.FUZZ_SW2ROBOT_SRC) : REPO;

function pythonCmd() {
  const spec = (process.env.FUZZ_PYTHON ?? 'uv run python').trim().split(/\s+/);
  return { cmd: spec[0], args: spec.slice(1) };
}
// a parent shell's venv / PYTHONPATH must not leak into `uv run`
function pyEnv() {
  const env = { ...process.env };
  delete env.PYTHONPATH;
  delete env.VIRTUAL_ENV;
  env.PYTHONUNBUFFERED = '1';   // the server log must be complete when it is saved
  return env;
}

// ---- the python oracle helper (one long-lived process) -------------------------
export function startOracle() {
  const { cmd, args } = pythonCmd();
  const proc = spawn(cmd, [...args, path.join(HERE, 'fuzz_oracle.py')],
    { cwd: PY_CWD, env: pyEnv(), stdio: ['pipe', 'pipe', 'pipe'] });
  const waiting = new Map();
  let nextId = 1;
  let stderr = '';
  proc.stderr.on('data', d => { stderr = (stderr + d).slice(-4000); });
  readline.createInterface({ input: proc.stdout }).on('line', line => {
    let msg;
    try { msg = JSON.parse(line); } catch { return; }
    const w = waiting.get(msg.id);
    if (w) { waiting.delete(msg.id); w(msg); }
  });
  const call = req => new Promise((resolve, reject) => {
    const id = nextId++;
    const timer = setTimeout(() => {
      waiting.delete(id);
      reject(new Error(`oracle helper timed out on ${req.op}: ${stderr}`));
    }, 120000);
    waiting.set(id, msg => { clearTimeout(timer); resolve(msg); });
    proc.stdin.write(JSON.stringify({ ...req, id }) + '\n');
  });
  return { call, close: () => proc.stdin.end(), stderr: () => stderr };
}

// ---- the editor server on a scratch copy of one example -------------------------
async function waitHttp(url, ms) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    try {
      const r = await fetch(url);
      if (r.ok) { return true; }
    } catch { /* not up yet */ }
    await new Promise(r => setTimeout(r, 250));
  }
  return false;
}

// servers still running when the process ends (killed, or a crash) go too
const liveServers = new Set();
process.on('exit', () => { for (const p of liveServers) { p.kill('SIGKILL'); } });
for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => process.exit(130));
}

export async function startEditor(example, workRoot, oracle) {
  const dir = path.join(workRoot, example.name);
  fs.rmSync(dir, { recursive: true, force: true });
  fs.cpSync(example.src, dir, { recursive: true,
    filter: s => !/[\\/](urdf|output)$/.test(s) || !example.cad });
  if (example.cad) {
    // the server serves a built package: build it once, as CI's e2e jobs do
    const r = await oracle.call({ op: 'build', pkg_dir: dir });
    if (!r.ok) { throw new Error(`prebuild of ${example.name} failed: ${r.error}`); }
  }
  const port = await freePort();
  const { cmd, args } = pythonCmd();
  const logPath = path.join(workRoot, `${example.name}.server.log`);
  const out = fs.openSync(logPath, 'w');
  const proc = spawn(cmd, [...args, '-m', 'sw2robot.editor.webserver', dir,
                           '--port', String(port), '--no-browser', '--no-relocate'],
                     { cwd: PY_CWD, env: pyEnv(), stdio: ['ignore', out, out] });
  liveServers.add(proc);
  proc.once('exit', () => liveServers.delete(proc));
  const url = `http://127.0.0.1:${port}`;
  if (!await waitHttp(`${url}/api/info`, 60000)) {
    proc.kill('SIGKILL');
    throw new Error(`editor did not come up for ${example.name}: ` +
                    fs.readFileSync(logPath, 'utf8').slice(-2000));
  }
  return {
    url, dir, port, logPath, proc,
    stop: async () => {
      if (proc.exitCode !== null) { return; }
      const done = new Promise(r => proc.once('exit', r));
      proc.kill('SIGTERM');
      const t = setTimeout(() => proc.kill('SIGKILL'), 3000);
      await done;
      clearTimeout(t);
    },
  };
}

// the files that hold the user's edits: joints.yaml for a CAD package, the
// overlay sidecar for a URDF opened directly
function configFiles(dir) {
  const names = fs.readdirSync(dir).filter(n => n.endsWith('.joints.yaml')
    || n.endsWith('.sw2robot.json'));
  const urdfDir = path.join(dir, 'urdf');
  const inUrdf = fs.existsSync(urdfDir)
    ? fs.readdirSync(urdfDir).filter(n => n.endsWith('.sw2robot.json'))
      .map(n => path.join('urdf', n)) : [];
  return [...names, ...inUrdf].sort().map(n => path.join(dir, n));
}
function snapshotConfig(dir) {
  const out = {};
  for (const f of configFiles(dir)) { out[path.relative(dir, f)] = readOr(f, Buffer.alloc(0)); }
  return out;
}
const sameSnap = (a, b) => {
  const ka = Object.keys(a), kb = Object.keys(b);
  if (ka.length !== kb.length) { return false; }
  return ka.every(k => b[k] && Buffer.compare(a[k], b[k]) === 0);
};
// a URDF overlay sidecar the first edit created and the undo emptied again
// holds no edit: the same state as no sidecar
function dropEmptyOverlay(snap, ref) {
  const out = { ...snap };
  for (const [k, v] of Object.entries(snap)) {
    if (ref[k] || !k.endsWith('.sw2robot.json')) { continue; }
    try {
      const j = JSON.parse(v.toString('utf8'));
      const empty = o => !o || Object.keys(o).length === 0;
      if (empty(j.edits) && empty(j.link_edits)) { delete out[k]; }
    } catch { /* not JSON: keep it, the comparison reports it */ }
  }
  return out;
}
// the server's error message without names and numbers: same bug, same key
function errorGist(body) {
  let msg = body ?? '';
  try { msg = JSON.parse(body).error ?? body; } catch { /* plain text */ }
  return String(msg).replace(/'[^']*'|"[^"]*"|[\d.]+/g, '').replace(/\s+/g, ' ')
    .trim().slice(0, 70);
}
const snapText = s => Object.entries(s)
  .map(([k, v]) => `### ${k}\n${v.toString('utf8')}`).join('\n');

// ---- in-page instrumentation ----------------------------------------------------
// Installed before the editor's own scripts: counts viewer loads, records
// unhandled rejections, and offers the DOM enumeration / locator helpers the
// node side drives the page with.
function pageInstrument(DENY_SEL, TRANSIENT_SEL, STACKED_SEL) {
  const fz = window.__fz = {
    loading: false, loads: 0, lastEvent: 0, rejections: [],
  };
  document.addEventListener('urdf-change', () => {
    fz.loading = true; fz.loads += 1; fz.lastEvent = performance.now();
  }, true);
  const done = () => { fz.loading = false; fz.lastEvent = performance.now(); };
  document.addEventListener('geometry-loaded', done, true);
  document.addEventListener('urdf-error', done, true);
  window.addEventListener('unhandledrejection', e => {
    const r = e.reason;
    fz.rejections.push(String(r?.stack ?? r?.message ?? r));
  });

  const STATE_CLASSES = /^(active|on|off|cur|hl|sel|selected|open|hiddenlink|renamable|t-.*|done|busy)$/;
  const denied = el => DENY_SEL.some(s => el.matches(s));
  const visible = el => {
    if (!el.isConnected) { return false; }
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) { return false; }
    for (let n = el; n && n !== document.body; n = n.parentElement) {
      const cs = getComputedStyle(n);
      if (cs.display === 'none' || cs.visibility === 'hidden') { return false; }
      if (n.tagName === 'DETAILS' && !n.open && n !== el
          && !el.closest('summary')) { return false; }
    }
    return true;
  };
  // where a control lives: the selected link's panel, a tree row (by its
  // link), or the document (toolbar, overlays)
  fz.selected = () => {
    const bar = document.getElementById('selbar');
    if (!bar || getComputedStyle(bar).display === 'none') { return null; }
    const t = document.getElementById('selname')?.textContent ?? '';
    return t.replace(/^\S+\s/, '') || null;
  };
  // a tree row is told apart by the link it stands for (data-link, as the
  // page itself does), a CAD group header by its group key; `text` is only
  // what the row shows (a short name inside a group), for messages
  const ctxOf = el => {
    const group = el.closest('#joints .cadgroup');
    if (group) {
      return { type: 'group', name: group.dataset.groupKey,
               text: group.querySelector('.gname')?.textContent ?? '', root: group };
    }
    const row = el.closest('#joints .joint');
    if (row) {
      const text = row.querySelector('.jname')?.textContent ?? '';
      // rows that stand for no link (hints, the preview slider card) are
      // one of a kind: what they show is all there is to tell them apart
      return { type: 'row', name: row.dataset.link ?? text, text, root: row };
    }
    if (el.closest('#linkinfo')) {
      return { type: 'link', name: fz.selected(),
               root: document.getElementById('linkinfo') };
    }
    return { type: 'doc', name: null, root: document.body };
  };
  const sigOf = el => {
    const tag = el.tagName.toLowerCase();
    if (el.id) { return `${tag}#${el.id}`; }
    const cls = [...el.classList].filter(c => !STATE_CLASSES.test(c)).sort();
    const data = Object.entries(el.dataset)
      .filter(([k]) => !k.startsWith('fz') && k !== 'touched' && k !== 'session')
      .map(([k, v]) => `[${k}=${v}]`).sort();
    let s = tag + cls.map(c => '.' + c).join('') + data.join('');
    if (el.type && tag === 'input') { s += `[type=${el.type}]`; }
    if (!cls.length && !data.length && (tag === 'button' || tag === 'span'
        || tag === 'div' || tag === 'td' || tag === 'a')) {
      s += `{${(el.textContent || '').trim().replace(/[\d.\-]+/g, '#').slice(0, 24)}}`;
    }
    return s;
  };
  const kindOf = el => {
    const tag = el.tagName;
    if (el.classList.contains('renamable')) { return 'rename'; }
    if (tag === 'SELECT') { return 'select'; }
    if (tag === 'TEXTAREA') { return 'type'; }
    if (tag === 'INPUT') {
      const t = (el.type || 'text').toLowerCase();
      if (t === 'checkbox' || t === 'radio' || t === 'button'
          || t === 'submit') { return 'click'; }
      if (t === 'color') { return 'color'; }
      if (t === 'range') { return 'range'; }
      if (['number', 'text', 'search', ''].includes(t)) { return 'type'; }
      return null;
    }
    if (tag === 'BUTTON' || tag === 'SUMMARY') { return 'click'; }
    // anything else the page made clickable (tree names, swatches, badges)
    const cs = getComputedStyle(el);
    if (cs.cursor !== 'pointer') { return null; }
    const pcs = el.parentElement ? getComputedStyle(el.parentElement) : null;
    if (pcs && pcs.cursor === 'pointer') { return null; }  // inherited
    if (el.querySelector('button,input,select,textarea')) { return null; }
    return 'click';
  };
  const candidates = () => {
    const out = [];
    for (const el of document.querySelectorAll('body *')) {
      if (el.closest('#viewer') || denied(el)) { continue; }
      if (el.disabled || el.closest('[disabled]')) { continue; }
      const kind = kindOf(el);
      if (!kind || !visible(el)) { continue; }
      out.push({ el, kind });
    }
    return out;
  };
  const describe = (el, kind) => {
    const ctx = ctxOf(el);
    const sig = sigOf(el);
    const same = [...ctx.root.querySelectorAll('*')]
      .filter(e => e !== ctx.root && sigOf(e) === sig && ctxOf(e).name === ctx.name);
    const nth = Math.max(0, same.indexOf(el));
    const info = { ctx: { type: ctx.type, name: ctx.name, text: ctx.text }, sig, nth, kind,
                   overlay: el.closest('#renamelist,#masslist,#exclpop')?.id ?? null,
                   // view or tool state the editor never saves (a pose, a
                   // fit tool's settings): a reload resets it by design
                   session: !!el.closest('[data-session]'),
                   container: el.closest('.jpanel') ? 'jpanel'
                     : el.closest('#linkinfo') ? 'linkinfo'
                       : el.closest('#renamelist,#masslist') ? 'overlay'
                         : el.closest('#joints') ? 'tree' : 'doc',
                   // the block an Apply button commits: its fields and it
                   // share the nearest of these
                   group: (() => {
                     const g = el.closest('details, .jp-limedit, tr, .card, .jpanel');
                     if (!g) { return null; }
                     const gs = sigOf(g);
                     return gs + '#' + [...document.querySelectorAll(g.tagName)]
                       .filter(e => sigOf(e) === gs).indexOf(g);
                   })(),
                   label: (el.title || el.textContent || el.placeholder || '')
                     .trim().replace(/\s+/g, ' ').slice(0, 40) };
    if (kind === 'select') {
      info.options = [...el.options].filter(o => !o.disabled).map(o => o.value);
      info.value = el.value;
    } else if (kind === 'type' || kind === 'range' || kind === 'color') {
      info.value = el.value;
      info.inputType = el.type || 'text';
      info.min = el.min; info.max = el.max; info.step = el.step;
    } else if (kind === 'rename') {
      info.value = el.textContent.trim();
      info.renameKind = el.dataset.kind
        ?? (el.closest('#joints') ? 'link' : 'link');
    } else if (el.type === 'checkbox') {
      info.value = el.checked;
    }
    return info;
  };
  fz.enumerate = () => candidates().map(({ el, kind }) => describe(el, kind));
  // find a control again from its locator; marks it for the node side
  fz.resolve = loc => {
    document.querySelectorAll('[data-fz-target]')
      .forEach(e => e.removeAttribute('data-fz-target'));
    const hit = candidates().map(c => c.el).filter(el => {
      const ctx = ctxOf(el);
      return ctx.type === loc.ctx.type && ctx.name === loc.ctx.name
        && sigOf(el) === loc.sig;
    });
    // nth among the visible matches, falling back to the only one
    const el = hit[loc.nth] ?? (hit.length === 1 ? hit[0] : null);
    if (!el) { return null; }
    el.setAttribute('data-fz-target', '1');
    el.scrollIntoView({ block: 'center', inline: 'nearest' });
    const d = describe(el, kindOf(el));
    d.checked = el.type === 'checkbox' ? el.checked : undefined;
    d.text = el.textContent.trim();
    return d;
  };
  // what a mouse event at (x, y) would reach instead of `el`, or null when
  // it reaches `el` or something inside it
  fz.coverAt = (el, x, y) => {
    const top = document.elementFromPoint(x, y);
    if (top && (top === el || el.contains(top))) { return null; }
    // the positioned box the cover belongs to (a banner, a panel), for the
    // detail: the element on top is often a bare <span> inside it
    let layer = top;
    while (layer && layer !== document.body) {
      const cs = getComputedStyle(layer);
      if (cs.position !== 'static' && cs.zIndex !== 'auto') { break; }
      layer = layer.parentElement;
    }
    const lcs = layer && layer !== document.body ? getComputedStyle(layer) : null;
    const transient = !top ? null
      : TRANSIENT_SEL.find(s => top.closest(s))
        ?? STACKED_SEL.find(s => el.closest(s) && top.closest(s)) ?? null;
    return {
      target: sigOf(el), cover: top ? sigOf(top) : '(nothing)',
      layer: lcs ? `${sigOf(layer)} (position:${lcs.position}, z-index:${lcs.zIndex})` : null,
      text: (top?.textContent ?? '').trim().replace(/\s+/g, ' ').slice(0, 40),
      transient, x: Math.round(x), y: Math.round(y),
    };
  };
  fz.readValue = loc => {
    const d = fz.resolve(loc);
    if (!d) { return null; }
    const el = document.querySelector('[data-fz-target]');
    if (d.kind === 'rename') { return el.textContent.trim(); }
    if (el.type === 'checkbox') { return el.checked; }
    return el.value;
  };
  // Where a name shows after a reload.  The robot the page loaded holds it as
  // a link or a joint ('link' / 'joint' / null); the tree draws a row for a
  // link only when no folded group hides that row (groups start folded on a
  // large robot).  A joint's name shows only in its link's panel.
  fz.nameInModel = n => {
    const r = document.getElementById('viewer')?.robot;
    const has = o => Object.prototype.hasOwnProperty.call(o ?? {}, n);
    return !r ? null : has(r.links) ? 'link' : has(r.joints) ? 'joint' : null;
  };
  // a renamed link's row is found by its new identity too: inside a group
  // the row shows a shorter name
  fz.nameInTree = n => [...document.querySelectorAll('.jname,.jp-name,.renamable')]
    .some(el => el.textContent.trim() === n)
    || !!document.querySelector(`#joints .joint[data-link="${CSS.escape(n)}"]`);
  // the folded groups of the tree a user can open (a caret to click)
  fz.foldedGroups = () => [...document.querySelectorAll('#joints .cadgroup[data-open="0"] .caret')]
    .filter(c => c.style.cursor === 'pointer' && c.getClientRects().length)
    .map(c => c.closest('.cadgroup').dataset.groupKey);
  // mark a group's caret for the node side to click
  fz.markCaret = key => {
    document.querySelectorAll('[data-fz-target]')
      .forEach(e => e.removeAttribute('data-fz-target'));
    const g = [...document.querySelectorAll('#joints .cadgroup')]
      .find(e => e.dataset.groupKey === key);
    const c = g?.querySelector('.caret');
    if (!c) { return false; }
    c.setAttribute('data-fz-target', '1');
    return true;
  };
  fz.logCount = () => document.querySelectorAll('#log div').length;
  fz.logSince = n => [...document.querySelectorAll('#log div')].slice(n)
    .map(d => ({ cls: d.lastChild?.className ?? '', text: d.textContent }));
  fz.idle = () => {
    if (fz.loading) { return false; }
    if (performance.now() - fz.lastEvent < 150) { return false; }
    const lb = document.getElementById('loadbar');
    if (lb && getComputedStyle(lb).display !== 'none'
        && lb.classList.contains('show')) { return false; }
    return true;
  };
  fz.viewerMode = () => {
    const v = document.getElementById('viewer');
    const u = String(v?.urdf ?? '');
    return { robot: !!v?.robot, url: u,
             preview: /collapsed|preview/i.test(u), merged: /merged=1/.test(u) };
  };
  fz.poses = () => {
    const v = document.getElementById('viewer');
    if (!v?.robot) { return null; }
    v.robot.updateMatrixWorld(true);
    // each link's frame (f) and where its shape is drawn (v: its first
    // <visual>, if any) -- see poseDiff for which one is compared.  The root
    // link is the robot object itself, which a root-frame edit re-poses
    // without a reload: its frame is where the editor draws the current root
    // frame, the object's frame times window.sw2robot.rootFrame()
    const Mat = v.robot.matrixWorld.constructor;
    const root = new Mat().fromArray(window.sw2robot.rootFrame());
    const out = {};
    for (const [n, l] of Object.entries(v.robot.links)) {
      const vis = l.children.find(c => c.isURDFVisual);
      const f = l === v.robot ? l.matrixWorld.clone().multiply(root) : l.matrixWorld;
      out[n] = { f: f.elements.slice(),
                 v: vis ? vis.matrixWorld.elements.slice() : null };
    }
    return out;
  };
  fz.viewerUrdf = () => {
    const v = document.getElementById('viewer');
    if (!v?.robot) { return null; }
    const f = (s, n = 3) => {
      const a = String(s ?? '').trim().split(/\s+/).filter(Boolean).map(Number);
      while (a.length < n) { a.push(0); }
      return a.slice(0, n);
    };
    const joints = {};
    for (const j of Object.values(v.robot.joints)) {
      const n = j.urdfNode;
      const kid = tag => [...(n?.children ?? [])].find(e => e.tagName === tag);
      const org = kid('origin'), ax = kid('axis');
      joints[j.name] = {
        type: n?.getAttribute('type') ?? j.jointType,
        parent: kid('parent')?.getAttribute('link') ?? '',
        child: kid('child')?.getAttribute('link') ?? '',
        xyz: f(org?.getAttribute('xyz')), rpy: f(org?.getAttribute('rpy')),
        axis: ax ? f(ax.getAttribute('xyz')) : [1, 0, 0],
      };
    }
    return { links: Object.keys(v.robot.links).sort(), joints };
  };
  // screen point of a link's geometry, for a click in the 3D view
  fz.linkPoint = name => {
    const v = document.getElementById('viewer');
    const link = v?.robot?.links?.[name];
    if (!link || !v.camera) { return null; }
    let best = null;
    link.updateMatrixWorld(true);
    link.traverse(c => {
      if (best || !c.isMesh || c.userData?.sw2robotMarker) { return; }
      const g = c.geometry;
      if (!g) { return; }
      g.computeBoundingBox?.();
      const bb = g.boundingBox;
      if (!bb) { return; }
      const p = bb.getCenter(bb.min.clone()).applyMatrix4(c.matrixWorld);
      best = p;
    });
    if (!best) { return null; }
    best.project(v.camera);
    const r = v.getBoundingClientRect();
    const x = r.left + (best.x + 1) / 2 * r.width;
    const y = r.top + (1 - best.y) / 2 * r.height;
    if (x < r.left || x > r.right || y < r.top || y > r.bottom) { return null; }
    return { x, y };
  };
  fz.links = () => Object.keys(document.getElementById('viewer')?.robot?.links ?? {});
  // What the page shows of the robot, flat: "thing" -> value.  Read from the
  // DOM (the tree, the selected link's panel, the counters) and the three.js
  // scene, never from the page's own state or the server.  Session state is
  // left out: anything inside [data-session], the selection, open panels,
  // joint angles (a slider's value; its range and step are kept), and the
  // classes that mark the selection or a link the eye button hid.
  const SELECTION = /^(sel|selected|hl|cur|hover|focus|open|picked|hiddenlink)$/;
  const fix = x => (typeof x === 'number' ? Math.round(x * 1e6) / 1e6 : x);
  const ownText = el => [...el.childNodes].filter(n => n.nodeType === 3)
    .map(n => n.textContent).join('').trim().replace(/\s+/g, ' ');
  const ROW = '#joints .joint, #joints .cadgroup';
  const isRow = el => el.matches(ROW);
  const walkInto = (out, root, base) => {
    const put = (k, v) => { if (v) { out[k] = String(v); } };
    const nth = new Map();
    for (const el of root.querySelectorAll('*')) {
      if (el.closest('[data-session]') || /^(SCRIPT|STYLE|OPTION|BR)$/.test(el.tagName)) { continue; }
      // a row nested in a row (a group's members) is its own thing
      if (isRow(root) && el.closest(ROW) !== root) { continue; }
      const sig = sigOf(el);
      const n = nth.get(sig) ?? 0;
      nth.set(sig, n + 1);
      const k = `${base}/${sig}#${n}`;
      const cls = [...el.classList].filter(c => !SELECTION.test(c)).sort().join('.');
      const st = el.style;
      const parts = [];
      if (el.tagName === 'INPUT' && (el.type === 'checkbox' || el.type === 'radio')) {
        parts.push(`checked=${el.checked}`);
      } else if (el.tagName === 'INPUT' && el.type === 'range') {
        parts.push(`range=${el.min}..${el.max} step ${el.step}`);
      } else if (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA') {
        parts.push(`value=${el.value}`);
      } else if (ownText(el)) {
        parts.push(`text=${ownText(el)}`);
      }
      if (el.disabled) { parts.push('disabled'); }
      if (el.hidden || st.display === 'none') { parts.push('hidden'); }
      if (el.title) { parts.push(`title=${el.title.replace(/\s+/g, ' ')}`); }
      if (cls) { parts.push(`class=${cls}`); }
      for (const p of ['color', 'background', 'backgroundColor', 'opacity', 'textDecoration']) {
        if (st[p]) { parts.push(`${p}=${st[p]}`); }
      }
      put(k, parts.join(' | '));
    }
  };
  // View choices that are no `[data-session] button.toggle[id]`, are not
  // saved with the package, and change what fz.snapshot reads.  S.snapshot
  // carries each in its `view` next to the toggles: get() is null while the
  // choice does not apply; set(v) returns whether it had to change anything.
  //  * heatmetric: the number the heat view paints the links by (picked in
  //    its legend; a fresh load starts with mass), only while it is on.
  fz.viewChoices = {
    heatmetric: {
      get: () => (document.getElementById('massheat')?.classList.contains('active')
        ? document.querySelector('#heatlegend .heatmetric button.active')?.dataset.metric ?? null
        : null),
      set: m => {
        const b = document.querySelector(
          `#heatlegend .heatmetric button[data-metric="${CSS.escape(m)}"]`);
        if (!b || b.classList.contains('active')) { return false; }
        b.click();
        return true;
      },
    },
  };
  fz.snapshot = () => {
    const out = {};
    const put = (k, v) => { if (v !== undefined && v !== null && v !== '') { out[k] = String(v); } };
    const walk = (root, base) => walkInto(out, root, base);
    // the tree: its rows in order, each row's controls and marks
    const rows = [...document.querySelectorAll('#joints .joint, #joints .cadgroup')]
      .filter(r => !r.closest('[data-session]'));
    const rowKey = r => (r.classList.contains('cadgroup') ? `group ${r.dataset.groupKey}`
      : `row ${r.dataset.link ?? r.querySelector('.jname')?.textContent ?? '?'}`);
    put('tree rows', rows.map(rowKey).join(', '));
    for (const r of rows) {
      put(`${rowKey(r)}/indent`, r.style.marginLeft);
      walk(r, rowKey(r));
    }
    // the counters and badges around the tree
    for (const id of ['jcheckonly', 'jdriveview', 'jfiltercount', 'treemode', 'treedepth']) {
      const el = document.getElementById(id);
      if (el && !el.closest('[data-session]')) {
        put(`#${id}`, `${el.value ?? ''}|${el.textContent.trim()}|${el.style.display}`);
      }
    }
    // the scene: joints and links as drawn
    const v = document.getElementById('viewer');
    const robot = v?.robot;
    if (robot) {
      for (const j of Object.values(robot.joints)) {
        const n = j.urdfNode;
        const kid = tag => [...(n?.children ?? [])].find(e => e.tagName === tag);
        const attrs = e => (e ? [...e.attributes].map(a => `${a.name}=${a.value}`).sort().join(' ') : '');
        const b = `joint ${j.name}`;
        put(`${b}/type`, j.jointType);
        put(`${b}/limit`, j.limit ? `${fix(j.limit.lower)}..${fix(j.limit.upper)}` : '');
        put(`${b}/axis`, j.axis ? j.axis.toArray().map(fix).join(' ') : '');
        put(`${b}/urdf limit`, attrs(kid('limit')));
        put(`${b}/urdf dynamics`, attrs(kid('dynamics')));
        put(`${b}/urdf mimic`, attrs(kid('mimic')));
        put(`${b}/mimic`, j.mimicJoint ?? '');
      }
      for (const [name, l] of Object.entries(robot.links)) {
        const b = `link ${name}`;
        const meshes = [], markers = [];
        // hidden with the eye button: view state (the eye is [data-session])
        const eyeOff = !!document.querySelector(
          `#joints .joint[data-link="${CSS.escape(name)}"] .eye.off`);
        let collisions = 0, hidden = !l.visible;
        const visit = o => {
          for (const c of o.children) {
            if (c.isURDFLink || c.isURDFJoint) { continue; }
            if (c.userData?.sw2robotMarker) {
              markers.push(String(c.userData.sw2robotMarker === true ? c.name || c.type
                : c.userData.sw2robotMarker));
              continue;
            }
            if (c.isURDFCollider) { collisions += 1; continue; }
            if (c.isURDFVisual && !c.visible) { hidden = true; }
            if (c.isMesh) {
              const ms = Array.isArray(c.material) ? c.material : [c.material];
              meshes.push(ms.map(m => `${m?.color?.getHexString?.() ?? '-'}`
                + `/${fix(m?.opacity ?? 1)}${m?.map ? '/tex' : ''}`).join('+'));
            }
            visit(c);
          }
        };
        visit(l);
        put(`${b}/drawn`, meshes.join(', '));
        put(`${b}/hidden`, hidden && !eyeOff ? 'yes' : '');
        put(`${b}/collision shapes`, collisions || '');
        put(`${b}/markers`, markers.sort().join(', '));
      }
    }
    return { items: out };
  };
  // the selected link's panel, as fz.snapshot reads the tree
  fz.panelSnapshot = () => {
    const sel = fz.selected();
    const info = document.getElementById('linkinfo');
    const items = {};
    if (info && sel) { walkInto(items, info, `panel ${sel}`); }
    return { selected: sel, items };
  };
}

// ---- one fuzz session (one example, one page) ------------------------------------
export function makeSession({ browser, editor, workDir }) {
  const S = {
    page: null, errors: [], http: [], reqs: new Map(), lastReqAt: 0,
    dialogs: [], consoleLines: [], downloadDir: path.join(workDir, 'downloads'),
    knownJoints: [], baselineProblems: null, ownTabs: new Set(), current: null,
  };
  fs.mkdirSync(S.downloadDir, { recursive: true });
  const stamp = () => new Date().toISOString().slice(11, 23);

  S.open = async () => {
    const page = await browser.newPage();
    S.page = page;
    await page.setViewport({ width: 1500, height: 950 });
    const cdp = await page.createCDPSession();
    await cdp.send('Browser.setDownloadBehavior',
      { behavior: 'allow', downloadPath: S.downloadDir }).catch(() => {});
    await page.evaluateOnNewDocument(pageInstrument, DENY, TRANSIENT, STACKED);
    // the tabs open now; any other is one an action opened (see guardTabs)
    S.ownTabs = new Set(browser.targets().filter(t => t.type() === 'page'));
    page.on('pageerror', e => {
      S.errors.push({ kind: 'pageerror', text: String(e.message ?? e).split('\n')[0],
                      where: whereOf(e.stack) });
      S.consoleLines.push(`${stamp()} pageerror ${e.stack ?? e.message}`);
    });
    page.on('console', m => {
      S.consoleLines.push(`${stamp()} console.${m.type()} ${m.text()}`);
      if (m.type() !== 'error') { return; }
      const text = m.text();
      // the browser's own line for a 4xx/5xx response: the http oracle owns it
      if (/^Failed to load resource: the server responded with a status of/.test(text)) {
        return;
      }
      // the host's network interfaces changed under Chrome (a VPN or a
      // container bridge coming up): not the editor's doing
      if (/net::ERR_NETWORK_CHANGED/.test(text)) { return; }
      S.errors.push({ kind: 'console.error', text: text.slice(0, 300) });
    });
    page.on('request', r => { S.reqs.set(r, Date.now()); S.lastReqAt = Date.now(); });
    const fin = r => { S.reqs.delete(r); S.lastReqAt = Date.now(); };
    // A new document in the main frame ends every request of the one it
    // replaces, but Chrome does not always report that end: a fetch the old
    // page sent while the navigation was under way can get neither a
    // finished nor a failed event, and would stay "in flight" for good
    // (seen with the collision model poll on a reload).  Forget them here.
    page.on('framenavigated', f => {
      if (f !== page.mainFrame()) { return; }
      for (const r of S.reqs.keys()) {
        if (!(r.isNavigationRequest() && r.frame() === f)) { S.reqs.delete(r); }
      }
    });
    page.on('requestfinished', fin);
    page.on('requestfailed', r => {
      fin(r);
      const err = r.failure()?.errorText ?? '';
      // a navigation / reload aborts what was in flight; downloads too
      if (/ERR_ABORTED/.test(err)) { return; }
      S.consoleLines.push(`${stamp()} requestfailed ${r.url()} ${err}`);
    });
    page.on('response', r => {
      const u = new URL(r.url());
      S.http.push({ status: r.status(), path: u.pathname, method: r.request().method(),
                    at: Date.now() });
      if (r.status() >= 400) {
        const entry = S.http[S.http.length - 1];
        S.consoleLines.push(`${stamp()} http ${r.status()} ${r.request().method()} ${u.pathname}`);
        // what the server said, for the finding
        r.text().then(t => {
          entry.body = t.slice(0, 400);
          S.consoleLines.push(`${stamp()} http ${r.status()} body ${t.slice(0, 400)}`);
        }).catch(() => {});
      }
    });
    page.on('dialog', async d => {
      S.dialogs.push({ type: d.type(), message: d.message() });
      const plan = S.dialogPlan ?? {};
      try {
        if (d.type() === 'prompt') {
          if (plan.prompt === null) { await d.dismiss(); } else {
            await d.accept(plan.prompt ?? 'fz_variant');
          }
        } else if (d.type() === 'confirm') {
          if (plan.confirm === false) { await d.dismiss(); } else { await d.accept(); }
        } else { await d.accept(); }
      } catch { /* already handled */ }
    });
    await S.load();
  };

  S.load = async () => {
    await S.page.goto(`${editor.url}/?lang=${LANG}`,
      { waitUntil: 'domcontentloaded', timeout: SETTLE_TIMEOUT_MS });
    try {
      await S.page.waitForFunction(() => window.__fz && document.getElementById('viewer')?.robot
        && window.__fz.loads > 0, { timeout: SETTLE_TIMEOUT_MS, polling: 100 });
    } catch {
      throw new Finding('settle', 'settle:load',
        `the page showed no robot ${SETTLE_TIMEOUT_MS / 1000}s after a load`);
    }
    // a load that never settles is its own finding, not the next action's
    if (!await S.settle()) {
      throw new Finding('settle', 'settle:load',
        `the UI did not settle within ${SETTLE_TIMEOUT_MS / 1000}s after a load`
        + ` (${S.lastSettleWhy})`);
    }
  };

  // idle = no request in flight for SETTLE_QUIET_MS, no viewer load running,
  // and the loading bar gone.  Returns false on timeout.
  // requests that count: the page's own status polls never stop
  const pending = () => [...S.reqs.keys()]
    .filter(r => !/\/api\/(progress|swstatus)/.test(r.url()));
  S.settle = async (timeout = SETTLE_TIMEOUT_MS) => {
    const end = Date.now() + timeout;
    let idle = false;
    while (Date.now() < end) {
      await S.guardTabs();
      const quiet = Date.now() - S.lastReqAt >= SETTLE_QUIET_MS;
      idle = false;
      if (pending().length === 0 && quiet) {
        idle = await S.page.evaluate(() => window.__fz?.idle() ?? false)
          .catch(() => false);
        if (idle) {
          // two frames: the post-load work runs in a requestAnimationFrame
          await S.page.evaluate(() => new Promise(r =>
            requestAnimationFrame(() => requestAnimationFrame(r)))).catch(() => {});
          if (Date.now() - S.lastReqAt >= SETTLE_QUIET_MS && pending().length === 0) {
            return true;
          }
        }
      }
      await new Promise(r => setTimeout(r, 100));
    }
    // say what never finished, so a stuck UI and a harness gap look different
    const state = await S.page.evaluate(() => ({
      loading: window.__fz?.loading,
      loadbar: document.getElementById('loadbar')?.className,
    })).catch(e => ({ error: e.message }));
    S.lastSettleWhy = 'in flight: ' + (pending().map(r => new URL(r.url()).pathname)
      .slice(0, 5).join(', ') || 'none') + `; page idle: ${idle}; ${JSON.stringify(state)}`;
    return false;
  };

  S.eval = (fn, ...a) => S.page.evaluate(fn, ...a);

  // A new tab, or the editor's tab sent to the background, fails at once: a
  // hidden tab runs no requestAnimationFrame, so every later settle would
  // only end at its timeout.  The stray tab is closed and the editor brought
  // back to the front first, for the screenshot and the next sequence.
  const isStray = t => t.type() === 'page' && !S.ownTabs.has(t);
  S.guardTabs = async () => {
    const hidden = await S.page.evaluate(() => document.visibilityState === 'hidden')
      .catch(() => false);
    let stray = browser.targets().filter(isStray);
    if (!stray.length && !hidden) { return; }
    if (!stray.length) {
      // the tab that hid the editor can show up a moment after the hiding
      const t = await browser.waitForTarget(isStray, { timeout: NEWTAB_WAIT_MS })
        .catch(() => null);
      stray = t ? [t] : [];
    }
    const urls = [];
    for (const t of stray) {
      const p = await t.page().catch(() => null);
      urls.push(p?.url() ?? t.url());
      await p?.close().catch(() => {});
    }
    await S.page.bringToFront();
    const a = S.current;
    const what = a ? describeAction(a) : 'loading the editor';
    const on = a ? a.loc?.sig ?? a.kind : 'load';
    if (urls.length) {
      throw new Finding('newtab', `newtab:${on}`,
        `action opened a new tab: ${urls.join(', ')} (during ${what})`);
    }
    throw new Finding('newtab', `hidden:${on}`,
      `the editor's tab went hidden (document.visibilityState is 'hidden') during ${what}`);
  };

  // Click a control the way page.click does -- scroll it into view, aim at
  // the centre of its first client rect -- after a hit test at that very
  // point: when something else is drawn there, the click (and the hover on
  // the way) would land on it, so throw Covered instead.
  S.click = async (sel, opts = {}) => {
    const h = await S.page.$(sel);
    if (!h) { throw new Error(`No element found for selector: ${sel}`); }
    try {
      await h.scrollIntoViewIfNeeded();
      const { x, y } = await h.clickablePoint();
      const cover = await h.evaluate((el, px, py) => window.__fz.coverAt(el, px, py), x, y);
      if (cover) { throw new Covered(cover); }
      await S.page.mouse.click(x, y, opts);
    } finally {
      await h.dispose().catch(() => {});
    }
  };

  // Run fn with every group of the tree open, opened as a user does (a click
  // on its caret), then fold back the groups this opened, the inner ones
  // first, so the tree is left as it was.  A row in a folded group is not
  // drawn: a check that looks for a row must not read that as a lost edit.
  S.withGroupsOpen = async fn => {
    const opened = [];
    try {
      for (;;) {
        const next = (await S.eval(() => window.__fz.foldedGroups()))
          .find(k => !opened.includes(k));
        if (next === undefined) { break; }
        opened.push(next);
        if (!await S.eval(k => window.__fz.markCaret(k), next)) { continue; }
        await S.click('[data-fz-target]');
        await S.settle();
      }
      return await fn();
    } finally {
      for (const k of opened.reverse()) {
        const open = await S.eval(key => [...document.querySelectorAll('#joints .cadgroup')]
          .find(e => e.dataset.groupKey === key)?.dataset.open === '1', k);
        if (!open || !await S.eval(key => window.__fz.markCaret(key), k)) { continue; }
        await S.click('[data-fz-target]');
        await S.settle();
      }
    }
  };

  // What the page shows (fz.snapshot): the selected link's panel first (or
  // that of link `select`, selected for it), then -- with no selection, no
  // hover and every group open -- the tree, the counters and the scene, so
  // that selection highlights are no part of it.
  // The view toggles ([data-session] .toggle: TF view dims every mesh, the
  // merged view joins links, ...) are set as `view` says first, so both
  // snapshots see the robot through the same view.
  S.snapshot = async (select = null, view = null) => {
    for (const [id, on] of Object.entries(view ?? {})) {
      const differs = await S.eval((i, o) => {
        // a choice inside a view (VIEW_CHOICES): set after the toggles,
        // which come first in `view`, so its toggle is on again by then
        const choice = window.__fz.viewChoices[i];
        if (choice) { return choice.set(o); }
        const b = document.getElementById(i);
        if (!b || b.disabled || b.classList.contains('active') === o) { return false; }
        b.click();
        return true;
      }, id, on);
      if (differs) { await S.settle(); }
    }
    // a tree narrowed to some joints (the name filter, "to check", "by motor")
    // lists all of them again after a reload: typing in the filter ends each
    // of the three.  Only then, as it redraws the rows.
    if (await S.eval(() => {
      const filter = document.getElementById('jfilter');
      const on = id => {
        const b = document.getElementById(id);
        return !!b && b.style.display !== 'none' && b.style.opacity === '1';
      };
      if (!filter?.value && !on('jcheckonly') && !on('jdriveview')) { return false; }
      filter.value = '';
      filter.dispatchEvent(new Event('input', { bubbles: true }));
      return true;
    })) { await S.settle(); }
    if (select) {
      await S.ensureCtx({ ctx: { type: 'link', name: select } });
      await S.settle();
    }
    // session state an edit in the link panel selects and a fresh load does
    // not: the selected collision primitive (its row `.on`, its edit form and
    // its highlight in the scene).  Clicking its name again unselects it; the
    // list and the values of the primitives stay in the comparison.  (The fit
    // region and the armed pick are in a [data-session] block, left out.)
    if (await S.eval(() => {
      const pick = document.querySelector('.cl-item.on .cl-pick');
      if (!pick) { return false; }
      pick.click();
      return true;
    })) { await S.settle(); }
    // two more things the page keeps on purpose and a fresh load cannot have:
    // the links picked together (their highlight; the bulk bar's x clears
    // them), and a number typed in the joint panel and not applied yet, which
    // outlives the panel's redraw (joint-type.js typedPanelFields: a field
    // that differs from the value it was built with).
    if (await S.eval(() => {
      const bar = document.getElementById('bulkbar');
      const picked = !!bar && getComputedStyle(bar).display !== 'none';
      if (picked) { document.getElementById('bulkclose').click(); }
      for (const inp of document.querySelectorAll('.jpanel input[type="number"]')) {
        inp.value = inp.defaultValue;
      }
      return picked;
    })) { await S.settle(); }
    const panel = await S.eval(() => window.__fz.panelSnapshot());
    await S.page.mouse.move(1, 1);
    await S.eval(() => document.activeElement?.blur?.());
    // Escape first closes what lies over the scene (the mass list), and only
    // then unselects
    for (let i = 0; i < 3 && await S.eval(() => window.__fz.selected()); i++) {
      await S.page.keyboard.press('Escape');
      await S.settle();
    }
    const rest = await S.withGroupsOpen(async () => {
      // a row folded with its caret hides its children's rows: view state
      while (await S.eval(() => {
        const c = [...document.querySelectorAll('#joints .joint .caret')]
          .find(e => e.textContent === '▸' && e.style.cursor === 'pointer');
        c?.click();
        return !!c;
      })) { await S.settle(); }
      return S.eval(() => window.__fz.snapshot());
    });
    const views = await S.eval(() => {
      const out = Object.fromEntries(
        [...document.querySelectorAll('[data-session] button.toggle[id]')]
          .map(b => [b.id, b.classList.contains('active')]));
      for (const [k, c] of Object.entries(window.__fz.viewChoices)) {
        const v = c.get();
        if (v !== null) { out[k] = v; }
      }
      return out;
    });
    return { selected: panel.selected, view: views, items: { ...panel.items, ...rest.items } };
  };

  // establish the context a locator lives in (select its link)
  S.ensureCtx = async loc => {
    if (loc.ctx.type !== 'link') { return true; }
    const cur = await S.eval(() => window.__fz.selected());
    if (cur === loc.ctx.name) { return true; }
    // select through the tree, as a user does; the 3D click is not reliable
    // for a link hidden behind another one
    const clicked = await S.eval(name => {
      document.querySelectorAll('[data-fz-target]')
        .forEach(e => e.removeAttribute('data-fz-target'));
      // a row a tree filter hides (e.g. "only the classifier's guesses")
      // cannot be clicked: treat the link as out of reach
      const el = [...document.querySelectorAll(
        `#joints .joint[data-link="${CSS.escape(name)}"] .jname`)]
        .find(e => e.getClientRects().length);
      if (!el) { return false; }
      el.scrollIntoView({ block: 'center' });
      el.setAttribute('data-fz-target', '1');
      return true;
    }, loc.ctx.name);
    if (!clicked) { return false; }
    try {
      await S.click('[data-fz-target]');
    } catch (e) {
      // laid out but not clickable (zero-size or covered): out of reach too
      if (/not clickable/.test(e.message)) { return false; }
      throw e;
    }
    await S.settle();
    return (await S.eval(() => window.__fz.selected())) === loc.ctx.name;
  };

  return S;
}

// ---- action generation ------------------------------------------------------------
const NAME_POOL = n => [`fz_${n}`, `fz_link_${n}`, `fz_j${n}`];
function genValue(r, c, names) {
  if (c.kind === 'select') {
    const opts = c.options.filter(o => o !== c.value);
    return opts.length ? r.pick(opts) : c.value;
  }
  if (c.kind === 'color') {
    return '#' + [0, 0, 0].map(() => r.int(256).toString(16).padStart(2, '0')).join('');
  }
  if (c.kind === 'range') {
    const lo = Number(c.min || 0), hi = Number(c.max || 100);
    return String(lo + (hi - lo) * r.next());
  }
  if (c.kind === 'rename') {
    const roll = r.next();
    if (roll < 0.7) { return r.pick(NAME_POOL(r.int(1000))); }
    if (roll < 0.8) { return ''; }                         // back to default
    if (roll < 0.9 && names.length) { return r.pick(names); } // a clash
    return r.pick(['a b', 'x/y', 'ünï', '1abc', 'n'.repeat(70)]);
  }
  if (c.kind === 'type') {
    if (c.inputType === 'number' || /rnum/.test(c.sig)) {
      const cur = Number(c.value);
      const lo = c.min !== '' && c.min != null ? Number(c.min) : null;
      const hi = c.max !== '' && c.max != null ? Number(c.max) : null;
      const roll = r.next();
      let v;
      if (roll < 0.35 && Number.isFinite(cur)) {
        v = cur + (r.next() - 0.5) * Math.max(1, Math.abs(cur));
      } else if (roll < 0.65) {
        const a = lo ?? -180, b = hi ?? 180;
        v = a + (b - a) * r.next();
      } else if (roll < 0.75) {
        v = 0;
      } else if (roll < 0.85) {
        v = r.pick([-1, 1]) * r.pick([1e-9, 1e6, 0.001, 3600]);
      } else if (roll < 0.93) {
        return '';
      } else {
        return r.pick(['-', '1e', '--5']);
      }
      return String(Math.round(v * 1000) / 1000);
    }
    const roll = r.next();
    if (roll < 0.5) { return `fz_${r.int(1000)}`; }
    if (roll < 0.65) { return ''; }
    if (roll < 0.8 && names.length) { return r.pick(names).slice(0, 6); }
    return r.pick(['a b', '../x', 'ünï', 'UPPER', 'n'.repeat(70), 'base_link']);
  }
  return null;
}

// one random action, chosen from what the page offers right now
export async function generateAction(S, r) {
  const cands = await S.eval(() => window.__fz.enumerate());
  const names = await S.eval(() => window.__fz.links());
  const groups = {};
  for (const c of cands) {
    (groups[c.container] ??= []).push(c);
  }
  // meta actions the DOM does not list
  const meta = ['key', 'viewerClick', 'reload', 'undo', 'redo'];
  const weights = [
    ['jpanel', 6], ['linkinfo', 5], ['tree', 5], ['overlay', 4], ['doc', 4],
    ['meta', 3],
  ].filter(([g]) => g === 'meta' || groups[g]?.length);
  const total = weights.reduce((s, [, w]) => s + w, 0);
  let roll = r.next() * total, group = 'meta';
  for (const [g, w] of weights) { if ((roll -= w) < 0) { group = g; break; } }
  const verify = { undoRedo: r.chance(0.6), persist: r.chance(0.7) };
  if (group === 'meta') {
    const m = r.pick(meta);
    if (m === 'key') { return { kind: 'key', key: r.pick(KEYS), verify }; }
    if (m === 'viewerClick') {
      return { kind: 'viewerClick', link: names.length && r.chance(0.85)
        ? r.pick(names) : null, verify };
    }
    return { kind: m, verify };
  }
  // within a group, favour the controls that edit the model: the tree has
  // one checkbox per row that only feeds the bulk bar
  const pool = groups[group];
  const c = r.pick(pool);
  const loc = { ctx: c.ctx, sig: c.sig, nth: c.nth };
  const act = { kind: c.kind, loc, label: c.label, container: c.container, group: c.group,
                overlay: c.overlay, verify };
  const v = genValue(r, c, names);
  if (v !== null && v !== undefined) { act.value = v; }
  if (c.kind === 'type') { act.commit = r.pick(['Enter', 'Tab']); }
  if (c.kind === 'rename') { act.commit = r.chance(0.9) ? 'Enter' : 'Escape'; }
  act.dialog = { prompt: r.chance(0.85) ? `fzv_${r.int(100)}` : null,
                 confirm: r.chance(0.85) };
  return act;
}

// a context for messages: its identity, and the text it shows when that differs
// (replays recorded before rows had an identity carry no text)
const ctxLabel = ctx => `${ctx.type}:${ctx.name}` +
  (ctx.text && ctx.text !== ctx.name ? ` ("${ctx.text}")` : '');

const describeAction = a => {
  if (a.kind === 'key') { return `key ${a.key}`; }
  if (a.kind === 'viewerClick') { return `click 3D ${a.link ?? '(empty space)'}`; }
  if (!a.loc) { return a.kind; }
  const where = a.loc.ctx.type === 'doc' ? '' : `${ctxLabel(a.loc.ctx)} `;
  const v = a.value === undefined ? '' : ` = ${JSON.stringify(a.value)}`;
  return `${a.kind} ${where}${a.loc.sig}#${a.loc.nth}${v}` +
    (a.commit ? ` +${a.commit}` : '') + (a.label ? `  "${a.label}"` : '');
};

// ---- action execution ---------------------------------------------------------------
// returns { applied: bool, note }
export async function performAction(S, a) {
  const page = S.page;
  S.dialogPlan = a.dialog ?? {};
  if (a.kind === 'reload') { await S.load(); return { applied: true }; }
  if (a.kind === 'undo' || a.kind === 'redo') {
    // the toolbar buttons, as a user clicks them
    const id = a.kind === 'undo' ? '#undo' : '#redo';
    const enabled = await S.eval(sel => !document.querySelector(sel)?.disabled, id);
    if (!enabled) { return { applied: false, note: `${id} disabled` }; }
    await S.click(id);
    return { applied: true };
  }
  if (a.kind === 'key') {
    const parts = a.key.split('+');
    const key = parts.pop();
    for (const m of parts) { await page.keyboard.down(m); }
    await page.keyboard.press(key);
    for (const m of parts.reverse()) { await page.keyboard.up(m); }
    return { applied: true };
  }
  if (a.kind === 'viewerClick') {
    let pt = null;
    if (a.link) { pt = await S.eval(n => window.__fz.linkPoint(n), a.link); }
    if (a.link && !pt) { return { applied: false, note: 'link not on screen' }; }
    if (!pt) {
      pt = await S.eval(() => {
        const r = document.getElementById('viewer').getBoundingClientRect();
        return { x: r.left + 8, y: r.bottom - 8 };
      });
    }
    await page.mouse.click(pt.x, pt.y);
    return { applied: true };
  }
  if (!await S.ensureCtx(a.loc)) { return { applied: false, note: 'context gone' }; }
  const d = await S.eval(loc => window.__fz.resolve(loc), a.loc);
  if (!d) { return { applied: false, note: 'control gone' }; }
  const sel = '[data-fz-target]';
  if (a.kind === 'click') {
    await S.click(sel);
  } else if (a.kind === 'select') {
    if (!d.options?.includes(a.value)) { return { applied: false, note: 'option gone' }; }
    await page.focus(sel);
    await page.select(sel, a.value);
  } else if (a.kind === 'type') {
    await S.click(sel, { clickCount: 3 });
    await page.keyboard.down('Control');
    await page.keyboard.press('a');
    await page.keyboard.up('Control');
    await page.keyboard.press('Backspace');
    if (a.value) { await page.keyboard.type(a.value); }
    await page.keyboard.press(a.commit ?? 'Tab');
  } else if (a.kind === 'color') {
    await page.focus(sel);
    await S.eval((s, v) => {
      const el = document.querySelector(s);
      el.value = v;
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    }, sel, a.value);
  } else if (a.kind === 'range') {
    await page.focus(sel);
    await S.eval((s, v) => {
      const el = document.querySelector(s);
      el.value = v;
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    }, sel, a.value);
  } else if (a.kind === 'rename') {
    await S.click(sel, { clickCount: 2 });
    await page.keyboard.down('Control');
    await page.keyboard.press('a');
    await page.keyboard.up('Control');
    if (a.value) { await page.keyboard.type(a.value); } else {
      await page.keyboard.press('Backspace');
    }
    await page.keyboard.press(a.commit ?? 'Enter');
  } else {
    return { applied: false, note: `unknown kind ${a.kind}` };
  }
  return { applied: true, checkedBefore: d.checked };
}

// ---- oracles --------------------------------------------------------------------------
class Finding extends Error {
  constructor(oracle, key, detail) {
    super(`[${oracle}] ${detail}`);
    this.oracle = oracle;
    this.key = key;          // normalised: same bug, same key
    this.detail = detail;
  }
}

// a control something else is drawn over (see S.click); `cover` is what
// window.__fz.coverAt found
class Covered extends Error {
  constructor(cover) {
    super(`${cover.target} is covered by ${cover.cover}`);
    this.cover = cover;
  }
}
const coveredKey = c => `covered:${c.target}->${c.cover}`;
const coveredDetail = c => `${c.target} is covered by ${c.cover}`
  + (c.text ? ` ("${c.text}")` : '') + (c.layer ? ` in ${c.layer}` : '')
  + ` at (${c.x}, ${c.y}): a click aimed at it lands on the cover`;

const numEq = (a, b, tol) => {
  const x = Number(a), y = Number(b);
  if (!Number.isFinite(x) || !Number.isFinite(y)) { return String(a) === String(b); }
  return Math.abs(x - y) <= tol;
};
function valueTol(c) {
  const step = Number(c?.step);
  return Number.isFinite(step) && step > 0 ? step / 2 + 1e-9 : 1e-6;
}
const valuesMatch = (entered, shown, c) => {
  if (typeof entered === 'boolean') { return entered === shown; }
  if (c?.kind === 'color') { return String(entered).toLowerCase() === String(shown).toLowerCase(); }
  if (c?.kind === 'type' && (c.inputType === 'number' || /rnum/.test(c.sig))) {
    if (String(entered).trim() === '' || String(shown).trim() === '') {
      return String(entered).trim() === String(shown).trim();
    }
    return numEq(entered, shown, Math.max(valueTol(c), 1e-6 * Math.abs(Number(entered))));
  }
  return String(entered) === String(shown);
};

// press the toolbar's undo / redo; when a layout hides the toolbar (move
// mode) use the keyboard shortcut a user would
async function histButton(S, id) {
  const shown = await S.eval(i => document.getElementById(i).getClientRects().length > 0, id);
  if (shown) { await S.click(`#${id}`); return; }
  await S.eval(() => document.activeElement?.blur());
  await S.page.keyboard.down('Control');
  await S.page.keyboard.press(id === 'undo' ? 'z' : 'y');
  await S.page.keyboard.up('Control');
}

function poseDiff(before, after, { commonOnly = false } = {}) {
  // match every link's pose to one after the edit, ignoring names: a rename
  // changes the names, not where anything is.  `commonOnly` compares just the
  // links on both sides, by name: the link set itself may change
  let a = Object.entries(before), b = Object.entries(after);
  if (commonOnly) {
    a = a.filter(([n]) => n in after);
    b = b.filter(([n]) => n in before);
  }
  if (a.length !== b.length) { return `link count ${a.length} -> ${b.length}`; }
  const used = new Set();
  // compare where the shape is drawn when the link has one on both sides
  // (a root-frame change moves the root link's frame, not its shape), else
  // the link frame (frame-only drops the shape)
  const pick = (p, q) => (p.v && q.v ? [p.v, q.v] : [p.f, q.f]);
  const same = (p, q) => {
    const [m, n] = pick(p, q);
    return m.every((v, i) => Math.abs(v - n[i]) <= POSE_TOL);
  };
  for (const [name, m] of a) {
    const direct = after[name];
    if (direct && same(m, direct) && !used.has(name)) { used.add(name); continue; }
    const hit = b.find(([n2, m2]) => !used.has(n2) && same(m, m2));
    if (!hit) {
      const [p, q] = direct ? pick(m, direct) : [null, null];
      const moved = direct ? Math.max(...p.map((v, i) => Math.abs(v - q[i])))
        .toExponential(2) : 'gone';
      return `link ${name} moved (max element diff ${moved})`;
    }
    used.add(hit[0]);
  }
  return null;
}

function urdfDiff(viewer, built) {
  const out = [];
  const vl = new Set(viewer.links), bl = new Set(built.links);
  const onlyV = [...vl].filter(x => !bl.has(x)), onlyB = [...bl].filter(x => !vl.has(x));
  if (onlyV.length) { out.push(`links only in viewer: ${onlyV.slice(0, 5).join(',')}`); }
  if (onlyB.length) { out.push(`links only in CLI build: ${onlyB.slice(0, 5).join(',')}`); }
  const vj = viewer.joints, bj = built.joints;
  const jv = Object.keys(vj), jb = Object.keys(bj);
  const ojv = jv.filter(x => !(x in bj)), ojb = jb.filter(x => !(x in vj));
  if (ojv.length) { out.push(`joints only in viewer: ${ojv.slice(0, 5).join(',')}`); }
  if (ojb.length) { out.push(`joints only in CLI build: ${ojb.slice(0, 5).join(',')}`); }
  for (const n of jv.filter(x => x in bj)) {
    const a = vj[n], b = bj[n];
    for (const k of ['type', 'parent', 'child']) {
      if (a[k] !== b[k]) { out.push(`joint ${n} ${k}: viewer ${a[k]} vs CLI ${b[k]}`); }
    }
    for (const k of ['xyz', 'rpy', 'axis']) {
      if (a[k].some((v, i) => Math.abs(v - b[k][i]) > URDF_TOL)) {
        out.push(`joint ${n} ${k}: viewer ${a[k].join(' ')} vs CLI ${b[k].join(' ')}`);
      }
    }
  }
  return out;
}

// ---- run one sequence -------------------------------------------------------------------
// `plan` is either { seed, steps } (generate) or { actions } (replay);
// `strict` turns the known-bug list off (a replay must fail on its bug).
// Resolves { ok, finding, log, actions } -- actions holds what was executed.
// The differences of two page snapshots (fz.snapshot), one per thing.
// `what` names the kind of thing and field without the names of the robot's
// parts, for the finding's key (shrinking and the known list).
export function snapshotDiff(before, after) {
  const out = [];
  const keys = [...new Set([...Object.keys(before.items), ...Object.keys(after.items)])].sort();
  for (const k of keys) {
    const shown = before.items[k] ?? null, fresh = after.items[k] ?? null;
    if (shown === fresh) { continue; }
    const [head, ...rest] = k.split('/');
    const what = `${head.split(' ')[0]}/${rest.join('/').replace(/#\d+$/, '')}`;
    out.push({ thing: k, what, shown, fresh });
  }
  return out;
}

// The persist check of a rename after a reload.  `seen.model`: what the
// robot the page loaded has of that name ('link', 'joint' or null);
// `seen.tree`: a row of the tree shows it with every group open.  Returns the
// finding, or null.
export function renameFinding(name, seen) {
  if (!seen.model) {
    return { key: 'rename',
             detail: `renamed to ${name} but after a reload the robot has no link or joint of that name` };
  }
  if (seen.model === 'link' && !seen.tree) {
    return { key: 'rename-not-in-tree',
             detail: `renamed link ${name}: after a reload the robot has it but no row`
               + ' of the tree shows it, with every group open' };
  }
  return null;
}

export async function runSequence({ browser, example, workRoot, oracle, outDir, plan, quiet }) {
  const say = (...m) => { if (!quiet) { console.log(...m); } };
  const editor = await startEditor(example, workRoot, oracle);
  const S = makeSession({ browser, editor, workDir: workRoot });
  const r = plan.seed !== undefined ? rng(plan.seed) : null;
  const rStale = plan.seed !== undefined ? rng((plan.seed ^ 0x5eed5) >>> 0) : null;
  const executed = [];
  const logLines = [];
  let finding = null;
  let failCtx = null;
  // inputs typed but not yet committed, per container: what a later Apply
  // click must make persistent
  const dirty = new Map();
  const overlayOpener = {};
  // soft findings: reported, but the sequence goes on
  const notes = [];
  const note = (oracle, key, detail, known = null) => {
    if (!notes.some(n => n.key === key)) { notes.push({ oracle, key, detail, known }); }
  };
  // a finding on the known list (fuzz-known.json) is noted and the
  // sequence goes on, so one known bug does not hide the next
  const fail = (oracle, key, detail) => {
    const k = !plan.strict && KNOWN.find(x => x.oracle === oracle
      && (x.key.startsWith(':') ? key.includes(x.key) : key.startsWith(x.key)));
    if (k) { note(oracle, key, detail, k.why); return; }
    throw new Finding(oracle, key, detail);
  };
  // filter the tree and clear the filter: a UI-only redraw of the rows
  const redrawTree = async () => {
    await S.eval(() => {
      const f = document.getElementById('jfilter');
      const v = f.value;
      f.value = v + 'x';
      f.dispatchEvent(new Event('input', { bubbles: true }));
      f.value = v;
      f.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await S.settle();
  };
  // how often each oracle had something to check, and how many edits landed
  const stats = { applied: 0, edits: 0, config: 0, kinematics: 0, urdf: 0, undo: 0, persist: 0, stale: 0 };
  try {
    await S.open();
    const ok0 = await S.settle();
    if (!ok0) { throw new Finding('settle', 'initial load', 'the editor never settled after load'); }
    const cfg0 = configFiles(editor.dir);
    let known = (await S.eval(() => window.__fz.viewerUrdf()))?.joints ?? {};
    S.knownJoints = Object.keys(known);
    let problems0 = [];
    if (example.cad && cfg0.length) {
      const c = await oracle.call({ op: 'check', path: cfg0[0], known_joints: S.knownJoints });
      if (!c.ok) { throw new Finding('config', 'initial', `initial joints.yaml does not load: ${c.error}`); }
      problems0 = c.problems;
    }
    if (S.errors.length) {
      throw new Finding('page', `load:${S.errors[0].kind}`,
        `error while loading: ${S.errors[0].text}`);
    }
    const total = plan.actions ? plan.actions.length : plan.steps;
    for (let i = 0; i < total; i++) {
      const a = plan.actions ? plan.actions[i] : await generateAction(S, r);
      if (!plan.actions && a.verify) { a.verify.stale = rStale.chance(STALE_SHARE); }
      const before = snapshotConfig(editor.dir);
      const posesBefore = await S.eval(() => window.__fz.poses());
      const modeBefore = await S.eval(() => window.__fz.viewerMode());
      const loadsBefore = await S.eval(() => window.__fz.loads);
      const logN = await S.eval(() => window.__fz.logCount());
      const errN = S.errors.length, httpN = S.http.length, dlgN = S.dialogs.length;
      const rejN = await S.eval(() => window.__fz.rejections.length);
      const t0 = Date.now();
      S.current = a;
      let res;
      let covered = null;
      try {
        res = await performAction(S, a);
      } catch (e) {
        if (e instanceof Covered) {
          covered = e.cover;
          res = { applied: false, note: `covered by ${covered.cover}` };
        } else if (e instanceof Finding) {
          // a reload that never settles is a finding, not an action that missed
          executed.push(a);
          logLines.push(`${String(i).padStart(3)}    ${describeAction(a)}`);
          throw e;
        } else {
          res = { applied: false, note: `perform: ${String(e.message).split('\n')[0]}` };
        }
      }
      executed.push(a);
      const line = `${String(i).padStart(3)} ${res.applied ? '  ' : '--'} ${describeAction(a)}` +
        (res.note ? `   (${res.note})` : '');
      logLines.push(line);
      say(`  ${nowS()} ${line}`);
      failCtx = { i, a, before };
      if (covered) {
        // under an overlay the fuzzer opened: out of reach for now (see
        // TRANSIENT); under anything else: the layout is broken
        if (covered.transient) {
          note('covered', coveredKey(covered),
            `${coveredDetail(covered)} (${covered.transient} in front; action skipped)`);
        } else {
          fail('covered', coveredKey(covered), coveredDetail(covered));
        }
      }
      await S.guardTabs();
      if (!res.applied) { continue; }
      stats.applied += 1;
      if (!await S.settle()) {
        failCtx = { i, a, before };
        throw new Finding('settle', `settle:${a.kind}`,
          `the UI did not settle within ${SETTLE_TIMEOUT_MS / 1000}s after ${describeAction(a)}`
          + ` (${S.lastSettleWhy})`);
      }
      failCtx = { i, a, before };
      // (0) the editor process itself: a refused connection is its symptom
      if (editor.proc.exitCode !== null || editor.proc.signalCode !== null) {
        throw new Finding('server', `server-exit:${editor.proc.signalCode ?? editor.proc.exitCode}`,
          `the editor process exited (code ${editor.proc.exitCode}, signal `
          + `${editor.proc.signalCode}) during ${describeAction(a)}; see server.log`);
      }
      // (1) page errors
      const rej = await S.eval(n => window.__fz.rejections.slice(n), rejN);
      const errs = [...S.errors.slice(errN),
        ...rej.map(t => ({ kind: 'unhandledrejection', text: t.split('\n')[0],
                           where: whereOf(t) }))];
      for (const e of errs) {
        // keyed by the script it came from, not the line: same bug, same key
        const src = (e.where ?? '').replace(/:\d+(:\d+)?$/, '');
        fail('page', `${e.kind}:${src ? src + ':' : ''}${e.text.replace(/[\d'"`]+/g, '').slice(0, 80)}`,
          `${e.kind}: ${e.text}${e.where ? ` (at ${e.where})` : ''}`);
      }
      // (2) http
      const resp = S.http.slice(httpN);
      const msgs = await S.eval(n => window.__fz.logSince(n), logN);
      const userMsg = msgs.some(m => /\b(err|wrn|warn)\b/.test(m.cls))
        || S.dialogs.length > dlgN;
      for (const h of resp) {
        if (h.status >= 500) {
          fail('http', `5xx:${h.path}:${errorGist(h.body)}`, `${h.status} from ${h.method} ${h.path}`
            + (h.body ? `: ${h.body}` : ''));
        }
        if (h.status >= 400 && h.method === 'GET' && !userMsg) {
          // a read the page makes on its own: note it, keep fuzzing
          note('http', `get-4xx:${h.path}`,
               `${h.status} from GET ${h.path} and no message shown to the user`);
          continue;
        }
        if (h.status >= 400 && !/favicon/.test(h.path) && !userMsg) {
          fail('http', `4xx-silent:${h.path}`,
            `${h.status} from ${h.method} ${h.path} and no message shown to the user`);
        }
      }
      const writes = [...new Set(resp.filter(h => h.method === 'POST'
        && h.status < 400 && !READONLY.test(h.path)).map(h => h.path))];
      const after = snapshotConfig(editor.dir);
      const changed = !sameSnap(before, after);
      const loaded = (await S.eval(() => window.__fz.loads)) > loadsBefore;
      const mode = await S.eval(() => window.__fz.viewerMode());
      if (changed) { stats.edits += 1; }
      if (changed) { logLines.push(`      wrote ${writes.join(' ') || '(no POST seen)'}`); }
      // (3) config loads strictly, no new validate() problem
      if (changed && example.cad) {
        const cfg = configFiles(editor.dir);
        if (cfg.length) {
          const c = await oracle.call({ op: 'check', path: cfg[0], known_joints: S.knownJoints });
          stats.config += 1;
          if (!c.ok) {
            fail('config', `load:${(writes[0] ?? a.kind)}`,
              `joints.yaml no longer loads after ${describeAction(a)}: ${c.error}`);
          }
          const fresh = c.problems.filter(p => !problems0.includes(p));
          if (fresh.length) {
            fail('config', `validate:${writes[0] ?? a.kind}`,
              `new validate() problem after ${describeAction(a)}: ${fresh[0]}`);
          }
        }
      }
      // (6) edits that must not move anything
      if (changed && writes.length && writes.every(w => NONKIN.has(w))
          && posesBefore && !modeBefore.preview && !mode.preview
          && modeBefore.merged === mode.merged) {
        const posesAfter = await S.eval(() => window.__fz.poses());
        stats.kinematics += 1;
        // the merged view lumps a fixed child into its parent only when the
        // parent has a mesh (mesh-less frames are kept, see the mergeview
        // button), so a frame-only toggle there changes which links exist
        const commonOnly = mode.merged && writes.includes('/api/set_frame_only');
        const d = posesAfter ? poseDiff(posesBefore, posesAfter, { commonOnly })
          : 'robot gone';
        if (d) {
          fail('kinematics', `moved:${writes.join(',')}`,
            `${writes.join(',')} must not move links, but ${d}`);
        }
      }
      // (7) the viewer shows what the CLI builds from the same file
      if (example.cad && loaded && changed && mode.robot && !mode.preview && !mode.merged) {
        const viewerU = await S.eval(() => window.__fz.viewerUrdf());
        stats.urdf += 1;
        const built = await oracle.call({ op: 'build', pkg_dir: editor.dir,
                                          work: path.join(workRoot, `${example.name}.cli`) });
        if (!built.ok) {
          fail('urdf', `cli-build:${errorGist(JSON.stringify({ error: built.error }))}`,
            `the CLI cannot build the file the editor wrote: ${built.error}`);
        }
        const diff = urdfDiff(viewerU, built);
        if (diff.length) {
          fail('urdf', `mismatch:${writes[0] ?? a.kind}`,
            `viewer URDF differs from the CLI build: ${diff.slice(0, 3).join('; ')}`);
        }
        S.knownJoints = Object.keys(built.joints);
      }
      // remember what the user typed / chose, for the persistence check
      const resolved = a.loc ? await S.eval(l => window.__fz.resolve(l), a.loc).catch(() => null) : null;
      const container = a.loc && a.group ? `${a.loc.ctx.type}:${a.loc.ctx.name}:${a.group}` : null;
      // (not for session state: a later click in the same block -- the
      // joint panel's flip, a collision "add" -- does not save a pose or a
      // tool setting, and nothing is meant to)
      if (a.loc && ['type', 'select', 'color', 'range'].includes(a.kind)
          && !(resolved ?? a).session
          && container && ['jpanel', 'linkinfo', 'overlay'].includes(a.container)) {
        if (!changed) {
          const m = dirty.get(container) ?? [];
          dirty.set(container, [...m.filter(x => x.loc.sig !== a.loc.sig
            || x.loc.nth !== a.loc.nth), { loc: a.loc, value: a.value, c: resolved }]);
        }
      }
      // (5) undo, then redo, through the toolbar -- for an edit, not for an
      // undo / redo itself
      const isHistory = writes.some(w => /^\/api\/(undo|redo)$/.test(w));
      if (changed && a.verify?.undoRedo && !isHistory) {
        const canUndo = await S.eval(() => !document.getElementById('undo').disabled);
        if (canUndo) {
          const hist0 = await S.eval(async () => (await fetch('/api/history')).json());
          stats.undo += 1;
          await histButton(S, 'undo');
          if (!await S.settle()) { throw new Finding('settle', 'settle:undo', `the UI did not settle after undo (${S.lastSettleWhy})`); }
          const undone = snapshotConfig(editor.dir);
          const redoOk = await S.eval(() => !document.getElementById('redo').disabled);
          if (!redoOk) {
            fail('undo', `redo-disabled:${writes[0] ?? a.kind}`,
              `redo is disabled right after undoing ${describeAction(a)}`);
          }
          await histButton(S, 'redo');
          if (!await S.settle()) { throw new Finding('settle', 'settle:redo', `the UI did not settle after redo (${S.lastSettleWhy})`); }
          const redone = snapshotConfig(editor.dir);
          if (!sameSnap(redone, after)) {
            fail('undo', `redo-bytes:${writes[0] ?? a.kind}`,
              `undo+redo of ${describeAction(a)} does not return the same joints.yaml bytes`
              + `\n--- after edit\n${snapText(after)}\n--- after undo+redo\n${snapText(redone)}`);
          }
          // one history entry for this action: undo must restore the bytes
          const steps = hist0.undo?.length ?? 0;
          if (writes.length === 1 && steps > 0 && !sameSnap(dropEmptyOverlay(undone, before), before)) {
            fail('undo', `undo-bytes:${writes[0]}`,
              `undo after ${describeAction(a)} does not restore joints.yaml`
              + `\n--- before edit\n${snapText(before)}\n--- after undo\n${snapText(undone)}`);
          }
          const rej2 = await S.eval(n => window.__fz.rejections.slice(n), rejN);
          if (S.errors.length > errN || rej2.length) {
            const e = S.errors[errN] ?? { kind: 'unhandledrejection', text: rej2[0] };
            fail('page', `undo:${e.kind}`, `${e.kind} during undo/redo: ${e.text}`);
          }
        }
      }
      // (8) what the page shows is what a fresh load shows: a snapshot just
      // before the (one) reload of this step, compared with one after it
      const wantStale = changed && a.verify?.stale;
      let reloaded = false;
      const reload = async () => {
        if (reloaded) { return; }
        reloaded = true;
        const staleBefore = wantStale ? await S.snapshot() : null;
        await S.load();
        if (!staleBefore) { return; }
        stats.stale += 1;
        logLines.push('      reload: compare what the page showed with a fresh load');
        const fresh = await S.snapshot(staleBefore.selected, staleBefore.view);
        const diffs = snapshotDiff(staleBefore, fresh);
        if (diffs.length) {
          const d = diffs[0];
          fail('stale', `${writes[0] ?? a.kind}:${d.what}`,
            `after ${describeAction(a)} the page showed ${d.thing} = ${JSON.stringify(d.shown)},`
            + ` a fresh load shows ${JSON.stringify(d.fresh)}`
            + (diffs.length > 1 ? `; ${diffs.length - 1} more:\n`
              + diffs.slice(1, 12).map(x => `  ${x.thing}: ${JSON.stringify(x.shown)}`
                + ` -> ${JSON.stringify(x.fresh)}`).join('\n') : ''));
        }
      };
      // (4) persistence across a reload
      if (changed && a.verify?.persist) {
        const expect = [];
        if ((resolved ?? a).session) {
          // view / tool state ([data-session]): a reload resets it by design
        } else if (a.kind === 'rename' && a.commit === 'Enter'
            && /^[A-Za-z_][A-Za-z0-9_]{0,40}$/.test(a.value ?? '')) {
          expect.push({ rename: a.value, loc: a.loc });
        } else if (a.loc && ['type', 'select', 'color', 'range'].includes(a.kind)
                   || (a.loc && a.kind === 'click' && resolved?.checked !== undefined)) {
          const shown = await S.eval(l => window.__fz.readValue(l), a.loc).catch(() => null);
          // a checkbox click asks for the opposite of what it showed
          const entered = a.kind === 'click' ? !res.checkedBefore : a.value;
          if (shown !== null && valuesMatch(entered, shown, resolved)) {
            expect.push({ loc: a.loc, value: shown, c: resolved, opener: overlayOpener[a.overlay] });
          } else if (shown !== null && a.kind === 'click' && !userMsg) {
            // the file took the edit but the control shows the old state:
            // redraw the tree (UI only) to tell stale drawing from a lost edit
            await redrawTree();
            const again = await S.eval(l => window.__fz.readValue(l), a.loc).catch(() => null);
            if (again !== null && valuesMatch(entered, again, resolved)) {
              fail('persist', `stale-after-edit:${a.loc.sig}`,
                `${ctxLabel(a.loc.ctx)} ${a.loc.sig} was set to ${entered} and the file`
                + ` changed, but the rebuilt UI showed ${shown} until the tree was redrawn`);
              expect.push({ loc: a.loc, value: again, c: resolved, opener: overlayOpener[a.overlay] });
            } else {
              fail('persist', `not-shown:${a.loc.sig}`,
                `${ctxLabel(a.loc.ctx)} ${a.loc.sig} was set to ${entered} and the file`
                + ` changed, but the UI shows ${again ?? shown}`);
            }
          }
        } else if (a.loc && a.kind === 'click' && dirty.has(container)) {
          // an Apply button: what was typed into its panel must stick
          for (const d of dirty.get(container) ?? []) {
            const shown = await S.eval(l => window.__fz.readValue(l), d.loc).catch(() => null);
            if (shown !== null && valuesMatch(d.value, shown, d.c)) {
              expect.push({ loc: d.loc, value: shown, c: d.c, opener: overlayOpener[a.overlay] });
            }
          }
          dirty.delete(container);
        }
        if (expect.length) {
          stats.persist += expect.length;
          await reload();
          logLines.push('      reload: check the edit persisted');
          // a row in a folded group is not drawn: look for rows and controls
          // with every group open (folded back afterwards)
          await S.withGroupsOpen(async () => { for (const e of expect) {
            if (e.rename) {
              const seen = await S.eval(n => ({ model: window.__fz.nameInModel(n),
                                                tree: window.__fz.nameInTree(n) }), e.rename);
              const f = renameFinding(e.rename, seen);
              if (f) { fail('persist', `${f.key}:${e.loc.sig}`, f.detail); }
              continue;
            }
            if (e.opener) {
              if (!await S.ensureCtx(e.opener)) { continue; }
              const d = await S.eval(l => window.__fz.resolve(l), e.opener);
              if (!d) { continue; }
              await S.click('[data-fz-target]');
              await S.settle();
            }
            if (!await S.ensureCtx(e.loc)) { continue; }   // context renamed / gone
            const shown = await S.eval(l => window.__fz.readValue(l), e.loc);
            if (shown === null) { continue; }              // control no longer offered
            if (!valuesMatch(e.value, shown, e.c)) {
              // redraw the tree (filter it and clear the filter, UI only): if
              // the value is right then, the reload drew stale state; if not,
              // the edit was lost
              await redrawTree();
              if (await S.ensureCtx(e.loc)) {
                const again = await S.eval(l => window.__fz.readValue(l), e.loc);
                if (again !== null && valuesMatch(e.value, again, e.c)) {
                  fail('persist', `stale-after-reload:${e.loc.sig}`,
                    `${ctxLabel(e.loc.ctx)} ${e.loc.sig} showed ${JSON.stringify(e.value)}`
                    + ` after the edit, ${JSON.stringify(shown)} right after a reload, and`
                    + ` ${JSON.stringify(again)} once the tree is redrawn`);
                  continue;
                }
              }
              fail('persist', `value:${e.loc.sig}`,
                `${ctxLabel(e.loc.ctx)} ${e.loc.sig} showed ${JSON.stringify(e.value)}`
                + ` after the edit, ${JSON.stringify(shown)} after a reload`);
            }
          } });
        }
      }
      if (wantStale) { await reload(); }
      // the overlay this click opened, so a later check can reopen it
      if (a.kind === 'click' && a.loc) {
        const ov = await S.eval(() => document.getElementById('renamelist') ? 'renamelist'
          : document.getElementById('masslist') ? 'masslist' : null);
        if (ov && a.overlay !== ov) { overlayOpener[ov] = a.loc; }
      }
      if (Date.now() - t0 > 60000) { logLines.push(`      slow step: ${Date.now() - t0} ms`); }
    }
  } catch (e) {
    // a check's own click (undo / redo, reopening an overlay) that hit a cover
    finding = e instanceof Finding ? e
      : e instanceof Covered ? new Finding('covered', coveredKey(e.cover), coveredDetail(e.cover))
      : new Finding('harness', `harness:${String(e.message).split('\n')[0].slice(0, 60)}`,
        `harness error: ${e.stack ?? e.message}`);
  }
  const result = { ok: !finding, finding, notes, stats, log: logLines, actions: executed, failCtx,
                   consoleLines: S.consoleLines, editor, session: S };
  if (finding && outDir) {
    await saveArtifacts(result, outDir).catch(e => console.error('artifacts:', e.message));
  }
  try { await S.page?.close(); } catch { /* closed */ }
  await editor.stop();
  return result;
}

async function saveArtifacts(res, dir) {
  fs.mkdirSync(dir, { recursive: true });
  const f = res.finding;
  fs.writeFileSync(path.join(dir, 'finding.txt'),
    `${f.oracle} ${f.key}\n\n${f.detail}\n`);
  fs.writeFileSync(path.join(dir, 'actions.json'), JSON.stringify(res.actions, null, 1));
  fs.writeFileSync(path.join(dir, 'action-log.txt'), res.log.join('\n') + '\n');
  fs.writeFileSync(path.join(dir, 'console.log'), res.consoleLines.join('\n') + '\n');
  if (res.failCtx?.before) {
    fs.writeFileSync(path.join(dir, 'config-before.txt'), snapText(res.failCtx.before));
  }
  fs.writeFileSync(path.join(dir, 'config-after.txt'), snapText(snapshotConfig(res.editor.dir)));
  fs.copyFileSync(res.editor.logPath, path.join(dir, 'server.log'));
  try {
    await res.session.page.screenshot({ path: path.join(dir, 'screenshot.png'), fullPage: true });
  } catch { /* page gone */ }
}

// ---- shrinking: ddmin over the executed actions -----------------------------------------
async function shrink({ browser, example, workRoot, oracle, actions, key, budget, say }) {
  let runs = 0;
  const fails = async cand => {
    if (runs >= budget) { return false; }
    runs += 1;
    const r = await runSequence({ browser, example, workRoot, oracle, outDir: null,
                                  plan: { actions: cand }, quiet: true });
    const same = !r.ok && r.finding.key === key;
    say(`    shrink run ${runs}: ${cand.length} actions -> ${same ? 'still fails' : 'passes / differs'}`);
    return same;
  };
  let cur = actions.slice();
  let n = 2;
  while (cur.length >= 2 && runs < budget) {
    const chunk = Math.ceil(cur.length / n);
    let reduced = false;
    for (let s = 0; s < cur.length; s += chunk) {
      const complement = [...cur.slice(0, s), ...cur.slice(s + chunk)];
      if (complement.length && await fails(complement)) {
        cur = complement;
        n = Math.max(n - 1, 2);
        reduced = true;
        break;
      }
    }
    if (!reduced) {
      if (n >= cur.length) { break; }
      n = Math.min(cur.length, n * 2);
    }
  }
  return { actions: cur, runs };
}

function writeRepro({ example, seed, finding, actions, original, reproducible }) {
  const dir = path.join(HERE, 'repros');
  fs.mkdirSync(dir, { recursive: true });
  const base = `${example.name}-${slug(finding.oracle + '-' + finding.key)}-s${seed}`;
  const json = path.join(dir, `${base}.json`);
  fs.writeFileSync(json, JSON.stringify({
    example: example.name, seed, oracle: finding.oracle, key: finding.key,
    detail: finding.detail.split('\n')[0], original_length: original,
    reproducible,
    steps: actions.map(describeAction), actions,
  }, null, 1) + '\n');
  const mjs = path.join(dir, `${base}.mjs`);
  fs.writeFileSync(mjs,
    `// Replays a sequence the UI fuzzer shrank (oracle: ${finding.oracle}).\n` +
    `// Exits 1 while the bug is there, 0 once it is fixed.\n` +
    `//   node tests/e2e/repros/${base}.mjs\n` +
    `import { replayFile } from '../fuzz.mjs';\n` +
    `process.exit(await replayFile(new URL('./${base}.json', import.meta.url)));\n`);
  return { json, mjs };
}

// ---- entry points -------------------------------------------------------------------------
function chromeArgs() {
  const extra = (process.env.CHROME_ARGS ?? '').split(',').map(s => s.trim()).filter(Boolean);
  return extra.length ? extra
    : ['--no-sandbox', '--enable-unsafe-swiftshader', '--use-gl=angle',
       '--use-angle=swiftshader'];
}
async function launch() {
  return puppeteer.launch({
    executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome',
    headless: 'new', args: ['--disable-gpu', ...chromeArgs()],
    protocolTimeout: 180000,
  });
}
// How long browser.close() gets before Chrome is killed.  On CI runners the
// close of a replay that had already printed PASS did not return for over
// 30 s, and a puppeteer wait still open inside it then rejected with an
// unhandled "Timed out after waiting 30000ms" that exited node with 1.  The
// verdict is settled before the teardown, so a teardown that hangs neither
// passes nor fails a run: it is bounded, and a kill is logged.
const CLOSE_TIMEOUT_MS = 10000;
async function closeBrowser(browser) {
  const proc = browser.process();
  let timer;
  const closed = await Promise.race([
    browser.close().then(() => true, e => {
      console.log(`teardown: browser.close() failed: ${e.message}`);
      return false;
    }),
    new Promise(resolve => { timer = setTimeout(() => resolve(false), CLOSE_TIMEOUT_MS); }),
  ]);
  clearTimeout(timer);
  if (!closed && proc && proc.exitCode === null && proc.signalCode === null) {
    console.log(`teardown: Chrome (pid ${proc.pid}) did not close within `
                + `${CLOSE_TIMEOUT_MS / 1000} s; killed it`);
    proc.kill('SIGKILL');
  }
}

export async function replayFile(url) {
  const spec = JSON.parse(fs.readFileSync(url instanceof URL ? url : String(url), 'utf8'));
  const example = allExamples().find(e => e.name === spec.example);
  if (!example) { throw new Error(`unknown example ${spec.example}`); }
  const workRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'sw2robot-fuzz-'));
  const oracle = startOracle();
  const browser = await launch();
  try {
    const r = await runSequence({ browser, example, workRoot, oracle,
      outDir: path.join(workRoot, 'out'), plan: { actions: spec.actions, strict: true } });
    if (r.ok) { console.log('PASS  the sequence no longer fails'); return 0; }
    console.log(`FAIL  ${r.finding.message}`);
    console.log(`      artifacts: ${path.join(workRoot, 'out')}`);
    return 1;
  } finally {
    await closeBrowser(browser);
    oracle.close();
  }
}

function parseArgs(argv) {
  const o = { seeds: 1, seed: 1, steps: 20, examples: null, smoke: false,
              out: null, replay: null, shrink: true, shrinkBudget: 40,
              timeBudget: Infinity, keepGoing: true };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i], v = () => argv[++i];
    if (a === '--seeds') { o.seeds = Number(v()); }
    else if (a === '--seed') { o.seed = Number(v()); }
    else if (a === '--steps') { o.steps = Number(v()); }
    else if (a === '--examples') { o.examples = v().split(','); }
    else if (a === '--smoke') { o.smoke = true; }
    else if (a === '--out') { o.out = v(); }
    else if (a === '--replay') { o.replay = v(); }
    else if (a === '--no-shrink') { o.shrink = false; }
    else if (a === '--shrink-budget') { o.shrinkBudget = Number(v()); }
    else if (a === '--time-budget') { o.timeBudget = Number(v()) * 1000; }
    else { throw new Error(`unknown argument ${a}`); }
  }
  return o;
}

// two tree rows that show the same short name (rows inside different CAD
// groups) must stay two targets: the fuzzer tells them apart by their link
export async function checkRowIdentity(browser) {
  const page = await browser.newPage();
  try {
    await page.evaluateOnNewDocument(pageInstrument, DENY, TRANSIENT, STACKED);
    await page.goto('about:blank');
    await page.setContent('<div id="joints">' +
      '<div class="joint root" data-link="base"><div class="row1"><span class="jname">base</span></div></div>' +
      ['arm_a__plate', 'arm_b__plate'].map(l =>
        `<div class="joint" data-link="${l}"><div class="row1"><span class="jname">plate</span>` +
        '<input type="checkbox" class="geo" checked></div></div>').join('') + '</div>');
    const res = await page.evaluate(() => {
      const geo = window.__fz.enumerate().filter(d => d.sig === 'input.geo[type=checkbox]');
      const second = geo.find(d => d.ctx.name === 'arm_b__plate');
      if (!second) { return { geo }; }
      window.__fz.resolve({ ctx: second.ctx, sig: second.sig, nth: second.nth });
      return { geo, hit: document.querySelector('[data-fz-target]')?.closest('.joint')?.dataset.link };
    });
    const names = res.geo.map(d => `${d.ctx.name}/${d.ctx.text}`).sort();
    assert.deepEqual(names, ['arm_a__plate/plate', 'arm_b__plate/plate']);
    assert.equal(res.hit, 'arm_b__plate');
  } finally {
    await page.close().catch(() => {});
  }
}

// the `covered` oracle on the axis widget: a knob behind another knob is out
// of reach for now (noted); a banner over a knob, or a knob over another
// control, is a finding.  A small page made up here.
export async function checkStackedCover(browser) {
  const page = await browser.newPage();
  try {
    await page.evaluateOnNewDocument(pageInstrument, DENY, TRANSIENT, STACKED);
    await page.goto('about:blank');
    const at = (x, y) => `position:absolute;left:${x}px;top:${y}px`;
    await page.setContent(
      '<svg id="navgizmo" style="position:absolute;left:0;top:0" width="200" height="200">' +
      '<g data-axis="-x" class="rear" role="button"><circle cx="40" cy="40" r="10"/></g>' +
      '<g data-axis="+x" role="button"><circle cx="40" cy="40" r="10"/></g>' +
      '<g data-axis="+y" role="button"><circle cx="120" cy="40" r="10"/></g>' +
      '<g data-axis="-y" class="rear" role="button"><circle cx="40" cy="120" r="10"/></g>' +
      '<g data-axis="+z" role="button"><circle cx="160" cy="160" r="10"/></g></svg>' +
      `<div id="banner" style="${at(110, 30)};width:20px;height:20px;z-index:5"></div>` +
      `<button id="plate" style="${at(30, 110)};width:20px;height:20px">plate</button>` +
      `<button id="arm" style="${at(150, 150)};width:20px;height:20px;z-index:-1">arm</button>`);
    const res = await page.evaluate(() => {
      const q = s => document.querySelector(s);
      const cover = (el, x, y) => window.__fz.coverAt(el, x, y);
      // the widget above the page, as in the editor
      q('#navgizmo').style.zIndex = '2';
      return {
        knob: cover(q('[data-axis="-x"]'), 40, 40),
        banner: cover(q('[data-axis="+y"]'), 120, 40),
        overButton: cover(q('#plate'), 40, 120),
        overButton2: cover(q('#arm'), 160, 160),
      };
    });
    assert.equal(res.knob?.transient, '#navgizmo [data-axis]', JSON.stringify(res.knob));
    assert.ok(res.banner && res.banner.transient === null, JSON.stringify(res.banner));
    assert.ok(res.overButton && res.overButton.transient === null, JSON.stringify(res.overButton));
    assert.ok(res.overButton2 && res.overButton2.transient === null, JSON.stringify(res.overButton2));
  } finally {
    await page.close().catch(() => {});
  }
}

// the rename check after a reload: a link in a folded group has no row, yet
// the robot has it; a name the robot lacks is still a lost rename.  A small
// page made up here: a tree with group "arm" folded over the row of "plate"
export async function checkRenameAfterReload(browser, workDir) {
  assert.equal(renameFinding('plate', { model: 'link', tree: true }), null);
  assert.equal(renameFinding('plate', { model: 'link', tree: false }).key, 'rename-not-in-tree');
  assert.equal(renameFinding('plate_joint', { model: 'joint', tree: false }), null);
  assert.equal(renameFinding('plate', { model: null, tree: true }).key, 'rename');
  assert.equal(renameFinding('plate', { model: null, tree: false }).key, 'rename');
  const S = makeSession({ browser, editor: { url: 'about:blank' }, workDir });
  const page = await browser.newPage();
  S.page = page;
  // the tab is the session's own (else its new-tab guard closes it)
  S.ownTabs = new Set(browser.targets().filter(t => t.type() === 'page'));
  try {
    await page.evaluateOnNewDocument(pageInstrument, DENY, TRANSIENT, STACKED);
    await page.goto('about:blank');
    await page.setContent('<div id="joints"></div><div id="viewer"></div>');
    await page.evaluate(() => {
      document.getElementById('viewer').robot = {
        links: { base: {}, arm: {}, plate: {} }, joints: { arm_joint: {}, plate_joint: {} } };
      let open = false;
      const draw = () => {
        const el = document.getElementById('joints');
        el.innerHTML = '<div class="joint root" data-link="base"><div class="row1">'
          + '<span class="jname">base</span></div></div>'
          + `<div class="cadgroup" data-group-key="arm" data-open="${open ? 1 : 0}">`
          + '<div class="row1"><span class="caret" style="cursor:pointer">></span>'
          + '<span class="gname">arm</span></div></div>'
          + (open ? '<div class="joint" data-link="plate"><div class="row1">'
                    + '<span class="jname">plate</span></div></div>' : '');
        el.querySelector('.caret').addEventListener('click', () => { open = !open; draw(); });
      };
      draw();
    });
    const seen = () => S.eval(n => ({ model: window.__fz.nameInModel(n),
                                      tree: window.__fz.nameInTree(n) }), 'plate');
    assert.deepEqual(await seen(), { model: 'link', tree: false });
    const inside = await S.withGroupsOpen(seen);
    assert.deepEqual(inside, { model: 'link', tree: true });
    assert.equal(renameFinding('plate', inside), null);
    // folded back as it was
    assert.deepEqual(await S.eval(() => window.__fz.foldedGroups()), ['arm']);
    // a rename the server dropped: the robot has no such name
    const lost = await S.withGroupsOpen(() => S.eval(n => ({
      model: window.__fz.nameInModel(n), tree: window.__fz.nameInTree(n) }), 'fz_plate'));
    assert.equal(renameFinding('fz_plate', lost).key, 'rename');
  } finally {
    await page.close().catch(() => {});
  }
}

async function main() {
  const o = parseArgs(process.argv.slice(2));
  if (o.replay) { process.exit(await replayFile(path.resolve(o.replay))); }
  const examples = allExamples();
  const pick = o.examples ? examples.filter(e => o.examples.includes(e.name)) : examples;
  const jobs = [];
  if (o.smoke) {
    for (const s of SMOKE) {
      jobs.push({ example: examples.find(e => e.name === s.example), seed: s.seed, steps: s.steps });
    }
  } else {
    for (let k = 0; k < o.seeds; k++) {
      for (const ex of pick) { jobs.push({ example: ex, seed: o.seed + k, steps: o.steps }); }
    }
  }
  // mkdtemp: two runs started in the same millisecond get folders of their own
  const out = o.out ? path.resolve(o.out)
    : fs.mkdtempSync(path.join(os.tmpdir(), 'sw2robot-fuzz-'));
  fs.mkdirSync(out, { recursive: true });
  const workRoot = path.join(out, 'work');
  fs.mkdirSync(workRoot, { recursive: true });
  const oracle = startOracle();
  const browser = await launch();
  const t0 = Date.now();
  const failures = [];
  const seenKeys = new Map();
  const notes = new Map();
  const totals = {};
  let ran = 0;
  try {
    if (o.smoke) {
      await checkRowIdentity(browser);
      console.log('row identity: rows with the same text are told apart');
      await checkStackedCover(browser);
      console.log('stacked cover: a knob behind another axis knob is noted, other covers fail');
      await checkRenameAfterReload(browser, workRoot);
      console.log('rename check: a row in a folded group is looked for with the groups open');
    }
    for (const job of jobs) {
      if (Date.now() - t0 > o.timeBudget) { console.log('time budget spent'); break; }
      const tag = `${job.example.name} seed ${job.seed}`;
      console.log(`== ${tag} (${job.steps} steps)`);
      const art = path.join(out, `${job.example.name}-s${job.seed}`);
      const t1 = Date.now();
      const r = await runSequence({ browser, example: job.example, workRoot, oracle,
                                    outDir: art, plan: { seed: job.seed, steps: job.steps } });
      ran += 1;
      for (const [k, v] of Object.entries(r.stats ?? {})) { totals[k] = (totals[k] ?? 0) + v; }
      for (const n of r.notes) {
        const nk = `${job.example.name}|${n.key}`;
        if (!notes.has(nk)) {
          notes.set(nk, { tag, oracle: n.oracle, key: n.key, detail: n.detail });
          console.log(`   NOTE ${tag}: [${n.oracle}] ${n.detail}`);
        }
      }
      if (r.ok) {
        console.log(`   PASS ${tag} in ${((Date.now() - t1) / 1000).toFixed(1)} s  ${JSON.stringify(r.stats)}`);
        continue;
      }
      console.log(`   FAIL ${tag}: ${r.finding.message.split('\n')[0]}`);
      console.log(`        artifacts: ${art}`);
      const k = `${job.example.name}|${r.finding.key}`;
      const entry = { tag, example: job.example.name, seed: job.seed, finding: r.finding,
                      artifacts: art, steps: r.actions.length };
      failures.push(entry);
      if (seenKeys.has(k)) {
        entry.dupOf = seenKeys.get(k);
        continue;
      }
      seenKeys.set(k, tag);
      if (o.shrink && !o.smoke) {
        // a failure that does not come back on a replay of the same actions
        // is timing-dependent: keep the whole sequence, do not shrink it
        const again = await runSequence({ browser, example: job.example, workRoot, oracle,
          outDir: null, plan: { actions: r.actions }, quiet: true });
        entry.reproducible = !again.ok && again.finding.key === r.finding.key;
        console.log(`   replay of the same actions: ${entry.reproducible ? 'fails again'
          : 'does not fail the same way (timing-dependent)'}`);
        let s = { actions: r.actions, runs: 0 };
        if (entry.reproducible) {
          console.log(`   shrinking ${r.actions.length} actions ...`);
          s = await shrink({ browser, example: job.example, workRoot, oracle,
            actions: r.actions, key: r.finding.key, budget: o.shrinkBudget,
            say: m => console.log(m) });
        }
        const files = writeRepro({ example: job.example, seed: job.seed, finding: r.finding,
                                   actions: s.actions, original: r.actions.length,
                                   reproducible: entry.reproducible });
        entry.minimal = s.actions.map(describeAction);
        entry.repro = files.json;
        console.log(`   minimal: ${s.actions.length} actions (${s.runs} runs) -> ${files.mjs}`);
        s.actions.forEach(x => console.log(`     - ${describeAction(x)}`));
      }
    }
  } finally {
    await closeBrowser(browser);
    oracle.close();
  }
  const summary = {
    ran, seconds: Math.round((Date.now() - t0) / 1000), checks: totals,
    failures: failures.map(f => ({ tag: f.tag, oracle: f.finding.oracle, key: f.finding.key,
      detail: f.finding.detail.split('\n')[0], artifacts: f.artifacts, repro: f.repro,
      minimal: f.minimal, reproducible: f.reproducible, dupOf: f.dupOf })),
    notes: [...notes.values()],
  };
  fs.writeFileSync(path.join(out, 'summary.json'), JSON.stringify(summary, null, 1));
  console.log(`\nchecks run: ${JSON.stringify(totals)}`);
  console.log(`${ran} sequence(s), ${failures.length} failing, ${summary.seconds} s; summary: ${path.join(out, 'summary.json')}`);
  process.exit(failures.length ? 1 : 0);
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  await main();
}
