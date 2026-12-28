// The viewer keeps loaded meshes in memory so an edit reload is instant.  The
// mesh path (/pkg/meshes/<file>) is the same in every package and across
// extracts, so a mesh must be reused only while it is still the same file:
//   1. open examples/hook_robot, then examples/quadruped in the same page:
//      body_1.3dxml (a name both packages use) has the quadruped's size, the
//      same as in a new page;
//   2. rewrite that file on disk and open the package again: the new shape;
//   3. a keepPose reload (what a joint edit runs) asks for no mesh again;
//   4. a colour set on one of the four shins (one mesh file) stays on that
//      shin through an edit reload: each placed copy has its own materials.
// The script builds both examples into a temp dir and serves them on a port
// of its own, so the package the other scripts use stays open there.
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const python = process.env.E2E_PYTHON ?? 'python';
const port = Number(process.env.E2E_MESH_IDENTITY_PORT ?? 8095);
const base = `http://localhost:${port}`;
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'sw2robot-mesh-identity-'));

for (const name of ['hook_robot', 'quadruped']) {
  fs.cpSync(path.join(repo, 'examples', name), path.join(tmp, name), { recursive: true });
  execFileSync(python, ['-m', 'sw2robot.exporter.build', path.join(tmp, name),
    '--config', path.join(tmp, name, `${name}.joints.yaml`)], { cwd: repo, stdio: 'inherit' });
}
// another server on the port would answer for ours with other files
try {
  await fetch(base + '/api/info');
  throw new Error(`port ${port} is in use; set E2E_MESH_IDENTITY_PORT`);
} catch (error) {
  if (error.message.startsWith('port ')) throw error;
}
const server = spawn(python, ['-m', 'sw2robot.editor.webserver', path.join(tmp, 'hook_robot'),
  '--port', String(port), '--no-browser', '--root', tmp], { cwd: repo, stdio: 'inherit' });
for (let i = 0; ; i++) {
  if (server.exitCode !== null) throw new Error('server exited');
  try { if ((await fetch(base + '/api/info')).ok) break; } catch { /* not up yet */ }
  if (i > 120) throw new Error('server did not come up');
  await new Promise(r => setTimeout(r, 500));
}

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});

async function openPage() {
  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 800 });
  page.on('pageerror', e => console.error('pageerror', e.message));
  await page.goto(base + '/?lang=en', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => document.querySelector('#log')?.textContent.includes('camera fitted'),
    { timeout: 60000 });
  await page.waitForFunction(() => document.getElementById('viewer').robot, { timeout: 60000 });
  return page;
}

// size (mm, sorted) of the visual whose mesh is meshes/<file>
function meshSize(page, file) {
  return page.evaluate(async file => {
    const { THREE } = await import('/three-setup.js');
    const robot = document.getElementById('viewer').robot;
    robot.updateMatrixWorld(true);
    const box = new THREE.Box3();
    robot.traverse(node => {
      const mesh = node.urdfNode?.querySelector?.('mesh');
      if (node.urdfNode?.localName === 'visual' && mesh?.getAttribute('filename').endsWith(file)) {
        box.expandByObject(node);
      }
    });
    if (box.isEmpty()) return null;
    const s = box.getSize(new THREE.Vector3());
    return [s.x, s.y, s.z].map(v => Math.round(v * 1000)).sort((a, b) => a - b);
  }, file);
}

// run a load in the page and wait for its geometry-loaded
function loadIn(page, how, arg) {
  return page.evaluate(async (how, arg) => {
    const viewer = document.getElementById('viewer');
    const loaded = new Promise(resolve =>
      viewer.addEventListener('geometry-loaded', resolve, { once: true }));
    if (how === 'open') {
      const { openServerPath } = await import('/export-box.js');
      await openServerPath(arg);
    } else {
      const { loadRobot } = await import('/load.js');
      const { packageState } = await import('/state.js');
      loadRobot(packageState.currentInfo, { keepPose: true });
    }
    await loaded;
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  }, how, arg);
}

const failures = [];
async function check(label, fn) {
  try { await fn(); console.log('PASS', label); }
  catch (error) { failures.push(label); console.error('FAIL', label, error.message); }
}

try {
  const page = await openPage();
  const hookBody = await meshSize(page, 'body_1.3dxml');
  await loadIn(page, 'open', path.join(tmp, 'quadruped'));
  const after = await meshSize(page, 'body_1.3dxml');
  const fresh = await openPage();
  const freshBody = await meshSize(fresh, 'body_1.3dxml');
  await fresh.close();
  console.log('hook_robot body', hookBody, 'quadruped body after it', after, 'in a new page', freshBody);
  await check('another package shows its own mesh of the same file name', () => {
    assert.notDeepEqual(hookBody, freshBody, 'the two examples must differ for this test');
    assert.deepEqual(after, freshBody);
  });

  // a joint edit reload: the meshes come from memory, none is fetched again
  const meshRequests = [];
  page.on('request', r => { if (new URL(r.url()).pathname.startsWith('/pkg/meshes/')) meshRequests.push(r.url()); });
  await loadIn(page, 'reload');
  await check('an edit reload fetches no mesh', () => {
    assert.deepEqual(meshRequests, []);
    assert.deepEqual(after, freshBody);
  });

  // the four shins are one file; after the reload above all come from memory
  const shinColors = () => page.evaluate(() => {
    const robot = document.getElementById('viewer').robot;
    const out = {};
    for (const name of ['front_left_shin', 'front_right_shin', 'rear_left_shin', 'rear_right_shin']) {
      const colors = [];
      robot.links[name].children.find(node => node.isURDFVisual).traverse(node => {
        if (node.isMesh && !node.userData.sw2robotMarker) {
          for (const m of [node.material].flat()) colors.push(m.color.getHexString());
        }
      });
      out[name] = colors;
    }
    return out;
  });
  const cadShins = await shinColors();
  await page.evaluate(async () => {
    const { setLinkColor } = await import('/link-look.js');
    await setLinkColor('front_left_shin', '#3366cc');
  });
  const paintedShins = await shinColors();
  await loadIn(page, 'reload');
  const reloadedShins = await shinColors();
  console.log('shin colours: CAD', cadShins, 'painted', paintedShins, 'after a reload', reloadedShins);
  await check('a colour on one copy of a mesh stays on that copy', () => {
    for (const shins of [paintedShins, reloadedShins]) {
      assert.ok(shins.front_left_shin.length > 0);
      assert.ok(shins.front_left_shin.every(c => c === '3366cc'));
      for (const other of ['front_right_shin', 'rear_left_shin', 'rear_right_shin']) {
        assert.deepEqual(shins[other], cadShins[other], other);
      }
    }
  });

  // the file changes on disk (a new extract): opening the package again shows it
  const target = path.join(tmp, 'quadruped', 'meshes', 'body_1.3dxml');
  fs.copyFileSync(path.join(tmp, 'quadruped', 'meshes', 'thigh_1.3dxml'), target);
  const later = new Date(Date.now() + 5000);
  fs.utimesSync(target, later, later);
  await loadIn(page, 'open', path.join(tmp, 'quadruped'));
  const changed = await meshSize(page, 'body_1.3dxml');
  const reopened = await openPage();
  const freshChanged = await meshSize(reopened, 'body_1.3dxml');
  await reopened.close();
  console.log('quadruped body after the file changed', changed, 'in a new page', freshChanged);
  await check('a mesh file changed on disk shows its new shape', () => {
    assert.notDeepEqual(freshChanged, freshBody, 'the rewritten file must differ for this test');
    assert.deepEqual(changed, freshChanged);
  });
  await page.screenshot({ path: path.join(os.tmpdir(), 'verify_mesh_identity.png') });
} finally {
  await browser.close();
  const exited = new Promise(resolve => server.once('exit', resolve));
  server.kill();
  await exited;
  fs.rmSync(tmp, { recursive: true, force: true });
}

if (failures.length) {
  console.error(`${failures.length} failure(s): ${failures.join('; ')}`);
  process.exit(1);
}
console.log('mesh identity: all checks passed');
