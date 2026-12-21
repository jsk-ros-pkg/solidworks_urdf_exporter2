// Browser E2E for the collision preview overlay: the parts appear without the
// camera having to move, and stay on the robot after a reload.
// Run (use a disposable built examples/fingertip copy): node verify_collision_preview.mjs [url] [screenshot]
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:8092';
const SHOT = process.argv[3] ?? null;
const CHROME = process.env.CHROME_PATH;
if (!CHROME) throw Error('Set CHROME_PATH to a Chrome or Chromium executable');
const EXTRA_ARGS = (process.env.CHROME_ARGS ?? '')
  .split(',').map(s => s.trim()).filter(Boolean);
const sleep = ms => new Promise(r => setTimeout(r, ms));
let fails = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  -- ' + detail : ''}`);
  if (!ok) { fails += 1; }
};

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new', args: ['--no-sandbox', ...EXTRA_ARGS] });
try {
  const page = await browser.newPage();
  const drops = [];
  page.on('console', msg => {
    if (msg.text().startsWith('Collision preview dropped:')) drops.push(msg.text());
  });
  await page.setViewport({ width: 1500, height: 900 });
  await page.goto(BASE + '?lang=en', { waitUntil: 'networkidle2', timeout: 60000 });
  await page.waitForSelector('.joint .jname', { timeout: 30000 });
  await sleep(3000);
  const overlays = () => page.evaluate(() => {
    let attached = 0;
    document.getElementById('viewer').robot?.traverse(o => {
      if (o.userData?.sw2robotCollPreview) { attached += 1; }
    });
    return attached;
  });
  // The viewer renders only on demand, so the frame on screen is the last one
  // it rendered.  Keep a copy of every frame's pixels, read straight after the
  // render: a page screenshot is not compared, because Chrome's compositor
  // can present an unchanged canvas over the CSS background one level apart
  // in some rows (seen on loaded runners, also where the canvas is empty).
  const recordFrames = on => page.evaluate(on => {
    const renderer = document.getElementById('viewer').renderer;
    if (!on) {
      renderer.render = window.__collPreviewFrame.render;
      delete window.__collPreviewFrame;
      return;
    }
    const gl = renderer.getContext();
    const render = renderer.render;
    window.__collPreviewFrame = { n: 0, pixels: null, render };
    renderer.render = (...args) => {
      render.apply(renderer, args);
      if (renderer.getRenderTarget() !== null) { return; }
      const frame = window.__collPreviewFrame;
      frame.pixels = new Uint8Array(gl.drawingBufferWidth * gl.drawingBufferHeight * 4);
      gl.readPixels(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight,
                    gl.RGBA, gl.UNSIGNED_BYTE, frame.pixels);
      frame.n += 1;
    };
  }, on);
  // Render the unchanged scene once more and count the pixels that differ
  // from the frame that was on screen.
  const rerenderDiff = () => page.evaluate(async () => {
    const frame = window.__collPreviewFrame;
    const shown = frame.pixels, n = frame.n;
    document.getElementById('viewer').redraw();
    while (frame.n === n) { await new Promise(r => requestAnimationFrame(r)); }
    if (!shown || shown.length !== frame.pixels.length) { return -1; }
    let differ = 0;
    for (let i = 0; i < shown.length; i += 4) {
      if (shown[i] !== frame.pixels[i] || shown[i + 1] !== frame.pixels[i + 1] ||
          shown[i + 2] !== frame.pixels[i + 2] || shown[i + 3] !== frame.pixels[i + 3]) {
        differ += 1;
      }
    }
    return differ;
  });

  const generate = async expected => {
    await page.select('#collmode', 'hull');
    await page.evaluate(() => document.getElementById('coacdgen').click());
    await page.waitForFunction(n => {
      // A live root edit may require a keepPose reload before generation.
      const links = document.getElementById('viewer').robot?.links;
      return !!links && !document.getElementById('coacdgen').disabled &&
        Object.values(links).filter(l => l.children.some(c => c.userData.sw2robotCollPreview)).length === n;
    }, { timeout: 45000 }, expected);
    await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
  };
  await recordFrames(true);
  await generate(3);
  const loaded = await overlays();
  check('overlay parts are attached', loaded > 0, `${loaded}`);
  const differ = await rerenderDiff();
  await recordFrames(false);
  check('overlay is on screen without moving the camera', differ === 0,
        differ ? `${differ < 0 ? 'no frame' : differ + ' pixels'} differ after a redraw` : '');

  const reload = async (action = 'reload') => {
    await page.evaluate(async action => {
      const { loadRobot } = await import('./load.js');
      const { packageState } = await import('./state.js');
      const { rows } = await import('./joint-rows.js');
      const viewer = document.getElementById('viewer');
      const ready = new Promise(resolve => viewer.addEventListener('geometry-loaded',
        () => requestAnimationFrame(() => resolve()), { once: true }));
      if (action === 'root') {
        const back = [...rows.values()].find(r => r.child === 'fingertip_back_1');
        back.row.querySelector('.mkroot').click();
      } else if (action === 'merge') {
        document.getElementById('mergeview').click();
      } else {
        loadRobot(packageState.currentInfo, { keepPose: true });
      }
      await ready;
    }, action);
  };
  const post = async (route, body) => {
    const res = await fetch(BASE + '/api/' + route, {
      method: 'POST', headers: { 'Connection': 'close', 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const data = await res.json();
    if (!res.ok || data.error || data.missed?.length) throw Error(route + JSON.stringify(data));
  };
  const parts = async () => Object.keys((await (await fetch(
    BASE + '/api/collision/preview/status')).json()).parts).length;
  await post('set_color', { link: 'fingertip_back_1', color: '#abcdef' });
  await reload();
  check('color edit keeps server parts', await parts() === 3);
  await post('undo');
  const kept = await overlays();
  check('overlay parts stay on the reloaded robot', kept === loaded, `${kept} of ${loaded}`);
  const offsets = label => page.evaluate(async label => {
    const { THREE } = await import('./three-setup.js');
    const robot = document.getElementById('viewer').robot;
    robot.updateMatrixWorld(true);
    const result = {};
    for (const [name, link] of Object.entries(robot.links)) {
      const preview = link.children.find(c => c.userData.sw2robotCollPreview);
      const visuals = link.children.filter(c => c.isURDFVisual || c.urdfNode?.localName === 'visual');
      if (!preview || !visuals.length) continue;
      const box = new THREE.Box3();
      for (const v of visuals) box.expandByObject(v, true);
      const hull = new THREE.Box3().setFromObject(preview, true);
      if (box.isEmpty() || hull.isEmpty()) throw Error('Empty geometry: ' + name);
      result[name] = box.getCenter(new THREE.Vector3()).distanceTo(
        hull.getCenter(new THREE.Vector3())) * 1000;
    }
    return { label, mm: result };
  }, label).then(result => { console.log(JSON.stringify(result)); return result.mm; });
  check('no false drop notices on color edit', !drops.length);
  const initial = await offsets('before');
  check('fingertip visuals aligned', Object.keys(initial).length === 3 &&
    Object.values(initial).every(d => d < 1.5));
  const aligned = async (label, count) => {
    const mm = await offsets(label);
    check(label, Object.keys(mm).length === count && Object.values(mm).every(d => d < 1.5));
  };
  await reload('merge');
  await aligned('merge hides changed and folded links', 1);
  await reload('merge');
  await aligned('unmerge restores all groups', 3);

  for (const [label, route, body, count, retained] of [
    ['Make root', 'set_base', null, 3, 0],
    ['root pose', 'set_root_pose', { absolute: { xyz: [0.02, 0, 0] } }, 3, 2],
    ['face pick', 'set_root_pose', { xyz: [0, 0.02, 0], zdir: [0, 1, 0] }, 3, 2],
    ['mirror', 'set_mirror_limb', { link: 'fingertip_back_1', prefix: 'other_', plane: 'yz' }, 4, 3],
    ['joint type', 'set_types', { changes: [{ child: 'fingertip_back_1', type: 'fixed' }] }, 3, 2],
  ]) {
    await generate(3);
    if (body) await post(route, body);
    else await reload('root');
    try {
      if (body) await reload();
      await aligned(label + ' retained', retained);
      check(label + ' invalidates server parts', await parts() === 0);
      await generate(count);
      await aligned(label + ' refreshed', count);
      if (SHOT && !body) await page.screenshot({ path: SHOT });
    } finally {
      await post('undo');
      await reload();
    }
  }

  // Numeric/rotation edits move the robot in place. Generate immediately,
  // before any unrelated reload could refresh the link's urdfNode.
  const rotated = page.waitForResponse(r => r.url().endsWith('/api/set_root_pose') && r.ok());
  await page.hover('#rootbox .rot');
  await page.click('#rootbox .rot');
  await rotated;
  await generate(3);
  await aligned('generate directly after root rotation', 3);
  await post('undo');
  await reload();
  await generate(3);
  const notes = drops.length;
  const remaining = await page.evaluate(async () => {
    const { collPreviewReattach } = await import('./coacd-preview.js');
    const links = document.getElementById('viewer').robot.links;
    links.base_link.urdfNode.querySelector('collision mesh').remove();
    links.fingertip_back_1.urdfNode.querySelector('collision mesh').setAttribute('filename', 'other.glb');
    links.renamed = links.fingertip_front_2;
    delete links.fingertip_front_2;
    collPreviewReattach();
    return Object.entries(links).filter(([, l]) =>
      l.children.some(c => c.userData.sw2robotCollPreview)).map(([name]) => name);
  });
  check('one console note per discarded group', drops.length === notes + 3);
  for (const name of ['base_link', 'fingertip_back_1', 'renamed']) {
    check('missing mesh / replaced mesh / renamed link: ' + name, !remaining.includes(name));
  }
  await page.evaluate(async () => {
    const preview = await import('./coacd-preview.js');
    preview.collPreviewClearOverlay();
    preview.collPreviewReattach();
  });
  check('empty preview stays empty', await overlays() === 0);
} finally {
  await browser.close();
}
process.exit(fails ? 1 : 0);
