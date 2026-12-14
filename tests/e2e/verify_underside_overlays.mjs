// Run on a built copy of examples/hook_robot with its checked-in joints YAML.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import puppeteer from 'puppeteer-core';

const [base = 'http://localhost:8090', shots] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH ?? '/usr/bin/chromium',
  args: ['--no-sandbox', ...(process.env.CHROME_ARGS ?? '').split(',').filter(Boolean)],
});
const failures = [];

try {
  if (shots) { await mkdir(shots, { recursive: true }); }
  const page = await browser.newPage();
  page.on('pageerror', error => failures.push(error.message));
  await page.setViewport({ width: 1500, height: 900, deviceScaleFactor: 1 });
  await page.goto(base + '?lang=en', { waitUntil: 'networkidle0', timeout: 60000 });
  await page.waitForFunction(() => {
    const viewer = document.getElementById('viewer');
    return viewer.robot?.links?.hook_1?.children.some(
      child => child.name === 'collision-primitives:hook_1');
  });

  // The checked-in capsules hug the hook, which the body hides in this view.
  // Add a box to the disposable package that intersects the underside view
  // but stays above the shadow receiver and inside the model's framing.
  await page.evaluate(async () => {
    const { robotBox } = await import('/camera-reroot.js');
    const { refreshCollisionConfig } = await import('/collision-edit.js');
    const { THREE } = await import('/three-setup.js');
    const viewer = document.getElementById('viewer');
    const link = viewer.robot.links.base_link;
    const bounds = robotBox();
    const size = bounds.getSize(new THREE.Vector3());
    const center = bounds.getCenter(new THREE.Vector3());
    center.y = bounds.min.y + size.y * 0.10;
    const response = await fetch('/api/set_collision', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        link: link.name,
        entry: {
          combine: 'add',
          primitives: [{
            name: 'underside_box',
            type: 'box',
            xyz: link.worldToLocal(center).toArray(),
            rpy: [0, 0, 0],
            size: [size.x * 0.8, size.z * 0.8, size.y * 0.10],
          }],
        },
      }),
    });
    const result = await response.json();
    if (!response.ok || !result.changed) {
      throw new Error(`Could not add underside box: ${JSON.stringify(result)}`);
    }
    await refreshCollisionConfig();
  });

  const click = selector => page.$eval(selector, element => element.click());
  await page.$eval('#navgizmo [data-axis="-z"]', tip => tip.focus());
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => {
    const { camera, controls } = document.getElementById('viewer');
    const direction = camera.position.clone().sub(controls.target).normalize();
    return direction.y < -0.9999;
  });

  // Read the real WebGL framebuffer in the same task as render(), before
  // Chromium discards it. Measure viewport pixels only, excluding DOM controls.
  const capture = () => page.evaluate(() => {
    const { renderer, scene, camera } = document.getElementById('viewer');
    renderer.render(scene, camera);
    return renderer.domElement.toDataURL();
  });
  const screenshot = async name => {
    if (!shots) { return; }
    await page.evaluate(() => {
      document.getElementById('viewer').redraw();
      return new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    });
    await page.screenshot({ path: `${shots}/${name}.png` });
  };
  const measure = async (name, before, after, minimum) => {
    const percentage = await page.evaluate(async (a, b) => {
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      const pixels = async url => {
        const image = new Image();
        image.src = url;
        await image.decode();
        canvas.width = image.width;
        canvas.height = image.height;
        ctx.drawImage(image, 0, 0);
        return ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      };
      const first = await pixels(a);
      const second = await pixels(b);
      if (first.length !== second.length) { throw new Error('Viewport size changed'); }
      let changed = 0;
      for (let i = 0; i < first.length; i += 4) {
        const delta = Math.max(
          Math.abs(first[i] - second[i]),
          Math.abs(first[i + 1] - second[i + 1]),
          Math.abs(first[i + 2] - second[i + 2]),
          Math.abs(first[i + 3] - second[i + 3]),
        );
        if (delta >= 8) {
          changed += 1;
        }
      }
      return 100 * changed / (first.length / 4);
    }, before, after);
    const result = `${name}: ${percentage.toFixed(2)}% (required > ${minimum}%)`;
    console.log(result);
    if (percentage <= minimum) { failures.push(result); }
  };

  const baseline = await capture();
  await click('#collprims');
  await measure('Collision primitives', baseline, await capture(), 5);
  await screenshot('primitives');
  await click('#collprims');

  await page.evaluate(async () => {
    const { showMirrorPlane } = await import('/mirror-plane.js');
    showMirrorPlane('xy');
  });
  await measure('XY mirror plane', baseline, await capture(), 5);
  await screenshot('mirror-plane');
  await page.evaluate(async () => (await import('/mirror-plane.js')).hideMirrorPlane());

  await click('#tf');
  await screenshot('tf-faded');
  await page.evaluate(async () => {
    const { viewState } = await import('/state.js');
    viewState.tfNodes.forEach(node => { node.visible = false; });
  });
  const faded = await capture();
  await page.$eval('#viewer', viewer => { viewer.robot.visible = false; });
  const empty = await capture();
  await page.$eval('#viewer', viewer => { viewer.robot.visible = true; });
  await measure('TF-faded model vs empty viewport (frame glyphs excluded)', empty, faded, 5);
  await measure('TF-faded model vs opaque model', baseline, faded, 5);
  await click('#tf');

  await page.select('#collmode', 'coacd');
  await click('#coacdgen');
  await page.waitForFunction(async () => {
    const { collisionState } = await import('/state.js');
    const status = await (await fetch('/api/collision/preview/status')).json();
    if (status.mode !== 'coacd' || status.running) { return false; }
    const robot = document.getElementById('viewer').robot;
    const links = Object.keys(status.parts ?? {});
    if (status.error) { throw new Error(status.error); }
    return collisionState.collPreviewFinalized && links.length > 0 && links.every(link =>
      robot.links[link]?.children.some(child => child.userData.sw2robotCollPreview));
  }, { polling: 500, timeout: 180000 });
  const coacd = await capture();
  await screenshot('coacd');
  await click('#collview');
  await measure('CoACD preview', await capture(), coacd, 5);

  assert.equal(failures.length, 0, failures.join('\n'));
} finally {
  await browser.close();
}
