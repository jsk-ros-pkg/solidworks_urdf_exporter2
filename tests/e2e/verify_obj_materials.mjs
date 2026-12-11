// Usage: node verify_obj_materials.mjs <editor-url> [screenshot-label]
// The label defaults to 'after'; SHOT_DIR overrides the system temp directory.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import puppeteer from 'puppeteer-core';

const base = process.argv[2];
const phase = process.argv[3] ?? 'after';
const shotDir = process.env.SHOT_DIR || tmpdir();
await mkdir(shotDir, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  headless: true,
  args: ['--no-sandbox', ...(process.env.CHROME_ARGS ?? '').split(',').filter(Boolean)],
});

const obj = [
  'mtllib palette.mtl',
  'v 0 0 0', 'v 0.1 0 0', 'v 0 0.1 0', 'v 0.1 0.1 0',
  'usemtl red', 'f 1 2 3', 'usemtl blue', 'f 2 4 3',
].join('\n');
const mtl = 'newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n';
const urdf = `<robot name="obj_palette">
  <material name="green"><color rgba="0 1 0 1"/></material>
  <link name="body">
    <visual name="palette"><geometry><mesh filename="palette.obj"/></geometry></visual>
    <visual name="override"><origin xyz="0.15 0 0"/>
      <geometry><mesh filename="palette.obj"/></geometry><material name="green"/>
    </visual>
    <visual name="missing"><origin xyz="0.30 0 0"/>
      <geometry><mesh filename="missing.obj"/></geometry>
    </visual>
  </link>
  <link name="shared">
    <visual name="shared-palette"><geometry><mesh filename="palette.obj"/></geometry></visual>
  </link>
  <joint name="shared-joint" type="fixed">
    <parent link="body"/><child link="shared"/><origin xyz="0 0.15 0"/>
  </joint>
</robot>`;
const files = new Map([
  ['/obj-test/robot.urdf', urdf],
  ['/obj-test/palette.obj', obj],
  ['/obj-test/palette.mtl', mtl],
  ['/obj-test/missing.obj', obj.replace('palette.mtl', 'missing.mtl')],
]);

try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1500, height: 950 });
  await page.setRequestInterception(true);
  page.on('request', request => {
    const path = new URL(request.url()).pathname;
    if (!path.startsWith('/obj-test/')) return request.continue();
    return files.has(path)
      ? request.respond({ status: 200, contentType: 'text/plain', body: files.get(path) })
      : request.respond({ status: 404, body: 'Missing sidecar' });
  });
  await page.goto(base + '?lang=en', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelector('urdf-manipulator')?.robot,
    { timeout: 60000 });
  const colours = await page.evaluate(async () => {
    const viewer = document.querySelector('urdf-manipulator');
    await new Promise(resolve => {
      viewer.addEventListener('geometry-loaded', resolve, { once: true });
      viewer.urdf = '/obj-test/robot.urdf';
    });
    const result = {};
    viewer.robot.traverse(node => {
      if (!node.isURDFVisual) return;
      const values = [];
      node.traverse(child => {
        if (!child.isMesh) return;
        for (const material of [child.material].flat()) {
          values.push(material.color.getHexString());
        }
      });
      result[node.name] = values.sort();
    });
    return result;
  });
  await page.evaluate(() => new Promise(resolve =>
    requestAnimationFrame(() => requestAnimationFrame(resolve))));
  await page.screenshot({ path: join(shotDir, `obj-materials-${phase}.png`) });
  assert.deepEqual(colours.override, ['00ff00']);
  assert.equal(colours.missing.length, 1);
  assert.deepEqual(colours.palette, ['0000ff', 'ff0000']);
  const edited = await page.evaluate(async () => {
    const viewer = document.querySelector('urdf-manipulator');
    const { _tintLink } = await import('/frames.js');
    const { applyLinkColor, resetLinkColor } = await import('/link-look.js');
    const palette = (linkName = 'body', visualName = 'palette', property = 'color') => {
      const values = [];
      const visual = viewer.robot.links[linkName].children.find(node => node.name === visualName);
      visual.traverse(node => {
        if (!node.isMesh) return;
        values.push(...[node.material].flat().map(material => material[property].getHexString()));
      });
      return values.sort();
    };
    _tintLink('body', 'sel');
    const selected = palette('body', 'palette', 'emissive');
    _tintLink('body', null);
    const restored = palette();
    applyLinkColor('body', '#00ff00');
    const recoloured = palette();
    const shared = palette('shared', 'shared-palette');
    resetLinkColor('body');
    await new Promise(resolve => {
      viewer.addEventListener('geometry-loaded', resolve, { once: true });
      viewer.urdf = '/obj-test/robot.urdf?reload=1';
    });
    return { selected, restored, recoloured, shared, reloaded: palette() };
  });
  assert.deepEqual(edited.selected, ['0e5d80', '0e5d80']);
  assert.deepEqual(edited.restored, colours.palette);
  assert.deepEqual(edited.recoloured, ['00ff00', '00ff00']);
  assert.deepEqual(edited.shared, colours.palette);
  assert.deepEqual(edited.reloaded, colours.palette);
  console.log('Verified MTL colours, URDF override, fallback, selection, independent link colours and cache reload.');
} finally {
  await browser.close();
}
