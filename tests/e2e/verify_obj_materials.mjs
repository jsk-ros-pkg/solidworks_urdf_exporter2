// Usage: node verify_obj_materials.mjs <editor-url>
// Checks that OBJ visuals take their MTL colours, that a missing MTL is
// reported, and that MTL texture maps never reach another host.  Set
// SHOT_DIR to also save a screenshot there; without it nothing is written.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import puppeteer from 'puppeteer-core';

const base = process.argv[2];
const shotDir = process.env.SHOT_DIR;
if (shotDir) await mkdir(shotDir, { recursive: true });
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
// Each absolute texture map must be left out; the relative one loads beside the MTL.
const mtl = [
  'newmtl red', 'Kd 1 0 0', 'map_Kd https://textures.invalid/red.png',
  'newmtl blue', 'Kd 0 0 1', 'map_Kd local.png', 'bump -bm 1 //textures.invalid/bump.png',
  '',
].join('\n');
// A 1x1 white PNG.
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N'
  + '70a4AAAAAElFTkSuQmCC', 'base64');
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
  ['/obj-test/local.png', png],
]);

try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1500, height: 950 });
  const editorHost = new URL(base).host;
  const foreign = [];
  const requested = new Set();
  const warnings = [];
  page.on('console', message => {
    if (message.type() === 'warn') warnings.push(message.text());
  });
  await page.setRequestInterception(true);
  page.on('request', request => {
    const url = new URL(request.url());
    if (/^https?:$/.test(url.protocol) && url.host !== editorHost) {
      foreign.push(url.href);
      return request.abort();
    }
    const path = url.pathname;
    if (!path.startsWith('/obj-test/')) return request.continue();
    requested.add(path);
    if (!files.has(path)) return request.respond({ status: 404, body: 'Missing sidecar' });
    const contentType = path.endsWith('.png') ? 'image/png' : 'text/plain';
    return request.respond({ status: 200, contentType, body: files.get(path) });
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
  if (shotDir) await page.screenshot({ path: join(shotDir, 'obj-materials.png') });
  assert.deepEqual(colours.override, ['00ff00']);
  assert.equal(colours.missing.length, 1);
  assert.deepEqual(colours.palette, ['0000ff', 'ff0000']);
  assert.deepEqual(foreign, [], 'An MTL texture map must not reach another host');
  assert.ok(requested.has('/obj-test/local.png'), 'A relative MTL texture map must still load');
  const ignored = warnings.filter(text => text.startsWith('Ignoring an MTL texture map'));
  assert.equal(ignored.length, 2, warnings.join('\n'));
  assert.ok(ignored.every(text => text.includes('/obj-test/palette.mtl')), ignored.join('\n'));
  assert.ok(warnings.some(text => text.includes('Could not use the MTL /obj-test/missing.mtl')),
    warnings.join('\n'));
  const textured = await page.evaluate(() => {
    const viewer = document.querySelector('urdf-manipulator');
    const maps = [];
    viewer.robot.links.body.children.find(node => node.name === 'palette').traverse(node => {
      if (node.isMesh) maps.push(Boolean(node.material.map));
    });
    return maps.sort();
  });
  assert.deepEqual(textured, [false, true]);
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
  // the selection's glow: a share of its cyan highlight (SEL_GLOW in frames.js)
  assert.deepEqual(edited.selected, ['146189', '146189']);
  assert.deepEqual(edited.restored, colours.palette);
  assert.deepEqual(edited.recoloured, ['00ff00', '00ff00']);
  assert.deepEqual(edited.shared, colours.palette);
  assert.deepEqual(edited.reloaded, colours.palette);
  console.log('Verified MTL colours, URDF override, missing-MTL warning, local-only textures, '
    + 'selection, independent link colours and cache reload.');
} finally {
  await browser.close();
}
