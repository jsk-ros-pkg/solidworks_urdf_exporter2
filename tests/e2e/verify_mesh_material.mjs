/* URDF colours on visuals whose mesh loads as a Group (3DXML and glTF).
 * Stage the fixture package first; its wheel comes from
 * tests/fixtures/ros_examples/4_WHEELER and is converted to glb there:
 *   python tests/e2e/fixtures/mesh_material/stage.py /tmp/mesh_material
 *   python -m sw2robot.editor.webserver /tmp/mesh_material --port 8097 --no-browser
 * then, from tests/e2e with CHROME_PATH (and CHROME_ARGS) set:
 *   node verify_mesh_material.mjs http://localhost:8097 [screenshot.png]
 */
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const [base = 'http://localhost:8090', screenshot] = process.argv.slice(2);
if (!process.env.CHROME_PATH) {
  throw new Error('Set CHROME_PATH to the Chrome or Chromium executable before running this test.');
}
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '--no-sandbox').split(','),
});

try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1500, height: 900 });
  await page.goto(base + '?lang=en', { waitUntil: 'networkidle2', timeout: 60000 });
  await page.waitForFunction(() => {
    const viewer = document.getElementById('viewer');
    return ['embedded', 'overridden', 'gltf_overridden'].every(name => {
      let found = false;
      viewer.robot?.links[name]?.children.find(node => node.isURDFVisual)?.traverse(node => { found ||= node.isMesh; });
      return found;
    }) && document.getElementById('loadbackdrop').style.display === 'none';
  }, { timeout: 45000 });

  const { embedded, overridden, gltfOverridden } = await page.evaluate(async () => {
    const viewer = document.getElementById('viewer');
    const { GLTFLoader } = await import('/capture-progress.js')
      .then(() => import('/three-setup.js'));
    const source = await new GLTFLoader().loadAsync('/pkg/meshes/wheel.3dxml?glb=1');
    const read = object => {
      const materials = [];
      object.traverse(node => {
        if (!node.isMesh) return;
        for (const material of [node.material].flat()) {
          materials.push({
            rgb: material.color.toArray().map(v => Math.round(v * 10000) / 10000),
            opacity: material.opacity,
            transparent: material.transparent,
            vertexColors: material.vertexColors,
          });
        }
      });
      return materials;
    };
    if (/trimesh/i.test(source.asset?.generator ?? '')) {
      const decoded = new Set();
      source.scene.traverse(node => {
        for (const material of [node.material].flat()) {
          if (!material?.color || decoded.has(material)) continue;
          decoded.add(material);
          material.color.convertSRGBToLinear();
        }
      });
    }
    return {
      embedded: [read(viewer.robot.links.embedded.children.find(node => node.isURDFVisual)), read(source.scene)],
      overridden: read(viewer.robot.links.overridden.children.find(node => node.isURDFVisual)),
      gltfOverridden: read(viewer.robot.links.gltf_overridden.children.find(node => node.isURDFVisual)),
    };
  });

  const png = await page.screenshot({ path: screenshot });
  assert.ok(embedded[0].length, 'embedded visual has rendered meshes');
  assert.deepEqual(...embedded, 'visual without a URDF colour preserves the embedded material');
  assert.equal(overridden.length, embedded[0].length, 'override preserves the mesh count');
  for (const material of overridden) {
    assert.deepEqual(material,
      { rgb: [0, 0, 1], opacity: 0.75, transparent: true, vertexColors: false },
      '3DXML visual must use the named URDF RGBA colour');
  }
  assert.ok(gltfOverridden.length, 'glb visual has rendered meshes');
  for (const material of gltfOverridden) {
    assert.deepEqual(material,
      { rgb: [0, 0, 1], opacity: 0.75, transparent: true, vertexColors: false },
      'glb visual must use the named URDF RGBA colour');
  }
  const bluePixels = await page.evaluate(async bytes => {
    const image = await createImageBitmap(new Blob([new Uint8Array(bytes)], { type: 'image/png' }));
    const canvas = new OffscreenCanvas(image.width, image.height);
    const context = canvas.getContext('2d');
    context.drawImage(image, 0, 0);
    // The fixed fixture view places the overridden wheel in the lower left,
    // outside the origin axes and the controls.
    const { data } = context.getImageData(200, 470, 270, 280);
    let count = 0;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i + 2] > Math.max(data[i], data[i + 1]) + 90) count++;
    }
    return count;
  }, Array.from(png));
  assert.ok(bluePixels > 1000, 'the overridden wheel renders blue in the viewport');
  console.log('PASS: embedded 3DXML appearance preserved and named URDF RGBA applied to 3DXML and glb');
} finally {
  await browser.close();
}
