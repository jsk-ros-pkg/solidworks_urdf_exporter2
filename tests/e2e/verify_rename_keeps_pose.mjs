// An edit that only changes names never moves a joint in the viewer: move the
// joints, then rename a joint and a link, reset one name, reset every name,
// undo and redo each, and after every reload compare the pose.
//   node verify_rename_keeps_pose.mjs
// Serves its own small URDF (base -> arm -> plate: joint names only), then a
// copy of the bundled fingertip CAD package (joint and link names), each on a
// free port; exits 1 when an edit moved a joint.
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { allExamples, startEditor, startOracle } from './fuzz.mjs';

const URDF = `<?xml version="1.0"?>
<robot name="armbot">
  <link name="base"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
  <link name="arm"><visual><geometry><box size="0.04 0.04 0.2"/></geometry></visual></link>
  <link name="plate"><visual><geometry><box size="0.08 0.08 0.01"/></geometry></visual></link>
  <joint name="arm_joint" type="revolute">
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
    <parent link="base"/><child link="arm"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="10" velocity="3"/>
  </joint>
  <joint name="plate_joint" type="revolute">
    <origin xyz="0 0 0.2" rpy="0 0 0"/>
    <parent link="arm"/><child link="plate"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" effort="10" velocity="3"/>
  </joint>
</robot>
`;

const work = fs.mkdtempSync(path.join(os.tmpdir(), 'sw2robot-renamepose-'));
const extra = (process.env.CHROME_ARGS ?? '').split(',').map(s => s.trim()).filter(Boolean);
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome',
  headless: 'new',
  args: ['--disable-gpu', ...(extra.length ? extra
    : ['--no-sandbox', '--enable-unsafe-swiftshader', '--use-gl=angle', '--use-angle=swiftshader'])],
});
let failed = 0;

// open the editor, move its movable joints, run `plan(edit)` and compare the
// pose after every step
async function session(editor, plan) {
  const page = await browser.newPage();
  await page.setViewport({ width: 1400, height: 900 });
  page.on('dialog', d => d.accept());
  page.on('pageerror', e => { console.log(`FAIL  page error: ${e.message}`); failed += 1; });
  try {
    await page.goto(editor.url, { waitUntil: 'networkidle2' });
    await page.waitForFunction(() => document.getElementById('viewer').robot?.visible,
                               { timeout: 60000 });
    // the movable joints in tree order (parent before child, siblings by
    // their child's place), with their child links: names change, places do not
    const state = () => page.evaluate(() => {
      const r = document.getElementById('viewer').robot;
      const out = [];
      const walk = link => {
        const js = Object.values(r.joints).filter(x => x.parent === link)
          .sort((a, b) => (a.urdfNode.outerHTML.replace(/name="[^"]*"/g, '')
            < b.urdfNode.outerHTML.replace(/name="[^"]*"/g, '') ? -1 : 1));
        for (const j of js) {
          const c = j.children.find(x => x.isURDFLink);
          if (j.jointType === 'revolute' || j.jointType === 'continuous' || j.jointType === 'prismatic') {
            out.push({ joint: j.name, child: c.name, value: j.jointValue[0] });
          }
          walk(c);
        }
      };
      walk(Object.values(r.links).find(l => !l.parent?.isURDFJoint));
      return out;
    });
    const settle = async names => {
      await page.waitForFunction(ns => {
        const r = document.getElementById('viewer').robot;
        return r && r.visible && ns.every(n => n in r.joints || n in r.links)
          && document.getElementById('loadbackdrop').style.display === 'none';
      }, { timeout: 60000 }, names);
      await new Promise(r => setTimeout(r, 800));
    };
    const s0 = await state();
    if (!s0.length) { throw new Error('the robot has no movable joint'); }
    // a pose away from zero, inside each joint's range
    const want = s0.map((_, i) => (i % 2 ? 0.4 : -0.7));
    await page.evaluate((js, vs) => {
      const v = document.getElementById('viewer');
      js.forEach((j, i) => v.setJointValue(j.joint, vs[i]));
    }, s0, want);
    const check = async (what, names) => {
      await settle(names);
      const s = await state();
      const ok = s.length === want.length && s.every((j, i) => Math.abs(j.value - want[i]) < 1e-6);
      console.log(`${ok ? 'ok   ' : 'FAIL '} ${what}: `
        + s.map(j => `${j.joint}=${j.value.toFixed(3)}`).join(' '));
      if (!ok) { failed += 1; }
    };
    const rename = async (kind, old, value) => {
      await page.click('#renamelistbtn');
      const sel = `#renamelist .rn-input[data-kind="${kind}"][data-old="${old}"]`;
      await page.waitForSelector(sel);
      await page.evaluate((q, v) => {
        const inp = document.querySelector(q);
        inp.value = v;
        inp.dispatchEvent(new Event('change'));
      }, sel, value);
    };
    const resetAll = async () => {
      await page.click('#renamelistbtn');
      await page.waitForSelector('#renamelist button');
      await page.evaluate(() => [...document.querySelectorAll('#renamelist button')]
        .find(x => x.textContent === window.t('rename.resetAllBtn')).click());
    };
    const hist = id => page.evaluate(i => window.sw2robot[i](), id);
    await check('moved', []);
    await plan({ s0, check, rename, resetAll, hist });
    const shot = path.join(work, `${editor.port}.png`);
    await page.screenshot({ path: shot });
    console.log(`screenshot: ${shot}`);
  } finally {
    await page.close();
  }
}

// a plain URDF: the editor renames its joints
const src = path.join(work, 'src');
fs.mkdirSync(path.join(src, 'urdf'), { recursive: true });
fs.writeFileSync(path.join(src, 'urdf', 'armbot.urdf'), URDF);
const oracle = startOracle();
try {
  const urdf = await startEditor({ name: 'armbot', src, cad: false }, work, oracle);
  try {
    await session(urdf, async ({ check, rename, resetAll, hist }) => {
      await rename('joint', 'arm_joint', 'shoulder');
      await check('rename joint', ['shoulder']);
      await rename('joint', 'plate_joint', 'wrist');
      await check('rename another joint', ['wrist']);
      await resetAll();
      await check('reset all names', ['arm_joint', 'plate_joint']);
      await hist('undo');
      await check('undo reset all', ['shoulder', 'wrist']);
      await hist('redo');
      await check('redo reset all', ['arm_joint', 'plate_joint']);
      await rename('joint', 'plate_joint', 'wrist');
      await check('rename again', ['wrist']);
      await rename('joint', 'wrist', '');
      await check('reset one name', ['plate_joint']);
      await hist('undo');
      await check('undo reset one name', ['wrist']);
      await hist('redo');
      await check('redo reset one name', ['plate_joint']);
    });
  } finally {
    await urdf.stop();
  }
  // a CAD package: joint and link names, changed together by a reset
  const cad = await startEditor(allExamples().find(e => e.name === 'fingertip'), work, oracle);
  try {
    await session(cad, async ({ s0, check, rename, resetAll, hist }) => {
      const { joint, child } = s0[0];
      await rename('joint', joint, 'shoulder');
      await check('rename joint', ['shoulder']);
      await rename('link', child, 'upper');
      await check('rename its child link', ['shoulder', 'upper']);
      await resetAll();
      await check('reset all names', [joint, child]);
      await hist('undo');
      await check('undo reset all', ['shoulder', 'upper']);
      await hist('redo');
      await check('redo reset all', [joint, child]);
      await rename('link', child, 'upper');
      await check('rename link again', ['upper']);
      await rename('link', 'upper', '');
      await check('reset the link name', [child]);
      await hist('undo');
      await check('undo the link reset', ['upper']);
      await hist('redo');
      await check('redo the link reset', [child]);
    });
  } finally {
    await cad.stop();
  }
} finally {
  await browser.close();
  oracle.close();
}
console.log(failed ? `FAIL  ${failed} edit(s) moved a joint` : 'PASS  name edits keep the pose');
process.exit(failed ? 1 : 0);
