// Run against a disposable built copy of examples/fingertip.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import puppeteer from 'puppeteer-core';

const [base = 'http://localhost:8090', screenshots] = process.argv.slice(2);
const name = 'fingertip_front_2__fingertip_back_1';
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});
try {
  const page = await browser.newPage();
  await page.setViewport({width: 1440, height: 900});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base + '/?lang=en', {waitUntil: 'domcontentloaded'});
  await page.waitForFunction(async name => {
    const {rows} = await import('./joint-rows.js');
    const {collisionState} = await import('./state.js');
    return rows.has(name) && collisionState.colReady;
  }, {timeout: 60000}, name);
  await page.evaluate(async name => {
    const {rows} = await import('./joint-rows.js');
    const {selectLink} = await import('./link-info.js');
    selectLink(rows.get(name).child);
  }, name);

  // Hold a scalar pose request across the model reload. The old result must
  // be discarded and must release the single in-flight request slot.
  let heldRequest;
  let newerRequests = 0;
  await page.setRequestInterception(true);
  page.on('request', request => {
    if (request.url().endsWith('/api/collision')) {
      if (!heldRequest) {
        heldRequest = request;
        return;
      }
      newerRequests++;
    }
    void request.continue();
  });
  const held = page.waitForRequest(request => request === heldRequest);
  await page.evaluate(async name => {
    const {viewer} = await import('./dom.js');
    viewer.setJointValue(name, 0.12);
  }, name);
  await held;

  for (const [type, values] of [
    ['planar', [0.01, 0.02, 0.4]],
    ['floating', [0.01, 0.02, 0.03, 0.2, -0.3, 0.4]],
  ]) {
    await page.select('.jp-type', type);
    await page.waitForFunction(async (name, type, count) => {
      const {viewer} = await import('./dom.js');
      return viewer.robot?.joints[name]?.jointType === type &&
        document.querySelectorAll('.jpanel .jp-dof').length === count;
    }, {}, name, type, values.length);

    const pose = await page.evaluate(async (name, type, values) => {
      const {viewer} = await import('./dom.js');
      const {THREE} = await import('./three-setup.js');
      const joint = viewer.robot.joints[name];
      const origin = joint.position.clone();
      const rotation = joint.quaternion.clone();

      const inputs = Array.from(document.querySelectorAll('.jpanel .jp-dof'));
      inputs.forEach((input, i) => {
        input.value = values[i];
        input.dispatchEvent(new Event('change'));
      });

      const planar = type === 'planar';
      const offset = planar ? [values[0], 0, -values[1]] : values.slice(0, 3);
      const expectedPosition = new THREE.Vector3(...offset)
        .applyQuaternion(rotation).add(origin);
      const about = (x, y, z, angle) => new THREE.Quaternion()
        .setFromAxisAngle(new THREE.Vector3(x, y, z), angle);
      // scikit-robot's FloatingJoint: turns about the moved x, y, z axes
      const expectedRotation = rotation.multiply(planar
        ? about(0, 1, 0, values[2])
        : about(1, 0, 0, values[3]).multiply(about(0, 1, 0, values[4]))
          .multiply(about(0, 0, 1, values[5])));
      return {
        axis: joint.axis.toArray(),
        positionError: joint.position.distanceTo(expectedPosition),
        rotationError: 1 - Math.abs(joint.quaternion.dot(expectedRotation)),
      };
    }, name, type, values);
    if (type === 'planar') assert.deepEqual(pose.axis, [0, 1, 0]);
    assert.ok(pose.positionError < 1e-9, JSON.stringify(pose));
    assert.ok(Math.abs(pose.rotationError) < 1e-12, JSON.stringify(pose));

    // Node's fetch bypasses the page's request interception
    const init = await (await fetch(base + '/api/collision/init')).json();
    if (init.unsupported_joints?.length) {
      // a scikit-robot that loads the joint as fixed: no preview, said so
      await page.waitForFunction(() => {
        const status = document.querySelector('#colstat');
        return status.getClientRects().length > 0 &&
          status.textContent.includes('Collision preview unavailable');
      }, {timeout: 5000});
      console.log(`${type}: scikit-robot loads it as fixed; preview unavailable`);
    } else {
      // the collided pose of the child link must be the one shown
      const tip = await page.evaluate(async name => {
        const {viewer} = await import('./dom.js');
        const {THREE} = await import('./three-setup.js');
        const joint = viewer.robot.joints[name];
        const child = joint.children.find(c => c.isURDFLink);
        viewer.robot.updateMatrixWorld(true);
        const m = new THREE.Matrix4().copy(viewer.robot.matrixWorld).invert()
          .multiply(child.matrixWorld);
        return {child: child.name, values: joint.jointValue.slice(),
                matrix: m.toArray()};
      }, name);
      let served;
      for (const deadline = Date.now() + 60000; !served;) {
        const r = await (await fetch(base + '/api/collision', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({angles: {[name]: tip.values},
                                link_poses: [tip.child]}),
        })).json();
        if (r.ready) served = r.link_poses[tip.child];
        else assert.ok(Date.now() < deadline, JSON.stringify(r));
        if (!served) await new Promise(resolve => setTimeout(resolve, 200));
      }
      // three.js matrices are column-major; the server's rows are rows
      for (let row = 0; row < 4; row++) {
        for (let col = 0; col < 4; col++) {
          assert.ok(Math.abs(tip.matrix[col * 4 + row] - served[row][col]) < 1e-9,
            JSON.stringify({type, tip, served}));
        }
      }
      assert.equal(await page.evaluate(() =>
        document.querySelector('#colstat').textContent
          .includes('Collision preview unavailable')), false);
      console.log(`${type}: collided child link pose matches the viewer`);
    }
    if (screenshots) await page.screenshot({path: join(screenshots, 'review-' + type + '.png')});
  }

  await page.select('.jp-type', 'revolute');
  await page.waitForFunction(async name => {
    const {viewer} = await import('./dom.js');
    const {collisionState} = await import('./state.js');
    return viewer.robot?.joints[name]?.jointType === 'revolute' &&
      collisionState.colReady && collisionState.colQueued &&
      document.querySelector('#colstat').getClientRects().length === 0;
  }, {}, name);
  assert.equal(newerRequests, 0);

  const stalePair = ['fingertip_back_1', 'review_stale_collision'];
  await page.evaluate(staleLabel => {
    const status = document.querySelector('#colstat');
    window.staleCollisionSeen = false;
    new MutationObserver(() => {
      window.staleCollisionSeen ||= status.textContent.includes(staleLabel);
    }).observe(status, {characterData: true, childList: true, subtree: true});
  }, stalePair[1]);

  const recovered = page.waitForResponse(async response =>
    response.request() !== heldRequest && response.url().endsWith('/api/collision') &&
      (await response.json()).ready, {timeout: 8000});
  await heldRequest.respond({
    contentType: 'application/json',
    body: JSON.stringify({ready: true, pairs: [stalePair], links: [stalePair[0]]}),
  });
  await recovered;
  assert.equal(await page.evaluate(() => window.staleCollisionSeen), false);
  assert.deepEqual(errors, []);
  console.log('PASS multi-DOF positions, rotations, collision warning, and scalar recovery');
} finally {
  await browser.close();
}
