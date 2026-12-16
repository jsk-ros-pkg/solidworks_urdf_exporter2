// ---- three.js + the loaders + the urdf-manipulator element --------------
// A LEAF module: it imports nothing (only the vendored packages), so every
// module that reads THREE at evaluation time is guaranteed to see it filled in.
// The top-level await makes every importer async -- which the whole block
// already was.
// The packages resolve through index.html's importmap to ./vendor/, which the
// package build fills from the npm tarballs pinned in vendor.json.  There is
// deliberately no CDN fallback: missing files are an install error to report.
export let THREE, GLTFLoader, STLLoader, OBJLoader, MTLLoader, mergeGeometries,
    TransformControls;
let ColladaLoader;

export function loadLinkFrameDae(url, manager, onLoad, onError) {
  new ColladaLoader(manager).load(url, ({ scene }) => {
    // URDF meshes are already in link coordinates. Keep COLLADA unit scaling.
    scene.quaternion.identity();
    onLoad(scene);
  }, null, onError);
}

// urdf-loader 0.12.7 (and 0.13.x) moves a planar or floating joint in its
// PARENT frame (premultiply), turns a floating joint's rpy in XYZ order, and
// slides a planar joint in the origin's x/y whatever its normal is.  A URDF
// joint moves in its own frame: planar along two directions perpendicular to
// <axis> and about it, floating by xyz then rpy (URDF's fixed-axis roll,
// pitch, yaw).  The vendored file is a pinned, hash-checked npm tarball, so
// the two cases are replaced here; every other type keeps the original code.
function patchMultiDofJoints(URDFJoint) {
  const orig = URDFJoint.prototype.setJointValue;
  const origT = new THREE.Matrix4();
  const motion = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const pos = new THREE.Vector3();
  const unit = new THREE.Vector3(1, 1, 1);
  const u = new THREE.Vector3();
  const v = new THREE.Vector3();
  URDFJoint.prototype.setJointValue = function setJointValue(...values) {
    const type = this.jointType;
    if (type !== 'planar' && type !== 'floating') {
      return orig.apply(this, values);
    }
    // null or a missing component keeps that coordinate
    values = values.map(x => (x == null ? null : parseFloat(x)));
    if (!this.origPosition || !this.origQuaternion) {
      this.origPosition = this.position.clone();
      this.origQuaternion = this.quaternion.clone();
    }
    if (this.jointValue.every((x, i) => values[i] == null || values[i] === x)) {
      return false;
    }
    const q = this.jointValue;
    q.forEach((x, i) => { q[i] = values[i] ?? x; });
    if (type === 'planar') {
      // a right-handed in-plane basis (u, v) with u x v = the normal
      u.set(Math.abs(this.axis.x) < 0.9 ? 1 : 0,
            Math.abs(this.axis.x) < 0.9 ? 0 : 1, 0);
      u.addScaledVector(this.axis, -u.dot(this.axis)).normalize();
      v.crossVectors(this.axis, u);
      pos.copy(u).multiplyScalar(q[0]).addScaledVector(v, q[1]);
      quat.setFromAxisAngle(this.axis, q[2]);
    } else {
      pos.set(q[0], q[1], q[2]);
      quat.setFromEuler(euler.set(q[3], q[4], q[5], 'ZYX'));
    }
    motion.compose(pos, quat, unit);
    origT.compose(this.origPosition, this.origQuaternion, unit)
      .multiply(motion);
    this.position.setFromMatrixPosition(origT);
    this.rotation.setFromRotationMatrix(origT);
    this.matrixWorldNeedsUpdate = true;
    return true;
  };
}

try {
  THREE = await import('three');
  ({ GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js'));
  ({ STLLoader } = await import('three/examples/jsm/loaders/STLLoader.js'));
  ({ ColladaLoader } =
      await import('three/examples/jsm/loaders/ColladaLoader.js'));
  ({ OBJLoader } = await import('three/examples/jsm/loaders/OBJLoader.js'));
  ({ MTLLoader } = await import('three/examples/jsm/loaders/MTLLoader.js'));
  ({ mergeGeometries } =
      await import('three/examples/jsm/utils/BufferGeometryUtils.js'));
  ({ TransformControls } =
      await import('three/examples/jsm/controls/TransformControls.js'));
  const { default: URDFManipulator } =
      await import('urdf-loader/urdf-manipulator-element.js');
  patchMultiDofJoints(
      (await import('urdf-loader/URDFClasses.js')).URDFJoint);
  log(t('load.ok'), 'ok');
  customElements.define('urdf-manipulator', URDFManipulator);
} catch (e) {
  log(t('load.fail', { e: e.message ?? e }), 'err');
  log(t('load.failHint'), 'wrn');
  throw e;
}
