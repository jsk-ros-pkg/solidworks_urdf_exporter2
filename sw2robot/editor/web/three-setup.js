// ---- three.js + the loaders + the urdf-manipulator element --------------
// A LEAF module: it imports only the vendored packages and joint-types.js
// (itself a leaf), so every module that reads THREE at evaluation time is
// guaranteed to see it filled in.
// The top-level await makes every importer async -- which the whole block
// already was.
// The packages resolve through index.html's importmap to ./vendor/, which the
// package build fills from the npm tarballs pinned in vendor.json.  There is
// deliberately no CDN fallback: missing files are an install error to report.
import { isMultiDof } from './joint-types.js';

export let THREE, GLTFLoader, STLLoader, OBJLoader, MTLLoader, mergeGeometries,
    TransformControls, URDFLoader;
let ColladaLoader;

export function loadLinkFrameDae(url, manager, onLoad, onError) {
  new ColladaLoader(manager).load(url, ({ scene }) => {
    // URDF meshes are already in link coordinates. Keep COLLADA unit scaling.
    scene.quaternion.identity();
    onLoad(scene);
  }, null, onError);
}

// urdf-loader 0.12.7 (and 0.13.x) moves a planar or floating joint in its
// PARENT frame (premultiply) and slides a planar joint in the origin's x/y
// whatever its normal is.  A URDF joint moves in its own frame.  The
// vendored file is a pinned, hash-checked npm tarball, so the two cases are
// replaced here; every other type keeps the original code.
// The coordinates are scikit-robot's (PlanarJoint, FloatingJoint), so the
// pose the server collides is the pose shown:
//   planar   [u, v, theta]: u, v are x, y turned by the shortest rotation
//            taking z onto the normal (a half turn about x for -z), theta
//            turns about the normal;
//   floating [x, y, z, rx, ry, rz]: a translation, then turns about the
//            moved x, then y, then z axes (R = Rx Ry Rz, three.js 'XYZ').
//            URDF's rpy is the other order (R = Rz Ry Rx).
function patchMultiDofJoints(URDFJoint) {
  const orig = URDFJoint.prototype.setJointValue;
  const origT = new THREE.Matrix4();
  const motion = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const pos = new THREE.Vector3();
  const unit = new THREE.Vector3(1, 1, 1);
  const n = new THREE.Vector3();
  const zAxis = new THREE.Vector3(0, 0, 1);
  const basis = new THREE.Quaternion();
  const halfTurnX = new THREE.Quaternion(1, 0, 0, 0);
  URDFJoint.prototype.setJointValue = function setJointValue(...values) {
    const type = this.jointType;
    if (!isMultiDof(type)) {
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
      n.copy(this.axis).normalize();
      // skrobot.model.joint._plane_basis: z -> n by the shortest rotation;
      // for n = -z (no unique one) the half turn about x
      if (n.x * n.x + n.y * n.y < 1e-24) {
        basis.copy(n.z > 0 ? quat.identity() : halfTurnX);
      } else {
        basis.setFromUnitVectors(zAxis, n);
      }
      pos.set(q[0], q[1], 0).applyQuaternion(basis);
      quat.setFromAxisAngle(n, q[2]);
    } else {
      pos.set(q[0], q[1], q[2]);
      quat.setFromEuler(euler.set(q[3], q[4], q[5], 'XYZ'));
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

// urdf-viewer loads the URDF with no error callback: a URDF that cannot be
// fetched or parsed is only written to the console, and then the viewer's
// own onLoad throws on the missing robot ("Cannot read properties of null"),
// so no event ever says that load is over, and whatever waits for it (the
// line of edits, edit-queue.js) waits forever.  The loader is given an error
// callback instead: the viewer that started the load gets an 'urdf-error'
// event (detail: the message), unless a newer load has replaced that one
// (the viewer's own check), and its onLoad, with no robot to add, is not run.
let loadingViewer = null;      // the viewer whose _loadUrdf is running now
function reportUrdfLoadErrors(URDFLoader, URDFManipulator) {
  const load = URDFLoader.prototype.load;
  URDFLoader.prototype.load = function (urdf, onComplete, onProgress, onError) {
    const el = loadingViewer;
    if (!el) { return load.call(this, urdf, onComplete, onProgress, onError); }
    const request = el._requestId;
    const manager = this.manager;
    return load.call(this, urdf, onComplete, onProgress, e => {
      onError?.(e);
      manager.onLoad = () => {};
      if (el._requestId === request) {
        el.dispatchEvent(new CustomEvent('urdf-error',
          { detail: e?.message ?? String(e) }));
      }
    });
  };
  const loadUrdf = URDFManipulator.prototype._loadUrdf;
  URDFManipulator.prototype._loadUrdf = function (pkg, urdf) {
    loadingViewer = this;
    try {
      return loadUrdf.call(this, pkg, urdf);
    } finally {
      loadingViewer = null;
    }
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
  ({ default: URDFLoader } = await import('urdf-loader/URDFLoader.js'));
  reportUrdfLoadErrors(URDFLoader, URDFManipulator);
  log(t('load.ok'), 'ok');
  customElements.define('urdf-manipulator', URDFManipulator);
} catch (e) {
  log(t('load.fail', { e: e.message ?? e }), 'err');
  log(t('load.failHint'), 'wrn');
  throw e;
}
