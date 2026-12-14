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
  log(t('load.ok'), 'ok');
  customElements.define('urdf-manipulator', URDFManipulator);
} catch (e) {
  log(t('load.fail', { e: e.message ?? e }), 'err');
  log(t('load.failHint'), 'wrn');
  throw e;
}
