// ---- three.js + the loaders + the urdf-manipulator element --------------
// A LEAF module: it imports nothing (only the vendored packages), so every
// module that reads THREE at evaluation time is guaranteed to see it filled in.
// The top-level await makes every importer async -- which the whole block
// already was.
// The packages resolve through index.html's importmap to ./vendor/, which the
// package build fills from the npm tarballs pinned in vendor.json.  There is
// deliberately no CDN fallback: missing files are an install error to report.
export let THREE, GLTFLoader, STLLoader, ColladaLoader, OBJLoader, MTLLoader, mergeGeometries,
    TransformControls;

// A URDF mesh's vertices are in its link frame whatever its COLLADA
// <up_axis> says, and RViz and MoveIt ignore the tag.  three's ColladaLoader
// instead turns a Z_UP scene -90 deg about X, so undo that to place the mesh
// the way RViz does.  The unit scale the loader set is kept.
export function colladaLinkScene(dae) {
  dae.scene.rotation.set(0, 0, 0);
  return dae.scene;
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
