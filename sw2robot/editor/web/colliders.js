// ---- the collision shapes the 3D scene holds ---------------------------------
// A link's collision shapes in the scene (urdf-loader's URDFColliders) are the
// <collision> elements of that link in the URDF the shown robot is a load of,
// made by urdf-loader as the viewer's load makes them.  A load builds them
// from the file; an edit that rebuilds the URDF without loading the robot
// again (a collision edit, collision-edit.js) leaves the loaded ones behind.
// takeBuiltColliders is the one place that sets them against the URDF: it
// compares each link's colliders with the link's <collision> elements in the
// URDF the server built, and replaces those of the links that differ -- only
// those, so the rest of the scene (the selected link, a gizmo) stays.
import { viewer } from './dom.js';
import { THREE, URDFLoader } from './three-setup.js';

const serial = el => new XMLSerializer().serializeToString(el);
const collisionEls = el => [...el.children].filter(e => e.tagName === 'collision');
const collidersOf = lo => lo.children.filter(c => c.isURDFCollider);

// the <collision> elements link object `lo` holds colliders of
function heldKey(lo) {
  return collidersOf(lo).map(c => serial(c.urdfNode)).join('\n');
}
// the <collision> elements the URDF's <link> element `el` has
function builtKey(el) {
  return collisionEls(el).map(serial).join('\n');
}

// the URL of the URDF the shown robot is a load of, read again now
export function shownUrdfUrl() {
  const url = new URL(viewer.urdf, location.href);
  url.searchParams.set('v', String(Date.now()));
  return url.href;
}

// the colliders of the URDF <link> element `el`, as urdf-loader makes them
// for the viewer (its mesh loader, the URDF's folder for relative paths);
// resolves once their meshes are in
function buildColliders(el) {
  const doc = document.implementation.createDocument(null, 'robot', null);
  doc.documentElement.setAttribute('name', 'colliders');
  doc.documentElement.append(doc.importNode(el, true));
  const meshes = [];
  const loader = new URDFLoader(new THREE.LoadingManager());
  loader.packages = viewer.package;
  loader.parseVisual = false;
  loader.parseCollision = true;
  loader.loadMeshCb = (path, manager, done) => {
    meshes.push(new Promise(resolve => {
      viewer.loadMeshFunc(path, manager, obj => {
        try { done(obj); } finally { resolve(); }
      });
    }));
  };
  // one link and no joint: the robot object is that link
  const link = loader.parse(doc, THREE.LoaderUtils.extractUrlBase(viewer.urdf));
  return Promise.all(meshes).then(() => collidersOf(link));
}

let syncGen = 0;        // a later call replaces what an earlier one would do

// set the colliders of `robot` against `doc`, the URDF the server built for
// it: each link whose colliders are not its <collision> elements there gets
// new ones (its URDF node takes the new elements too).  Resolves to the names
// of the links it changed.
export async function takeBuiltColliders(robot, doc) {
  const gen = ++syncGen;
  const root = doc?.documentElement;
  if (!robot || root?.tagName !== 'robot') { return []; }
  const todo = [];
  for (const el of root.children) {
    if (el.tagName !== 'link') { continue; }
    const lo = robot.links?.[el.getAttribute('name')];
    if (lo && heldKey(lo) !== builtKey(el)) { todo.push({ lo, el }); }
  }
  if (!todo.length) { return []; }
  const built = await Promise.all(todo.map(({ el }) => buildColliders(el)));
  // the robot was loaded again meanwhile (its load made its colliders), or a
  // later call has a newer URDF
  if (viewer.robot !== robot || gen !== syncGen) { return []; }
  todo.forEach(({ lo, el }, i) => {
    collidersOf(lo).forEach(c => lo.remove(c));
    // a link the URDF has no <collision> for has none to add; add() with
    // no argument is an error in three.js
    if (built[i].length) { lo.add(...built[i]); }
    const node = lo.urdfNode;
    if (node) {
      collisionEls(node).forEach(c => c.remove());
      for (const c of collisionEls(el)) { node.append(node.ownerDocument.importNode(c, true)); }
    }
  });
  // the viewer's own collider look: its collision material, hidden unless
  // it shows collision, not picked
  viewer._updateCollisionVisibility();
  viewer.redraw?.();
  return todo.map(({ lo }) => lo.name);
}
