import { setView, setViewDir, U2T, VIEWS } from './camera-reroot.js';
import { viewer } from './dom.js';
import { alignOn, faceOverlay, portOn } from './face-pick.js';
import { TRIAD_COLORS } from './frames.js';
import { THREE } from './three-setup.js';

const GIZMO_AXES = {
  '+x': 'front', '-x': 'back',
  '+y': 'right', '-y': 'left',
  '+z': 'top', '-z': 'bottom',
};

const wrap = document.getElementById('viewwrap');
const menu = document.getElementById('viewmenu');
const gizmo = document.getElementById('navgizmo');
const isoButton = document.querySelector('#views button[data-v="iso"]');
// Let the current camera gesture finish before accepting a preset.
viewer.controls.addEventListener('start', () => { isoButton.disabled = true; });
viewer.controls.addEventListener('end', () => { isoButton.disabled = false; });
isoButton.addEventListener('click', () => setView('iso'));

if (menu) { setupMenu(); }
if (gizmo) { setupGizmo(); }

function setupMenu() {
  const normalButton = menu.querySelector('[data-v="normal"]');
  const hasSelectedFace = () => faceOverlay && (alignOn() || portOn());
  let pointer = null;
  let previousFocus = null;

  wrap.addEventListener('pointermove', trackPointer);
  wrap.addEventListener('pointerenter', trackPointer);
  wrap.addEventListener('pointerleave', () => { pointer = null; });

  function trackPointer(ev) {
    pointer = { x: ev.clientX, y: ev.clientY };
  }

  function closeMenu() {
    const restoreFocus = menu.contains(document.activeElement);
    menu.hidden = true;
    if (restoreFocus) { previousFocus?.focus({ preventScroll: true }); }
  }

  function hasVisibleOverlay() {
    const overlays = document.querySelectorAll(
      '#fsmodal, #cfgmodal, #exclpop, #loadbackdrop, dialog, [role="dialog"]');
    return Array.from(overlays).some(el => el.getClientRects().length &&
      getComputedStyle(el).visibility === 'visible');
  }

  function openMenu({ x, y }) {
    previousFocus = document.activeElement;
    normalButton.hidden = !hasSelectedFace();
    const rect = wrap.getBoundingClientRect();
    menu.hidden = false;
    menu.style.left = Math.max(0, Math.min(x - rect.left,
      wrap.clientWidth - menu.offsetWidth)) + 'px';
    menu.style.top = Math.max(0, Math.min(y - rect.top,
      wrap.clientHeight - menu.offsetHeight)) + 'px';
    menu.querySelector('button').focus({ preventScroll: true });
  }

  // The secondary button also pans the camera. Open the menu on a click only.
  let rightClick = null;
  viewer.addEventListener('pointerdown', ev => {
    if (ev.button === 2) { rightClick = { id: ev.pointerId, x: ev.clientX, y: ev.clientY }; }
  });
  viewer.addEventListener('pointermove', ev => {
    if (rightClick?.id === ev.pointerId &&
        Math.hypot(ev.clientX - rightClick.x, ev.clientY - rightClick.y) >= 4) {
      rightClick = null;
    }
  });
  viewer.addEventListener('pointercancel', () => { rightClick = null; });
  viewer.addEventListener('pointerup', ev => {
    if (ev.button !== 2 || rightClick?.id !== ev.pointerId) { return; }
    rightClick = null;
    if (!hasVisibleOverlay()) { openMenu({ x: ev.clientX, y: ev.clientY }); }
  });

  window.addEventListener('keydown', ev => {
    if (ev.key === 'Escape' && !menu.hidden) {
      ev.preventDefault();
      ev.stopPropagation();
      closeMenu();
      return;
    }
    if (!(ev.code === 'Space' || ev.key === ' ') || !pointer ||
        ev.ctrlKey || ev.metaKey || ev.altKey || ev.shiftKey || ev.defaultPrevented) {
      return;
    }
    const focused = document.activeElement;
    if (focused?.closest?.('#navgizmo [data-axis]')) { return; }
    if (/INPUT|SELECT|TEXTAREA/.test(focused?.tagName) || focused?.isContentEditable) {
      return;
    }
    if (hasVisibleOverlay()) { return; }
    // Leave Space available to activate the focused menu button.
    if (!menu.hidden && !ev.repeat) { return; }
    ev.preventDefault();
    if (ev.repeat) { return; }
    openMenu(pointer);
  }, true);

  document.addEventListener('pointerdown', ev => {
    if (!menu.hidden && !menu.contains(ev.target)) { closeMenu(); }
  }, true);

  menu.addEventListener('click', ev => {
    const button = ev.target.closest('button[data-v]');
    if (!button) { return; }
    if (button.dataset.v === 'normal') {
      if (hasSelectedFace()) {
        const { host, normalLocal } = faceOverlay;
        host.updateWorldMatrix(true, false);
        const dir = normalLocal.clone().applyNormalMatrix(
          new THREE.Matrix3().getNormalMatrix(host.matrixWorld));
        const cameraSide = viewer.camera.position.clone().sub(viewer.controls.target);
        if (dir.dot(cameraSide) < 0) { dir.negate(); }
        const up = Math.abs(dir.y) > 0.999
          ? new THREE.Vector3(0, 0, dir.y > 0 ? -1 : 1)
          : new THREE.Vector3(0, 1, 0);
        setViewDir(dir, up);
      }
    } else {
      setView(button.dataset.v);
    }
    closeMenu();
  });
}

function setupGizmo() {
  function svg(tag, parent, attrs) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) { node.setAttribute(key, value); }
    parent.append(node);
    return node;
  }

  const shafts = svg('g', gizmo, { 'pointer-events': 'none' });
  const tips = svg('g', gizmo, {});
  const axes = Object.entries(GIZMO_AXES).map(([axis, view]) => {
    const color = '#' + TRIAD_COLORS[axis[1]].toString(16).padStart(6, '0');
    const label = axis.toUpperCase();
    const line = axis.startsWith('+')
      ? svg('line', shafts, { x1: 52, y1: 52, stroke: color })
      : null;
    const tip = svg('g', tips, {
      'data-axis': axis, tabindex: 0, role: 'button', 'aria-label': label,
    });
    svg('circle', tip, { r: 10, fill: color });
    svg('text', tip, { y: 0 }).textContent = label;
    return { direction: U2T(VIEWS[view]), line, tip, projected: new THREE.Vector3() };
  });

  const inverse = new THREE.Quaternion();
  function projectAxes() {
    inverse.copy(viewer.camera.quaternion).invert();
    for (const { direction, line, tip, projected } of axes) {
      projected.copy(direction).applyQuaternion(inverse);
      let dx = 37 * projected.x;
      let dy = -37 * projected.y;
      // Separate the two pole tips when an axis points along the sightline.
      const radius = Math.hypot(dx, dy);
      if (radius < 0.01) {
        const offset = projected.z > 0 ? -10 : 10;
        dx = dy = offset;
      } else if (radius < 12) {
        dx *= 12 / radius;
        dy *= 12 / radius;
      }
      const x = 52 + dx;
      const y = 52 + dy;
      line?.setAttribute('x2', x);
      line?.setAttribute('y2', y);
      tip.setAttribute('transform', `translate(${x} ${y})`);
      tip.classList.toggle('rear', projected.z < 0);
    }
    axes.sort((a, b) => a.projected.z - b.projected.z);
    // Keep the front tips above the rear tips and preserve keyboard focus.
    const focused = document.activeElement;
    axes.forEach(({ tip }, index) => {
      if (tips.children[index] !== tip) { tips.insertBefore(tip, tips.children[index]); }
    });
    if (tips.contains(focused) && focused !== document.activeElement) {
      focused.focus({ preventScroll: true });
    }
  }

  const lastOrientation = viewer.camera.quaternion.clone();
  projectAxes();
  function followCamera() {
    const orientation = viewer.camera.quaternion;
    if (!lastOrientation.equals(orientation)) {
      lastOrientation.copy(orientation);
      projectAxes();
    }
    requestAnimationFrame(followCamera);
  }
  requestAnimationFrame(followCamera);

  let gesture = null;
  gizmo.addEventListener('pointerdown', ev => {
    if (gesture || ev.button !== 0) { return; }
    gesture = {
      id: ev.pointerId, x: ev.clientX, y: ev.clientY, dragging: false,
      axis: ev.target.closest('[data-axis]')?.dataset.axis,
    };
    gizmo.setPointerCapture(ev.pointerId);
  });

  const offset = new THREE.Vector3();
  const spherical = new THREE.Spherical();
  gizmo.addEventListener('pointermove', ev => {
    if (ev.pointerId !== gesture?.id) { return; }
    const dx = ev.clientX - gesture.x;
    const dy = ev.clientY - gesture.y;
    if (!gesture.dragging && Math.hypot(dx, dy) < 4) { return; }
    const { camera, controls } = viewer;
    if (!gesture.dragging) { camera.up.set(0, 1, 0); }
    Object.assign(gesture, { x: ev.clientX, y: ev.clientY, dragging: true });

    offset.copy(camera.position).sub(controls.target);
    spherical.setFromVector3(offset);
    spherical.theta -= dx * 0.012;
    spherical.phi -= dy * 0.012;
    spherical.makeSafe();
    camera.position.copy(offset.setFromSpherical(spherical).add(controls.target));
    controls.update();
    viewer.redraw();
  });

  gizmo.addEventListener('pointerup', ev => {
    if (ev.pointerId !== gesture?.id) { return; }
    const { axis, dragging } = gesture;
    gesture = null;
    if (!dragging && axis) { setView(GIZMO_AXES[axis]); }
  });
  gizmo.addEventListener('lostpointercapture', ev => {
    if (ev.pointerId === gesture?.id) { gesture = null; }
  });
  gizmo.addEventListener('keydown', ev => {
    if (ev.defaultPrevented) { return; }
    const axis = ev.target.closest('[data-axis]')?.dataset.axis;
    if (axis && (ev.key === 'Enter' || ev.key === ' ')) {
      ev.preventDefault();
      ev.stopPropagation();
      setView(GIZMO_AXES[axis]);
    }
  });
}
