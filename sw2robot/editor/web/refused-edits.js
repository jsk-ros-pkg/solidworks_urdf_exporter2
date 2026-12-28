// ---- edits the open package refuses ---------------------------------------
// Which edits a plain URDF (URDF-input mode) takes is decided once, by the
// server's edit table (edit_front.plain_urdf_refusal); /api/info hands the
// refused ones over as `refused_edits: {route: reason}`.  The page only asks
// here -- it keeps no list of its own -- and greys the control out with the
// reason instead of failing after the click.
import { packageState } from './state.js';

// the reason the open package refuses the edit `route` (e.g. 'set_base'),
// or null when it takes it
export function editRefusal(route) {
  return packageState.currentInfo?.refused_edits?.[route] ?? null;
}

// disable `el` when `route` is refused (or `otherwise` holds), with the
// reason as its tooltip; the tooltip it had is given back once it is allowed
export function gateControl(el, route, otherwise = false) {
  if (!el) { return; }
  const why = editRefusal(route);
  el.disabled = otherwise || why !== null;
  if (why !== null) {
    if (el.dataset.refusedTitle === undefined) { el.dataset.refusedTitle = el.title; }
    el.title = window.t('refused.title', { e: why });
  } else if (el.dataset.refusedTitle !== undefined) {
    el.title = el.dataset.refusedTitle;
    delete el.dataset.refusedTitle;
  }
}

// the controls that are always on the page (those rendered per link gate
// themselves where they are drawn)
const STATIC_CONTROLS = [
  ['#alignmode', 'set_root_pose'],
  ['#rootbox .rot', 'set_root_pose'],
  ['#rootbox .rnum', 'set_root_pose'],
  ['#portmode', 'add_port'],
  ['#bulkbardel', 'set_exclude'],
];

export function syncRefusedControls() {
  for (const [sel, route] of STATIC_CONTROLS) {
    document.querySelectorAll(sel).forEach(el => gateControl(el, route));
  }
}
