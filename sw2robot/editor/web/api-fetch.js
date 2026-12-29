// ---- the one place every request of the page goes through -----------------
// The server holds one open package for every tab, and another tab (or a
// restart of the server) may open another one while this page still shows
// its robot.  So every request the page sends to its server names the
// package the page shows (the `package` of /api/info, in the
// X-Sw2robot-Package header); the server refuses an edit, undo or export
// for another package than the one it holds (409, `package_changed`), and
// saves nothing (server/package_lock.py: shown_package_refusal).  This
// module wraps `fetch` once, before any other module sends a request, so no
// request can leave without the header; a refusal of that kind is turned
// here into one offer to load the robot the server holds.
import { packageState } from './state.js';

export const PACKAGE_HEADER = 'X-Sw2robot-Package';

const pageFetch = globalThis.fetch.bind(globalThis);

// whether `input` goes to this page's server (not a CDN, not a blob)
function toOwnServer(input) {
  const url = typeof input === 'string' || input instanceof URL ? String(input) : input?.url;
  if (!url) { return false; }
  try { return new URL(url, location.href).origin === location.origin; }
  catch { return false; }
}

let offered = false;      // one offer at a time
function offerReload(answer) {
  log(t('edit.otherPackage', { e: answer.error }), 'err');
  if (offered) { return; }
  offered = true;
  // the page that opens the robot listens (main.js); a Promise tick so the
  // request's own handler reports its failure first
  queueMicrotask(() => {
    globalThis.dispatchEvent(new CustomEvent('sw2robot:package-changed',
      { detail: answer }));
    offered = false;
  });
}

async function fetchShown(input, init) {
  const shown = packageState.currentInfo?.package;
  if (shown == null || !toOwnServer(input)) { return pageFetch(input, init); }
  const headers = new Headers(init?.headers
    ?? (input instanceof Request ? input.headers : undefined));
  headers.set(PACKAGE_HEADER, encodeURIComponent(shown));
  const resp = await pageFetch(input, { ...init, headers });
  if (resp.status === 409) {
    try {
      const answer = await resp.clone().json();
      if (answer?.package_changed) { offerReload(answer); }
    } catch { /* not a JSON answer: not this refusal */ }
  }
  return resp;
}

globalThis.fetch = fetchShown;
