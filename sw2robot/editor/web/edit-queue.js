// ---- the one line every edit of the package goes through -----------------
// The server answers requests on several threads, so two edits sent close
// together could be applied in either order, and each edit handler used to
// update the view on its own when its answer came: an in-place edit (a root
// pose) could land on a robot that a reload, started by another edit, had
// already replaced.  So the page sends edits one after another, in the order
// the user made them:
//
//   queueEdit(async post => {
//     const r = await post('/api/set_base', { link });
//     await loadRobot(packageState.currentInfo, { keepPose: true });
//   });
//
// The task runs once every edit queued before it has been answered AND taken
// in by the view (await the reload it starts).  loadRobot's promise always
// settles, however the load ends (load.js: shown, failed, replaced, or no
// progress for a bounded time), so once an edit's request is answered,
// nothing the view does or fails to do keeps the next edit from being sent.
// `post` is the only way the page sends a request the server lists in
// POST_CHANGES; it is handed to the task, so an edit cannot be sent outside
// this line
// (tests/test_editor_edit_queue.py checks that no other module does).
// Requests that only read, and long jobs (extraction, export, collision
// preview), never wait here.
//
// Queue an edit at the moment the user makes it (before any `await`), so the
// order is the order of the user's actions.  A task that throws is reported
// once, here, and the next edit still runs; nothing in the line is dropped.

let tail = Promise.resolve();

// POST `body` (JSON; none when undefined) to an editing route; the parsed
// answer, or an Error with the server's message (and its answer)
async function post(url, body) {
  const init = { method: 'POST' };
  if (body !== undefined) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(body);
  }
  const resp = await fetch(url, init);
  const r = await resp.json();
  if (!resp.ok || r.error) {
    const e = new Error(r.error ?? resp.status);
    e.answer = r;          // what the server said about the refusal
    throw e;
  }
  // what a kept edit changed besides what it asked (server: edit_front._run
  // adds `notes` to the answer of every edit), as warnings
  for (const m of r.notes ?? []) { log(t('edit.note', { m }), 'wrn'); }
  return r;
}

// Run `task(post)` after every edit queued before it; resolves (never
// rejects) to the task's result once it is done, or undefined if it threw.
export function queueEdit(task) {
  const run = tail.then(() => task(post));
  const done = run.catch(e => {
    // the edge of the line: one failed edit is one line in the log, and
    // must not stop the edits queued after it
    log(t('edit.failed', { e: e?.message ?? String(e) }), 'err');
    return undefined;
  });
  tail = done;
  return done;
}

// resolves once every edit queued so far is done (for work that must see
// them, such as a long job reading the package); does not hold the line
export function editsSettled() {
  return tail;
}
