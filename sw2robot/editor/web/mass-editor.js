import { queueEdit } from './edit-queue.js';
import { fetchComponents, refreshCompMeta } from './capture-progress.js';
import { loadRobot } from './load.js';
import { refillLinkWindow, showServerLinkState } from './link-info.js';
import { replacePanel } from './panel-state.js';
import { refreshHistory } from './root-frame.js';
import { gateControl } from './refused-edits.js';
import { packageState, selectionState } from './state.js';
import { dockPanelBelowViews } from './subassembly-choices.js';
// shared material/density presets (label -> density kg/m³; 'custom' = prompt),
// used by both the mass editor and the per-link select popup
const MAT_PRESETS = [['PLA', '1240'], ['ABS', '1040'], ['PETG', '1270'],
  ['Nylon', '1140'], ['POM', '1410'], ['FR4', '1850'], ['Aluminum', '2700'],
  ['Iron/Steel', '7850'], ['Titanium', '4500'], ['custom', 'custom']];

// a material picker <select>: reset + presets + custom.  `disabled` greys it out
// (used when a target mass is set -- mass and material are mutually exclusive).
export function matSelectHtml(cls, { disabled = false, style = '', selected = null } = {}) {
  // pre-select the preset matching the current density so the picker shows the
  // active material instead of resetting to the placeholder; if the density is
  // a non-preset (custom) value, fall through to the placeholder
  const sel = selected != null ? String(Math.round(Number(selected))) : null;
  const known = sel != null && MAT_PRESETS.some(([, v]) => v === sel);
  return `<select class="${cls}"${disabled ? ' disabled' : ''} style="${style}`
    + `background:#15171a;color:#ddd;border:1px solid #444;border-radius:3px;`
    + `font-size:var(--text-compact)">`
    + `<option value=""${known ? '' : ' selected'}>${t('li.densityPlaceholder')}</option>`
    + `<option value="__reset__">${t('li.densityReset')}</option>`
    + MAT_PRESETS.map(([l, v]) =>
        `<option value="${v}"${v === sel ? ' selected' : ''}>`
        + `${v === 'custom' ? l : l + ' ' + v}</option>`).join('')
    + `</select>`;
}

// map a material <select> value to a density: a number, null (reset to SW), or
// undefined (placeholder / cancelled custom prompt -> caller should no-op)
export function matPickDensity(val) {
  if (val === '__reset__') { return null; }
  if (val === 'custom') {
    const d = prompt(t('li.densityPrompt'));
    return d ? Number(d) : undefined;
  }
  return val ? Number(val) : undefined;
}

// the ⚖ 質量 list: per-link mass / density / mass-only, with default-mass ⚠
export const fmtMass = m => (m == null) ? '—'
  : (m >= 0.1 ? `${m.toFixed(3)} kg` : `${(m * 1000).toFixed(1)} g`);
const _fmtMass = fmtMass;

// Whole-robot totals, straight from the built URDF's <inertial> masses -- the
// same numbers a simulator would add up, so this IS the robot's mass.  Links
// with no <inertial> (frame-only / merged-away) are simply absent from
// `urdf_masses` and contribute nothing, which is correct rather than a guess.
// `flagged` counts links still on a SolidWorks default mass: with any of those
// the total is partly made up, and every readout says so instead of presenting
// it as measured.
export function massTotals(data) {
  const um = data?.urdf_masses ?? {};
  let total = 0, n = 0;
  for (const v of Object.values(um)) {
    if (typeof v === 'number' && isFinite(v)) { total += v; n += 1; }
  }
  return { total: n ? total : null, n,
           flagged: (data?.default_mass_links ?? []).length };
}

// the ⚖ chip in the tool row: always-visible whole-robot mass, ⚠ when part of
// it is a placeholder.  Fed from refreshCompMeta, so it tracks every edit.
export function updateMassChip(data) {
  const el = document.getElementById('masschip');
  if (!el) { return; }
  const { total, n, flagged } = massTotals(data);
  if (total == null) { el.style.display = 'none'; return; }
  el.style.display = '';
  el.classList.toggle('warn', flagged > 0);
  el.textContent = (flagged ? '⚠ ' : '') + t('mass.chip', { m: fmtMass(total) });
  el.title = [t('mass.chipTitle', { m: fmtMass(total), n }),
              ...(flagged ? [t('mass.needReview', { n: flagged })] : [])]
    .join('\n');
}

export async function openMassList() {
  // Fully data-driven (keyed by the server's final link names): do NOT depend
  // on viewer.robot, so reopening right after an edit -- while the robot is
  // still reloading -- always repaints with the freshly-stored values instead
  // of leaving the stale panel up.
  // a failure with a package open is logged there, as an error
  const data = await fetchComponents({ again: true });
  if (!data) {
    if (!packageState.currentInfo) { log(t('common.openFirst'), 'wrn'); }
    return;
  }
  if (!data.links || !Object.keys(data.links).length) {
    log(t('common.openFirst'), 'wrn'); return;
  }
  try {
    _renderMassList(data);
  } catch (e) {
    // never let a render error wedge the panel: drop any half-built one so the
    // button can always bring a fresh one back up
    document.getElementById('masslist')?.remove();
    log(t('mass.fail', { e: e.message ?? e }), 'err');
  }
}

// one per-link edit -> POST -> refresh the metadata (repaints the mass popup
// and the joint tree) -> (optionally) rebuild the robot.  Shared by the mass
// panel, the joint rows' frame-only checkbox and the link window, so every
// control that edits a link's settings ends the same way: kept, or refused /
// failed and then shown with the server's value again (showServerLinkState).
// `reselect`: the link whose window the rebuild opens again.
export function applyLinkEdit([path, body], { rebuild, okMsg, failMsg = e => t('mass.fail', { e }),
                                              reselect = null } = {}) {
  return queueEdit(async post => {
    try {
      await post(path, body);
    } catch (e) {
      // what the user asked for stays in the log; the control does not keep it
      log(failMsg(e.message ?? e), 'err');
      await showServerLinkState();
      return false;
    }
    log(okMsg ?? t('mass.setOk'), 'ok');
    // metadata FIRST, so a window the rebuild reopens shows the new state
    await refreshCompMeta();      // repaints the mass popup and the tree rows
    if (rebuild) {
      if (reselect) { selectionState.reselectAfterLoad = reselect; }
      await loadRobot(packageState.currentInfo, { keepPose: true });
    } else {
      refreshHistory();           // loads no robot, and can be undone
      refillLinkWindow();         // the open window reads the new metadata
    }
    return true;
  });
}
// the edit applyLinkEdit sends: an editing route and its JSON body
export function postArgs(path, body) { return [path, body]; }


// the `inertial:` fields of one link: what the entry gives as the value, what
// the URDF carries now as the greyed placeholder (an empty field keeps it)
const _TENSOR = ['ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz'];

function _inertialRow(ln, m, esc) {
  const entry = m.inertial ?? {};
  const now = m.urdf_inertial ?? {};
  const cur = m.current_mass ?? null;
  const num = (k, val, ph) =>
    `<label class="mass-note">${k} <input class="rn-input mass-num ie" data-k="${k}" `
    + `type="number" step="any" style="width:7em" value="${val ?? ''}" `
    + `placeholder="${ph != null ? esc(Number(ph).toPrecision(4)) : ''}"></label> `;
  const com = (entry.com ?? [null, null, null]);
  const comNow = now.com ?? [null, null, null];
  // the help wraps at the width of the table instead of stretching it
  return `<tr class="ie-row" data-link="${esc(ln)}" data-panel-toggle hidden><td colspan="8" `
    + `style="white-space:normal" title="${esc(t('mass.inertialTitle'))}">`
    + `<div class="mass-note" style="max-width:640px">${t('mass.inertialTitle')}</div>`
    // a mirrored copy without a weight row of its own: its source's entry
    // holds, reflected; the greyed values are the ones the build wrote
    + (m.settings?.inertial?.from === 'source'
      ? `<div class="mass-note ie-from-source" style="max-width:640px">`
        + `${t('mass.inertialFromSource', { src: esc(m.mirrored_from) })}</div>`
      : '')
    + `<div>${t('mass.inertialMass')}: ${num('mass', entry.mass, cur)}</div>`
    + `<div>${t('mass.inertialCom')}: `
    + ['x', 'y', 'z'].map((a, i) => num(`com.${a}`, com[i], comNow[i])).join('')
    + `</div><div>${t('mass.inertialTensor')}: `
    + _TENSOR.map(k => num(k, entry[k], now[k])).join('')
    + `</div><div style="margin-top:4px"><button class="ie-apply">`
    + `${t('mass.inertialApply')}</button> <button class="ie-clear" `
    + `${m.inertial ? '' : 'disabled'}>${t('mass.inertialClear')}</button></div>`
    + `</td></tr>`;
}

// the entry the fields give, or null (logged) when they cannot be one
function _readInertial(row) {
  const out = {};
  const com = [];
  for (const inp of row.querySelectorAll('input.ie')) {
    const v = inp.value.trim();
    const k = inp.dataset.k;
    if (v === '') { if (k.startsWith('com.')) { com.push(null); } continue; }
    const n = Number(v);
    if (!Number.isFinite(n)) { log(t('mass.inertialBadNum'), 'err'); return null; }
    if (k.startsWith('com.')) { com.push(n); } else { out[k] = n; }
  }
  const given = com.filter(v => v !== null).length;
  if (given === 3) { out.com = com; }
  else if (given) { log(t('mass.inertialComPartial'), 'err'); return null; }
  return Object.keys(out).length ? out : null;
}

function _renderMassList(data) {
  document.getElementById('renamelist')?.remove();  // the two panels are exclusive
  // link order: base link(s) first (no parent joint), then the rest, matching
  // the tree feel of the rename panel; parent_joint gates mass-only (fixed only)
  const links = data.links;
  const order = [...Object.keys(links)].sort((a, b) => {
    const ra = links[a].parent_joint ? 1 : 0, rb = links[b].parent_joint ? 1 : 0;
    return ra - rb || a.localeCompare(b);
  });
  const urdfMasses = data.urdf_masses ?? {};
  const massOnly = new Set(data.mass_only ?? []);
  const flaggedN = (data.default_mass_links ?? []).length;

  // an open list is repainted in place (replacePanel keeps the user's place)
  const ov = document.getElementById('masslist') ?? document.createElement('div');
  ov.id = 'masslist';
  dockPanelBelowViews(ov);          // sit under the viewer's button row
  const card = document.createElement('div');
  card.className = 'card';
  const esc = s => String(s).replace(/"/g, '&quot;');
  const rows = order.map(ln => {
    const m = data.links[ln] ?? {};
    // a generated limb link maps to no graph component and still is a real,
    // editable link -- treat it as resolved so its controls stay live
    const resolved = m.name != null || m.mirrored_from != null;
    const warn = m.default_mass && !m.reviewed;
    // a mirror copy's OWN material is usually unset -- what matters is that its
    // weight came from the part it was mirrored from, so say that instead of
    // flagging a default that is no longer in play
    // a link generated by `mirror_limbs:` has no CAD part at all, so an empty
    // material column is expected rather than a failed lookup -- say which link
    // it was reflected from instead of showing it as unresolved
    const matTxt = m.mirrored_from
      ? `<span title="${esc(t('mass.limbMirroredTitle',
                              { src: m.mirrored_from }))}">`
        + `${t('mass.limbMirrored', { src: m.mirrored_from })}</span>`
      : m.mass_inherited_from
      ? `<span title="${esc(t('mass.mirrorInheritedTitle',
                              { src: m.mass_inherited_from }))}">`
        + `${t('mass.mirrorInherited', { src: m.mass_inherited_from })}</span>`
      : m.mass_overridden_in_sw ? t('mass.swOverride')
      : m.material ? m.material
      : resolved ? `<span class="mass-flag">${t('li.swUnset')}</span>`
      : '<span class="mass-note">—</span>';
    const cur = m.current_mass ?? urdfMasses[ln];
    const fixed = m.parent_joint === 'fixed' || massOnly.has(ln);
    // per-link source: a target mass OR a material/density -- a checkbox picks
    // which, and the value cell shows only that control (no disabled elements)
    const byMass = m.mass != null;
    const valueCell = byMass
      ? `<input class="rn-input mass-num mt" type="number" step="any" min="0" `
        + `placeholder="${cur != null ? cur.toFixed(3) : ''}" `
        + `value="${m.mass ?? ''}"> kg`
      : matSelectHtml('md', { style: 'width:9em;', selected: m.override ?? m.density })
        + (m.override ? `<div class="mass-note">${m.override.toFixed(0)} kg/m³ `
          + `${t('li.override')}</div>` : '');
    return `<tr class="${warn ? 'mass-warn' : ''}" data-link="${esc(ln)}">` +
      `<td class="mlink" title="${esc(ln)}">` +
      `${warn ? '<span class="mass-flag">⚠ </span>' : ''}${ln}</td>` +
      `<td class="mass-note">${matTxt}</td>` +
      `<td>${_fmtMass(cur)}</td>` +
      `<td style="text-align:center"><input type="checkbox" class="bm" ` +
      `${byMass ? 'checked' : ''} title="${t('mass.byMassTitle')}"></td>` +
      `<td>${valueCell}</td>` +
      `<td style="text-align:center">${fixed
        ? `<input type="checkbox" class="mo" ${massOnly.has(ln) ? 'checked' : ''}>`
        : `<span class="mass-note" title="${t('mass.massOnlyFixedOnly')}">—</span>`
      }</td>` +
      `<td style="text-align:center">${m.default_mass || m.reviewed
        ? `<input type="checkbox" class="rv" ${m.reviewed ? 'checked' : ''}>`
        : ''}</td>` +
      `<td style="text-align:center">${resolved
        ? `<button class="ie-open" title="${esc(t('mass.inertialTitle'))}">`
          + `${m.inertial ? t('mass.inertialSet') : t('mass.inertialEdit')}</button>`
        : ''}</td>` +
      `</tr>` + (resolved ? _inertialRow(ln, m, esc) : '');
  }).join('');
  const { total, n: massN } = massTotals(data);
  // the headline number: what the robot weighs in the URDF being built
  const totalLine = `<div class="mass-total">${t('mass.total',
    { m: total == null ? '—' : fmtMass(total), n: massN })}</div>`;
  const summary = totalLine + (flaggedN
    ? `<div class="mass-summary warn">${t('mass.needReview', { n: flaggedN })}</div>`
    : `<div class="mass-summary ok">${t('mass.allGood')}</div>`);
  card.innerHTML =
    '<div style="font-size:var(--text-title);margin-bottom:2px;color:#9fe0a8">' +
    t('mass.listTitle') + '</div>' +
    // cap the help width so this long sentence wraps instead of stretching the
    // shrink-to-fit card wider than the table (which pushed columns off-screen)
    '<div style="font-size:var(--text-compact);color:#8a93a3;margin-bottom:8px;max-width:640px">' +
    t('mass.listHelp') + '</div>' + summary +
    '<table class="rntable"><thead><tr>' +
    `<th>${t('mass.thLink')}</th><th>${t('mass.thMaterial')}</th>` +
    `<th>${t('mass.thMass')}</th><th>${t('mass.thByMass')}</th>` +
    `<th>${t('mass.thValue')}</th><th>${t('mass.thMassOnly')}</th>` +
    `<th>${t('mass.thReview')}</th><th>${t('mass.thInertial')}</th>` +
    '</tr></thead><tbody>' + rows + '</tbody></table>';

  const apply = applyLinkEdit;
  const post = postArgs;

  card.querySelectorAll('tr[data-link]').forEach(tr => {
    const ln = tr.dataset.link;
    gateControl(tr.querySelector('.md'), 'set_material');
    // the source toggle: check -> pin an explicit target mass at the current
    // computed mass (user then edits it); uncheck -> clear it, back to material
    tr.querySelector('.bm')?.addEventListener('change', e => {
      if (e.target.checked) {
        // `||` (not `??`): a 0 / missing current mass falls to 0.1 so the seed
        // POST is never rejected by the positive-mass check
        const seed = data.links[ln]?.current_mass || 0.1;
        apply(post('/api/set_masses', { link: ln, mass: seed }),
              { rebuild: true, okMsg: t('mass.setMassOk', { name: ln, m: seed }) });
      } else {
        apply(post('/api/set_masses', { link: ln, mass: null }), { rebuild: true });
      }
    });
    tr.querySelector('.md')?.addEventListener('change', e => {
      const d = matPickDensity(e.target.value);
      if (d === undefined) { e.target.value = ''; return; }   // placeholder / cancelled
      apply(post('/api/set_material', { link: ln, density: d }), { rebuild: true });
    });
    tr.querySelector('.mt')?.addEventListener('change', e => {
      const v = e.target.value.trim();
      apply(post('/api/set_masses', { link: ln, mass: v ? Number(v) : null }),
            { rebuild: true,
              okMsg: v ? t('mass.setMassOk', { name: ln, m: v }) : undefined });
    });
    tr.querySelector('.mo')?.addEventListener('change', e => {
      apply(post('/api/set_mass_only', { link: ln, on: e.target.checked }),
            { rebuild: true });
    });
    tr.querySelector('.rv')?.addEventListener('change', e => {
      apply(post('/api/set_mass_reviewed', { link: ln, reviewed: e.target.checked }),
            { rebuild: false });      // acknowledgement changes no geometry
    });
    const detail = tr.nextElementSibling?.classList.contains('ie-row')
      ? tr.nextElementSibling : null;
    tr.querySelector('.ie-open')?.addEventListener('click', () => {
      if (detail) { detail.hidden = !detail.hidden; }
    });
    detail?.querySelector('.ie-apply')?.addEventListener('click', () => {
      const entry = _readInertial(detail);
      if (entry === null) { return; }
      apply(post('/api/set_link_inertial', { link: ln, inertial: entry }),
            { rebuild: true, okMsg: t('mass.inertialOk', { name: ln }) });
    });
    detail?.querySelector('.ie-clear')?.addEventListener('click', () => {
      apply(post('/api/set_link_inertial', { link: ln, inertial: null }),
            { rebuild: true, okMsg: t('mass.inertialCleared', { name: ln }) });
    });
  });

  const bar = document.createElement('div');
  bar.style.cssText = 'display:flex;gap:8px;margin-top:10px';
  if (flaggedN) {
    const ackAll = document.createElement('button');
    ackAll.textContent = t('mass.ackAll');
    // one request for every flagged link: one edit, so one undo takes the
    // whole acknowledgement back
    ackAll.addEventListener('click', () => apply(
      post('/api/set_mass_reviewed',
           { links: data.default_mass_links ?? [], reviewed: true }),
      { rebuild: false }));     // acknowledgement changes no geometry
    bar.appendChild(ackAll);
  }
  const close = document.createElement('button');
  close.textContent = t('common.close');
  close.addEventListener('click', () => ov.remove());
  bar.appendChild(close);
  card.appendChild(bar);
  replacePanel(ov, card);
  if (!ov.parentElement) {
    (document.getElementById('viewer').parentElement || document.body)
      .appendChild(ov);
  }
}
// the total chip is a shortcut into the same panel
document.getElementById('masschip')?.addEventListener('click', () => {
  const p = document.getElementById('masslist');
  if (p) { p.remove(); } else { openMassList(); }
});
document.getElementById('masslistbtn').addEventListener('click', () => {
  // toggle: the button always responds -- close an open panel, else (re)open it
  const p = document.getElementById('masslist');
  if (p) { p.remove(); } else { openMassList(); }
});

