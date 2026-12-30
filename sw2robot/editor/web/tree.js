import { queueEdit } from './edit-queue.js';
import { escAttr, urdfInputMode } from './bootstrap.js';
import { clearBoxSelection, selectLinksByName } from './box-select.js';
import { highlightJoint } from './bulk-edit.js';
import {
  cadLayout, groupLinks, hasCadGroups, hideFrames, isOpen, readPrefs,
  revealInGroups, setOpen, syncCadTools,
} from './cad-tree.js';
import { reRoot } from './camera-reroot.js';
import { refreshCompMeta } from './capture-progress.js';
import { jointsEl, viewer } from './dom.js';
import { highlightLink } from './frames.js';
import {
  attachInlineRename, collapsed, jointLinkOf, pickedJoints, previewJoint,
  previewJointForPlanRow, restorePicks, rows, updatePickCount, wireJointSliderKeys,
} from './joint-rows.js';
import { applyTypeChanges } from './joint-type.js';
import { isSingleDof } from './joint-types.js';
import { selectLink } from './link-info.js';
import { hiddenLinks, toggleLinkVisible } from './link-look.js';
import { applyLinkEdit, postArgs } from './mass-editor.js';
import {
  _jointLimits, _jointUnit, jointRangeUnset, labelTypeOptions, typeLabel, typeOptionsHtml, typeShortLabel,
} from './selection.js';
import { keepPanelState } from './panel-state.js';
import { shortNames } from './short-names.js';
import { gateControl } from './refused-edits.js';
import { packageState, selectionState, treeState } from './state.js';
import { htmlEsc, variantQuery } from './subassembly-choices.js';
import { openSubassemblyPreview } from './subassembly-preview.js';
export function syncTreeModeControls() {
  const subassemblyModeAvailable = packageState.currentInfo?.mode !== 'urdf';
  const effectiveMode = effectiveTreeViewMode();
  const readonly = showingPreviewTree();
  const treeMode = document.getElementById('treemode');
  if (treeMode) {
    treeMode.querySelector('option[value="expanded"]').textContent =
      t('tree.modeExpanded');
    treeMode.querySelector('option[value="subassembly"]').textContent =
      t('tree.modeSubassembly');
    treeMode.querySelector('option[value="subassembly"]').disabled =
      !hasCadGroups() && !readonly;
    treeMode.value = effectiveMode;
    treeMode.disabled = treeState.robotViewMode === 'collapsed_preview'
      || !subassemblyModeAvailable;
  }
  syncCadTools(effectiveMode === 'subassembly' && !readonly);
  labelTypeOptions(document.getElementById('bulktype'));
  for (const id of ['selall', 'bulktype', 'bulkset']) {
    const el = document.getElementById(id);
    if (el) { el.disabled = readonly; }
  }
  gateControl(document.getElementById('bulkdel'), 'set_exclude', readonly);
  // the box-selection bar writes colours / densities of the normal robot
  const preview = treeState.robotViewMode === 'collapsed_preview';
  for (const id of ['bulk_color', 'bulk_resetcolor']) {
    const el = document.getElementById(id);
    if (el) { el.disabled = preview; }
  }
  gateControl(document.getElementById('bulk_mat'), 'set_material', preview);
}

function previewCardOpen() {
  return !!document.querySelector('#renamelist [data-subasm-view="preview"]');
}

function showingPreviewTree() {
  return effectiveTreeViewMode() === 'subassembly'
    && (treeState.robotViewMode === 'collapsed_preview' || previewCardOpen());
}

export function effectiveTreeViewMode() {
  if (treeState.robotViewMode === 'collapsed_preview') { return 'subassembly'; }
  if (packageState.currentInfo?.mode === 'urdf') { return 'expanded'; }
  // the CAD groups need the components metadata; until it has arrived (or
  // when the package has no sub-assemblies) the kinematic tree stands in
  if (treeState.treeViewMode === 'subassembly' && !hasCadGroups() && !previewCardOpen()) { return 'expanded'; }
  return treeState.treeViewMode;
}

// open whatever hides `link`'s row (its CAD groups, or its folded kinematic
// ancestors) and re-render; true when the tree changed
export function revealLinkRow(link) {
  const robot = viewer.robot;
  if (!robot || !link || !robot.links?.[link]) { return false; }
  let changed = false;
  if (effectiveTreeViewMode() === 'subassembly' && !showingPreviewTree()) {
    changed = revealInGroups(link);
  } else if (effectiveTreeViewMode() === 'expanded') {
    let node = robot.links[link]?.parent;
    while (node) {
      if (node.isURDFLink && collapsed.delete(node.name)) { changed = true; }
      node = node.parent;
    }
  }
  if (changed) { buildJointRows(robot, { keepPicks: true }); }
  return changed;
}
treeState.revealLink = revealLinkRow;


function previewTreeLinkSet(row) {
  const links = new Set([row.link, ...(row.member_links || [])]);
  return [...links].filter(n => viewer.robot?.links?.[n]);
}

function highlightPreviewTreeRow(row, on) {
  for (const link of previewTreeLinkSet(row)) {
    highlightLink(link, on);
  }
}

// keyboard step of a joint slider in native units: 0.5 mm for a prismatic
// joint, 0.01 rad otherwise
function nativeSliderStep(um) {
  return um.pris ? 0.0005 : 0.01;
}

function collapsedPreviewSlidersHtml(plan) {
  if (treeState.robotViewMode !== 'collapsed_preview') { return null; }
  const seen = new Set();
  const joints = [];
  for (const row of (plan?.joints || [])) {
    const name = row.name || '';
    const j = previewJointForPlanRow(row);
    if (!j || !isSingleDof(j.jointType) || j.mimicJoint) { continue; }
    if (!name || seen.has(j.name)) { continue; }
    seen.add(j.name);
    joints.push({ row, joint: j });
  }
  const card = document.createElement('div');
  card.className = 'joint';
  card.style.cssText = 'border:1px solid #39465a;background:#1e2630;' +
    'border-radius:4px;padding:6px 8px;margin:8px 0';
  const title = document.createElement('div');
  title.style.cssText = 'color:#cfe3ff;font-size:var(--text-label);margin-bottom:2px';
  title.textContent = t('subasm.previewSlidersTitle');
  card.appendChild(title);
  const help = document.createElement('div');
  help.style.cssText = 'color:#8a93a3;font-size:var(--text-compact);margin-bottom:6px';
  help.textContent = joints.length
    ? t('subasm.previewSlidersHelp')
    : t('subasm.previewSlidersEmpty');
  card.appendChild(help);
  for (const { row, joint } of joints) {
    const [lo, hi] = _jointLimits(joint);
    const um = _jointUnit(joint.jointType);
    const fmtDisp = v => {
      let d = um.toDisp(Number(v) || 0);
      if (Object.is(d, -0) || Math.abs(d) < Math.pow(10, -um.dec) / 2) { d = 0; }
      return d.toFixed(um.dec) + um.unit;
    };
    const item = document.createElement('div');
    item.style.cssText = 'margin-top:6px';
    const label = row.child || jointLinkOf(joint, 'child') || joint.name;
    const source = row.source_joint || '';
    const previewName = joint.name;
    const nativeStep = nativeSliderStep(um);
    item.innerHTML =
      `<div class="row1">` +
      `<span class="caret">·</span>` +
      `<span class="jname" title="${htmlEsc(previewName)}">` +
      `${htmlEsc(label)}</span>` +
      `<span class="jtype">${htmlEsc(joint.jointType)}</span>` +
      `<span class="jval" data-session>${htmlEsc(fmtDisp(Number(joint.angle) || 0))}</span>` +
      `</div>` +
      `<div style="color:#6b7480;font-size:var(--text-tiny);overflow:hidden;` +
      `text-overflow:ellipsis;white-space:nowrap;margin-left:17px">` +
      `${htmlEsc('preview: ' + previewName)}` +
      `${source ? htmlEsc(' / source: ' + source) : ''}</div>` +
      `<div class="jslider" style="margin-left:17px">` +
      `<input type="range" min="${lo}" max="${hi}" step="any" ` +
      `value="${Number(joint.angle) || 0}"></div>`;
    const slider = item.querySelector('input[type=range]');
    const val = item.querySelector('.jval');
    wireJointSliderKeys(slider, nativeStep, v => previewJoint(joint.name, v));
    slider.addEventListener('input', () => {
      previewJoint(joint.name, parseFloat(slider.value));
    });
    item.querySelector('.jname')?.addEventListener('click', () => {
      const child = jointLinkOf(joint, 'child') || row.child;
      if (child && viewer.robot?.links?.[child]) { selectLink(child); }
    });
    rows.set(joint.name, {
      joint, row: item, slider, val, fmtDisp,
      child: jointLinkOf(joint, 'child') || row.child,
    });
    // a rebuilt list keeps the selected link's row marked
    item.classList.toggle('selected', !!selectionState.selectedLink
      && rows.get(joint.name).child === selectionState.selectedLink);
    card.appendChild(item);
  }
  return card;
}

async function renderSubassemblyTreeRows(robot, movable) {
  const req = ++treeState.subasmTreeRequest;
  rows.clear();
  jointsEl.innerHTML = `<div class="joint" style="color:#8a93a3">` +
    `${t('tree.subasmLoading')}</div>`;
  const countEl = document.getElementById('jfiltercount');
  if (countEl) { countEl.textContent = ''; }
  try {
    const resp = await fetch('/api/collapse_preview' + variantQuery());
    const r = await resp.json();
    if (req !== treeState.subasmTreeRequest || !showingPreviewTree()) {
      return;
    }
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    const q = treeState.jointFilter.trim().toLowerCase();
    const allRows = r.tree_rows || [];
    const treeRows = q ? allRows.filter(row =>
      [row.link, row.joint, row.source_joint, row.joint_type]
        .some(x => String(x || '').toLowerCase().includes(q))) : allRows;
    jointsEl.innerHTML = '';
    if (countEl) {
      countEl.textContent = q
        ? t('jfilter.count', { n: treeRows.length, total: allRows.length })
        : t('tree.subasmCount', { n: treeRows.length });
    }
    // every editable decision (and the issues they resolve) lives in the
    // docked sub-assembly card; the tree only shows the resulting tree and
    // points there when something still needs a decision
    const issueCount = (r.validation?.issues || []).length;
    if (issueCount) {
      const pointer = document.createElement('div');
      pointer.className = 'joint subasm-issues-pointer';
      pointer.style.cssText = 'color:#f0d49a;font-size:var(--text-compact);cursor:pointer';
      pointer.title = t('tree.subasmIssuesPointerTitle');
      pointer.textContent = t('tree.subasmIssuesPointer', { n: issueCount });
      pointer.addEventListener('click', () => openSubassemblyPreview());
      jointsEl.appendChild(pointer);
    }
    const previewSliders = collapsedPreviewSlidersHtml(r.collapse_plan);
    if (previewSliders) {
      jointsEl.appendChild(previewSliders);
    }
    const hint = document.createElement('div');
    hint.className = 'joint';
    hint.style.cssText = 'color:#8a93a3;font-size:var(--text-compact)';
    hint.textContent = t('tree.subasmReadonly');
    jointsEl.appendChild(hint);
    for (const row of treeRows) {
      const el = document.createElement('div');
      el.className = 'joint subasmrow';
      el.dataset.link = row.link;
      el.style.marginLeft = (Math.max(0, Number(row.depth || 0)) * 14) + 'px';
      const marker = row.root ? '⌂' : '·';
      const memberLinks = row.member_links || [];
      const collapsedTag = row.collapsed
        ? `<span class="jtype" style="background:#4b3d24;color:#d6b36b">` +
          `${t('subasm.collapsedTag')}</span>` +
          `<span style="color:#6b7480;font-size:var(--text-tiny)">` +
          `${t('tree.memberCount', { n: memberLinks.length })}</span>`
        : '';
      const title = row.collapsed
        ? `${row.link}\n${memberLinks.join('\n')}` : row.link;
      el.innerHTML =
        `<div class="row1">` +
        `<span class="caret">${marker}</span>` +
        `<span class="jname" title="${htmlEsc(title)}">${htmlEsc(row.link)}` +
        `</span>` +
        collapsedTag +
        `<span class="jtype">${htmlEsc(row.joint_type || '')}</span>` +
        `<span style="color:#6b7480;font-size:var(--text-tiny);overflow:hidden;` +
        `text-overflow:ellipsis;white-space:nowrap">` +
        `${htmlEsc(row.joint || '')}</span>` +
        `</div>`;
      const visibleLinks = previewTreeLinkSet(row);
      if (visibleLinks.length) {
        el.querySelector('.jname').style.cursor = 'pointer';
        el.querySelector('.jname').addEventListener('click', () =>
          selectLink(visibleLinks[0]));
        el.addEventListener('mouseenter', () => highlightPreviewTreeRow(row, true));
        el.addEventListener('mouseleave', () => highlightPreviewTreeRow(row, false));
      }
      jointsEl.appendChild(el);
    }
  } catch (e) {
    if (req !== treeState.subasmTreeRequest || !showingPreviewTree()) {
      return;
    }
    jointsEl.innerHTML = `<div class="joint" style="color:#ffb4b4">` +
      `${htmlEsc(t('tree.subasmUnavailable', { e: e.message ?? e }))}</div>`;
    if (countEl) { countEl.textContent = ''; }
  }
  return movable;
}

// how likely a motor turns a movable joint, likeliest first
// (exporter.model.review_joint_drives)
const DRIVE_ORDER = ['motor', 'authored', 'unknown', 'shaft', 'free', 'hardware'];

// one glyph per class, so the link name keeps the row's width; the title
// carries the class and the reason
const DRIVE_GLYPH = { motor: '⚙', authored: '✎', unknown: '?', shaft: '·',
                      free: '·', hardware: '·' };

// a name cut short to fit keeps its instance number (`M2x4_low…_13`)
function numberedNameHtml(name) {
  const [, start, number] = name.match(/^(.*?)([_-]\d+)?$/);
  return `<span class="nstart">${htmlEsc(start)}</span><span>${number ?? ''}</span>`;
}

function driveTagHtml(child, isMov) {
  const meta = packageState.compMeta[child];
  // the grouped view says the class in each group's header
  if (!isMov || !meta?.joint_drive || treeState.jointDriveView) { return ''; }
  const d = meta.joint_drive;
  return `<span class="drvtag d-${escAttr(d)}" title="${escAttr(t('drive.' + d))}` +
    `&#10;${escAttr(meta.joint_drive_why || '')}">${DRIVE_GLYPH[d] ?? '·'}</span>`;
}

// `keepPicks`: a fold or unfold only, so what the user ticked stays ticked
export function buildJointRows(robot, { keepPicks = false } = {}) {
  readPrefs();
  const picks = keepPicks ? pickedJoints().map(p => p.joint.name) : [];
  const movable = keepPanelState(jointsEl, () => renderJointRows(robot));
  restorePicks(picks);
  return movable;
}

function renderJointRows(robot) {
  jointsEl.innerHTML = '';
  rows.clear();
  syncTreeModeControls();
  // the child/parent link of a joint, read off its URDF node.  buildPlayRows
  // and the rename list each declare their own copy; this one was MISSING, so
  // the name filter below threw ReferenceError -- silently, because that path
  // only runs once the user types something into #jfilter.
  const linkOf = (j, tag) => [...(j.urdfNode?.children ?? [])]
    .find(el => el.tagName === tag)?.getAttribute('link') ?? '';
  const movable = Object.values(robot?.joints ?? {})
    .filter(j => j.jointType !== 'fixed').length;
  if (showingPreviewTree()) {
    renderSubassemblyTreeRows(robot, movable);
    return movable;
  }
  ++treeState.subasmTreeRequest;
  const byParent = new Map();
  const childLinks = new Set();
  for (const j of Object.values(robot.joints)) {
    const p = jointLinkOf(j, 'parent') || (j.parent?.name ?? '');
    childLinks.add(jointLinkOf(j, 'child'));
    if (!byParent.has(p)) { byParent.set(p, []); }
    byParent.get(p).push(j);
  }
  byParent.forEach(list => list.sort(
    (a, b) => jointLinkOf(a, 'child').localeCompare(jointLinkOf(b, 'child'))));
  const roots = Object.keys(robot.links)
    .filter(n => !childLinks.has(n));
  function jointRow(j, depth, flat, label = null) {
    const isMimic = !!j.mimicJoint;
    const isMov = isSingleDof(j.jointType);
    const parent = jointLinkOf(j, 'parent');
    const child = jointLinkOf(j, 'child');
    const kids = byParent.get(child) ?? [];
    const row = document.createElement('div');
    row.className = 'joint';
    row.dataset.link = child;
    row.style.marginLeft = (depth * 14) + 'px';
    // the slider's range is the one the viewer clamps to (_jointLimits)
    const [lo, hi] = _jointLimits(j);
    // show the angle in DEGREES (mm for a slide), and draw ruler ticks at the
    // cardinal values (0, ±45, ±90 …) inside the range so the slider can be
    // eyeballed to a round angle.
    const um = _jointUnit(j.jointType);
    const fmtDisp = v => {
      let d = um.toDisp(v);
      if (Object.is(d, -0) || Math.abs(d) < Math.pow(10, -um.dec) / 2) { d = 0; }
      return d.toFixed(um.dec) + um.unit;
    };
    const dLo = um.toDisp(lo), dHi = um.toDisp(hi);
    const tickDisp = um.pris ? [dLo, 0, dHi]
      : [-180, -135, -90, -45, 0, 45, 90, 135, 180];
    const ticks = [...new Set(tickDisp
      .filter(d => d >= dLo - 1e-6 && d <= dHi + 1e-6)
      .map(d => Math.round(d * 1e4) / 1e4))].sort((a, b) => a - b);
    // guide marks (label + tick) at the round values, positioned along the
    // track -- a visible version of an <input list> ruler (Chrome draws that one
    // almost invisibly).  cardinal angles get a label; ±45/±135 stay tick-only
    // so a tight row doesn't get crowded.
    const span = (dHi - dLo) || 1;
    const labelAt = d => um.pris || d === 0 || Math.abs(d) === 90
      || Math.abs(d) === 180 || d === dLo || d === dHi;
    // place each tick at the THUMB CENTRE for its value: the thumb centre travels
    // from thumb/2 to width-thumb/2, so left = f*100% + (0.5-f)*thumb  (the 12px
    // must match --thumb in the CSS).  This is what makes the marks line up
    // exactly under the thumb so the magnet feels snug.
    const THUMB = 12;
    const tickBar = (isMov && !isMimic && ticks.length)
      ? `<div class="jticks">` + ticks.map(d => {
          const f = (d - dLo) / span;                  // 0..1 along the track
          const off = ((0.5 - f) * THUMB).toFixed(2);  // thumb-inset compensation
          return `<span class="jtick${d === 0 ? ' zero' : ''}" ` +
            `style="left:calc(${(f * 100).toFixed(3)}% + ${off}px)">` +
            (labelAt(d) ? `<i>${d}${um.unit}</i>` : '') + `</span>`;
        }).join('') + `</div>` : '';
    row.innerHTML =
      `<div class="row1">` +
      `<span class="caret">${(!flat && kids.length)
        ? (collapsed.has(child) ? '▸' : '▾') : '·'}</span>` +
      `<input type="checkbox" class="pick" data-session>` +
      `<span class="jname" title="${t('row.jnameTitle',
        { name: j.name, parent, child })}">` +
      `${label === null ? htmlEsc(child) : numberedNameHtml(label)}</span>` +
      (isMimic ? `<span class="mimictag">mimic</span>` : '') +
      driveTagHtml(child, isMov) +
      (!isMimic && jointRangeUnset(j)
        ? `<span class="norangetag" title="${escAttr(t('row.noRange'))}">⚠</span>` : '') +
      (packageState.massOnlyLinks.has(child) ? `<span class="motag">mass</span>` : '') +
      (packageState.compMeta[child]?.frame_only
        ? `<span class="frameonlytag">frame</span>` : '') +
      // the classifier's own reason, and a badge when it is one of the
      // guesses worth checking (the server decides -- _JOINT_ATTENTION)
      (packageState.compMeta[child]?.joint_attention
        ? `<span class="chktag" title="${escAttr(packageState.compMeta[child].joint_attention)}` +
          `&#10;&#10;${escAttr(packageState.compMeta[child].joint_note)}` +
          `&#10;&#10;${escAttr(t('row.chkHint'))}">?</span>`
        : (packageState.compMeta[child]?.joint_reviewed
            ? `<span class="chktag done" title="${escAttr(t('row.chkDone'))}` +
              `&#10;&#10;${escAttr(packageState.compMeta[child].joint_note)}">✓</span>`
            : '')) +
      // a mass-only link reads as 'mass_only' (its joint is fixed underneath);
      // picking any real type clears the flag, picking mass_only sets it
      `<select class="jtypesel t-${packageState.massOnlyLinks.has(child)
        ? 'mass_only' : j.jointType}" title="${escAttr(typeLabel(
        packageState.massOnlyLinks.has(child) ? 'mass_only' : j.jointType))}">` +
      typeOptionsHtml(packageState.massOnlyLinks.has(child) ? 'mass_only' : j.jointType,
                      typeShortLabel) +
      `</select>` +
      `<span class="jval" data-session>${isMov ? fmtDisp(Number(j.angle)) : ''}</span>` +
      // export this link's shape + weight?  Unchecked = a CAD-only part
      // (dummy axis): the link stays, but exports as a bare frame.  CAD
      // packages only -- a URDF-input link has no graph component behind it.
      (urdfInputMode()
        ? ''
        : `<input type="checkbox" class="geo"` +
          `${packageState.compMeta[child]?.frame_only ? '' : ' checked'} ` +
          `title="${escAttr(t('row.geoTitle'))}">`) +
      // a mass-only / frame-only link has no geometry to hide/show
      `<button class="eye${hiddenLinks.has(child) ? ' off' : ''}" data-session ` +
      (packageState.massOnlyLinks.has(child)
        ? `disabled title="${t('row.eyeMassOnly')}"`
        : packageState.compMeta[child]?.frame_only
          ? `disabled title="${t('row.eyeFrameOnly')}"`
          : `title="${t('row.eyeTitle')}"`) + `>👁</button>` +
      `<button class="mkroot" title="${t('row.mkrootTitle')}">⌂</button>` +
      `</div>` +
      (isMov && !isMimic
        ? `<div class="jslider">` +
          `<input type="range" min="${lo}" max="${hi}" step="any" ` +
          `value="${Number(j.angle)}">` + tickBar + `</div>` : '');
    const slider = row.querySelector('input[type=range]');
    if (slider) {
      // magnetic snap: when the thumb lands within a small tolerance of a guide
      // mark (0, ±45, ±90 …) stick to that exact round value.  For a finer value
      // inside the snap zone, use the in-viewer panel's number field.
      const snapTol = um.pris ? 2 : 8;            // display units (mm / °)
      wireJointSliderKeys(slider, nativeSliderStep(um), v => previewJoint(j.name, v));
      slider.addEventListener('input', () => {
        const v = slider.valueAsNumber;
        if (v === lo || v === hi) { previewJoint(j.name, v); return; }
        const d = um.toDisp(v);
        let best = null, bd = snapTol;
        for (const td of ticks) {
          const dist = Math.abs(td - d);
          if (dist <= bd) { bd = dist; best = td; }
        }
        const snapped = best === null ? v : um.toNat(best);
        previewJoint(j.name, Math.min(hi, Math.max(lo, snapped)));
      });
    }
    const rec = { joint: j, row, parent, child,
                  // origType is the DISPLAYED type so the change handler fires
                  // correctly when toggling mass-only on/off (its joint is fixed)
                  origType: packageState.massOnlyLinks.has(child) ? 'mass_only' : j.jointType,
                  typeSel: row.querySelector('.jtypesel'),
                  pick: row.querySelector('.pick'),
                  slider, val: row.querySelector('.jval'), fmtDisp };
    rec.typeSel.addEventListener('change', () => {
      const t = rec.typeSel.value;
      rec.typeSel.className = 'jtypesel t-' + t;
      rec.typeSel.title = typeLabel(t);
      if (t !== rec.origType) {           // apply instantly -- no Apply button
        applyTypeChanges([{ name: rec.joint.name, parent: rec.parent,
                            child: rec.child, type: t }]);
      }
    });
    const chk = row.querySelector('.chktag');
    if (chk) {
      chk.addEventListener('click', async ev => {
        ev.stopPropagation();
        const on = !packageState.compMeta[child]?.joint_reviewed;
        // acknowledgement only -- it changes nothing about the model, so
        // there is no rebuild (same contract as /api/set_mass_reviewed)
        await queueEdit(async post => {
          await post('/api/set_joint_reviewed', { link: child, reviewed: on });
          await refreshCompMeta();          // redraws the rows itself
        });
      });
    }
    const geo = row.querySelector('.geo');
    if (geo) {
      geo.addEventListener('click', ev => ev.stopPropagation());  // not a row click
      geo.addEventListener('change', ev => {
        const frameOnly = !ev.target.checked;
        applyLinkEdit(
          postArgs('/api/set_frame_only', { link: child, on: frameOnly }),
          { rebuild: true,
            okMsg: t(frameOnly ? 'row.frameOnlyOn' : 'row.frameOnlyOff',
                     { name: child }) });
      });
    }
    gateControl(row.querySelector('.mkroot'), 'set_base');
    row.querySelector('.mkroot').addEventListener('click',
      () => reRoot(child));
    row.classList.toggle('hiddenlink', hiddenLinks.has(child));
    row.querySelector('.eye').addEventListener('click', ev => {
      ev.stopPropagation();
      toggleLinkVisible(child, row);
    });
    // clicking the link NAME selects it (same as clicking the part in 3D);
    // double-clicking renames the link
    const jnameEl = row.querySelector('.jname');
    jnameEl.style.cursor = 'pointer';
    jnameEl.addEventListener('click', () => selectLink(child));
    attachInlineRename(jnameEl, 'link', () => child);
    row.addEventListener('mouseenter', () => {
      highlightJoint(j.name, true);
      highlightLink(child, true);
    });
    row.addEventListener('mouseleave', () => {
      highlightJoint(j.name, false);
      highlightLink(child, false);
    });
    rows.set(j.name, rec);
    // a rebuilt list keeps the selected link's row marked
    row.classList.toggle('selected', !!child && child === selectionState.selectedLink);
    jointsEl.appendChild(row);
    const caret = row.querySelector('.caret');
    if (!flat && kids.length) {
      caret.style.cursor = 'pointer';
      caret.addEventListener('click', () => {
        collapsed.has(child) ? collapsed.delete(child)
                             : collapsed.add(child);
        buildJointRows(robot, { keepPicks: true });   // re-render with new fold state
      });
    }
    if (!flat && !collapsed.has(child)) {
      for (const k of kids) { jointRow(k, depth + 1); }
    }
  }

  // filtered mode: drop the tree + root heads, render a FLAT list of just the
  // joints whose child-link or joint name matches the substring.  `rows` then
  // holds exactly the matches, so select-all / Set / Delete scope to them.
  const q = treeState.jointFilter.trim().toLowerCase();
  const countEl = document.getElementById('jfiltercount');
  // "needs check": the joints the server flagged as guesses
  const flagged = Object.values(robot?.joints ?? {}).filter(
    j => packageState.compMeta[linkOf(j, 'child')]?.joint_attention);
  // "by motor": every movable joint, grouped by how likely a motor turns it
  const movJoints = Object.values(robot?.joints ?? {})
    .filter(j => j.jointType !== 'fixed' && !j.mimicJoint);
  const drvOf = j => packageState.compMeta[linkOf(j, 'child')]?.joint_drive;
  const drvBtn = document.getElementById('jdriveview');
  const hasDrive = movJoints.some(drvOf);
  if (drvBtn) {
    drvBtn.style.display = movJoints.length ? '' : 'none';
    drvBtn.style.opacity = treeState.jointDriveView ? '1' : '.6';
  }
  if (treeState.jointDriveView) {
    if (countEl) { countEl.textContent = ''; }
    if (!hasDrive) {
      const msg = document.createElement('div');
      msg.className = 'drvhead';
      msg.textContent = t('drive.none');
      jointsEl.appendChild(msg);
      return movable;
    }
    for (const d of DRIVE_ORDER) {
      const group = movJoints.filter(j => drvOf(j) === d)
        .sort((a, b) => linkOf(a, 'child').localeCompare(linkOf(b, 'child')));
      if (!group.length) { continue; }
      const head = document.createElement('div');
      head.className = 'drvhead d-' + d;
      head.innerHTML = `<b>${htmlEsc(t('drive.' + d))} (${group.length})</b>` +
        `<span class="drvhelp">${htmlEsc(t('drive.' + d + 'Help'))}</span>` +
        `<button title="${escAttr(t('drive.pickGroupTitle'))}">` +
        `${htmlEsc(t('drive.pickGroup'))}</button>`;
      jointsEl.appendChild(head);
      const names = group.map(j => j.name);
      for (const j of group) { jointRow(j, 0, true); }
      head.querySelector('button').addEventListener('click', () => {
        for (const n of names) {
          const r = rows.get(n);
          if (r) { r.pick.checked = true; }
        }
        updatePickCount();
      });
    }
    return movable;
  }
  const chkBtn = document.getElementById('jcheckonly');
  if (chkBtn) {
    chkBtn.style.display = flagged.length ? '' : 'none';
    chkBtn.textContent = t('jfilter.checkCount', { n: flagged.length });
    chkBtn.style.opacity = treeState.jointCheckOnly ? '1' : '.55';
  }
  if (treeState.jointCheckOnly && flagged.length) {
    for (const j of flagged.sort(
        (a, b) => linkOf(a, 'child').localeCompare(linkOf(b, 'child')))) {
      jointRow(j, 0, true);
    }
    if (countEl) { countEl.textContent = ''; }
    return movable;
  }
  if (effectiveTreeViewMode() === 'subassembly') {
    renderRootHeads(roots);
    renderCadGroups(q);
    return movable;
  }
  if (q) {
    const matches = Object.values(robot.joints)
      .filter(j => linkOf(j, 'child').toLowerCase().includes(q)
                || j.name.toLowerCase().includes(q))
      .sort((a, b) => linkOf(a, 'child').localeCompare(linkOf(b, 'child')));
    for (const j of matches) { jointRow(j, 0, true); }
    if (countEl) {
      countEl.textContent = t('jfilter.count',
        { n: matches.length, total: Object.keys(robot.joints).length });
    }
    return movable;
  }
  if (countEl) { countEl.textContent = ''; }
  renderRootHeads(roots, true);
  return movable;

  // the CAD assembly view: one header row per sub-assembly instance, nested
  // as in the FeatureManager tree; link rows keep their controls and are
  // indented by kinematic depth inside their group
  function renderCadGroups(q) {
    const layout = cadLayout(robot);
    const nLinks = Object.keys(robot.links).length;
    const jointOf = new Map(Object.values(robot.joints)
      .map(j => [jointLinkOf(j, 'child'), j]));
    const hide = hideFrames();
    const meta = packageState.compMeta;
    const match = link => {
      const j = jointOf.get(link);
      return [link, j?.name, (meta[link]?.cad_path || []).join('/')]
        .some(x => String(x || '').toLowerCase().includes(q));
    };
    const shown = q ? new Set(Object.keys(robot.links).filter(match)) : null;
    const visible = link => (shown ? shown.has(link) : true);
    const has = g => groupLinks(g).some(visible);
    if (countEl) {
      countEl.textContent = q
        ? t('jfilter.count', { n: [...shown].filter(link => jointOf.has(link)).length,
                               total: jointOf.size })
        : '';
    }
    const header = (key, label, title, depth, open, links) => {
      const el = document.createElement('div');
      el.className = 'cadgroup';
      el.dataset.groupKey = key;
      el.dataset.depth = String(depth);
      el.dataset.open = open ? '1' : '0';
      el.style.marginLeft = (depth * 14) + 'px';
      el.innerHTML = `<div class="row1">` +
        `<span class="caret">${open ? '▾' : '▸'}</span>` +
        `<span class="gname" title="${escAttr(title)}">${htmlEsc(label)}</span>` +
        `<span class="gcount">${links.length}</span></div>`;
      if (!q) {                         // a search shows every match unfolded
        const caret = el.querySelector('.caret');
        caret.style.cursor = 'pointer';
        caret.addEventListener('click', ev => {
          ev.stopPropagation();
          setOpen(key, !open);
          buildJointRows(robot, { keepPicks: true });
        });
      }
      el.querySelector('.gname').addEventListener('click', () => {
        // a group header selects every link inside it (the same set as a
        // box selection: tinted in 3D, bulk bar for type / colour / density)
        clearBoxSelection();
        selectLink(null);
        selectLinksByName(links);
        log(t('tree.groupSelected', { name: label, n: links.length }));
      });
      el.addEventListener('mouseenter', () => {
        for (const l of links) { highlightLink(l, true); }
      });
      el.addEventListener('mouseleave', () => {
        for (const l of links) { highlightLink(l, false); }
      });
      jointsEl.appendChild(el);
    };
    const linkRows = (list, key, depth) => {
      const inGroup = new Set(list);
      // the headers above already show the path the names of the rows start with
      const labels = shortNames(list);
      const kdepth = new Map();
      for (const link of list) {
        const p = layout.parentOf.get(link);
        kdepth.set(link, inGroup.has(p) ? (kdepth.get(p) ?? 0) + 1 : 0);
        if (!visible(link)) { continue; }
        const j = jointOf.get(link);
        if (!j) { continue; }
        jointRow(j, depth + kdepth.get(link), true, labels.get(link));
        const rec = rows.get(j.name);
        if (rec) { rec.row.dataset.group = key; }
      }
    };
    const renderGroup = g => {
      const depth = g.key ? g.depth + 1 : 0;   // rows sit one level below
      if (g.key) {
        if (!has(g)) { return; }
        const open = q ? true : isOpen(g.key, nLinks);
        header(g.key, g.name,
               t('tree.groupTitle', { path: g.key, n: g.total }),
               g.depth, open, groupLinks(g));
        if (!open) { return; }
      }
      for (const k of g.kids) { renderGroup(k); }
      linkRows(g.links, g.key, depth);
      const frames = g.frames.filter(visible);
      if (!frames.length || (hide && !q)) { return; }
      if (!g.links.length && !g.kids.length) {
        linkRows(g.frames, g.key, depth);
        return;
      }
      const fk = g.key + '#frames';
      const open = q ? true : isOpen(fk, nLinks);
      header(fk, t('tree.framesGroup', { n: g.frames.length }),
             t('tree.groupTitle', { path: g.key || '/', n: g.frames.length }),
             depth, open, g.frames);
      if (open) { linkRows(g.frames, g.key, depth + 1); }
    };
    renderGroup(layout.top);
    syncCadTools(true, !q);
  }

  function renderRootHeads(rootList, withKids = false) {
  for (const rootName of rootList.sort()) {
    const head = document.createElement('div');
    head.className = 'joint root';
    head.dataset.link = rootName;
    head.innerHTML = `<div class="row1"><span class="caret">⌂</span>` +
      `<span class="jname" style="color:#fff;font-weight:bold;` +
      `cursor:pointer" title="${t('row.rootLinkTitle')}">${rootName}</span>` +
      `<span class="rootcomp" style="color:#6b7480;font-size:var(--text-tiny);` +
      `overflow:hidden;text-overflow:ellipsis;white-space:nowrap">` +
      `${htmlEsc(rootCompLabel(rootName))}</span>` +
      `<span class="jtype" style="background:#2d4a35;color:#8fd99f">root` +
      `</span>` +
      (packageState.compMeta[rootName]?.frame_only
        ? `<span class="frameonlytag">frame</span>` : '') +
      // same "export shape + weight" switch as the joint rows below
      (urdfInputMode()
        ? ''
        : `<input type="checkbox" class="geo"` +
          `${packageState.compMeta[rootName]?.frame_only ? '' : ' checked'} ` +
          `title="${escAttr(t('row.geoTitle'))}">`) +
      `<button class="eye${hiddenLinks.has(rootName) ? ' off' : ''}" data-session ` +
      (packageState.compMeta[rootName]?.frame_only
        ? `disabled title="${t('row.eyeFrameOnly')}"`
        : `title="${t('row.eyeTitle')}"`) + `>👁</button></div>`;
    head.classList.toggle('hiddenlink', hiddenLinks.has(rootName));
    head.querySelector('.eye').addEventListener('click', ev => {
      ev.stopPropagation();
      toggleLinkVisible(rootName, head);
    });
    const rootGeo = head.querySelector('.geo');
    if (rootGeo) {
      rootGeo.addEventListener('click', ev => ev.stopPropagation());
      rootGeo.addEventListener('change', ev => {
        const frameOnly = !ev.target.checked;
        applyLinkEdit(
          postArgs('/api/set_frame_only', { link: rootName, on: frameOnly }),
          { rebuild: true,
            okMsg: t(frameOnly ? 'row.frameOnlyOn' : 'row.frameOnlyOff',
                     { name: rootName }) });
      });
    }
    const rootNameEl = head.querySelector('.jname');
    rootNameEl.addEventListener('click', () => selectLink(rootName));
    attachInlineRename(rootNameEl, 'link', () => rootName);
    head.addEventListener('mouseenter',
      () => highlightLink(rootName, true));
    head.addEventListener('mouseleave',
      () => highlightLink(rootName, false));
    jointsEl.appendChild(head);
    if (withKids) {
      for (const j of byParent.get(rootName) ?? []) { jointRow(j, 1); }
    }
  }
  }
}

// the one rule for the root row's component label: the row of the robot's
// own root link (whatever it is called) says which component it is
// (packageState.rootBaseName, the package's `base`); other rows say nothing
export function rootCompLabel(rootName) {
  const robot = viewer.robot;
  const isRoot = !!robot && robot.links?.[rootName] === robot;
  return isRoot && packageState.rootBaseName
    ? `= ${packageState.rootBaseName}` : '';
}

// write rootCompLabel into the drawn root rows (after rootBaseName changed)
export function refreshRootCompLabels() {
  for (const rc of jointsEl.querySelectorAll('.joint.root .rootcomp')) {
    rc.textContent = rootCompLabel(rc.closest('.joint.root').dataset.link);
  }
}
