import { restoreTreeViewMode } from './cad-tree.js';
import { viewer } from './dom.js';
import { loadRobot } from './load.js';
import { refreshHistory } from './root-frame.js';
import { op } from './session-log.js';
import { packageState, treeState } from './state.js';
import {
  applyCollapsedPreviewChoices, bindCollapsedJointAxisChoices,
  bindJointTypeChoices, bindSubassemblyDriverJointChoices,
  bindSubassemblyFrameChoices, bindSubassemblyParentChoices,
  cardNames, collapsedJointAxisChoicesHtml, detailsHtml, dockPanelBelowViews,
  driverJointChoicesHtml, edgeHtml, edgeText, htmlEsc, jointTypeChoicesHtml,
  nameHtml, optionHtml, parentChoicesHtml, shortName,
  subassemblyFrameChoicesHtml, validationIssuesHtml, variantQuery, withVariant,
} from './subassembly-choices.js';
import { buildJointRows, effectiveTreeViewMode } from './tree.js';
function cycleBreakChoicesHtml(cycleChoices, nm) {
  const choices = (cycleChoices || []).filter(c =>
    (c.candidates || []).length || c.selected_source_joint);
  if (!choices.length) { return ''; }
  const rows = choices.map((c, i) => {
    const selected = c.selected_source_joint || '';
    const stale = !!c.stale;
    const seen = new Set();
    const opts = [`<option value=""${selected ? '' : ' selected'}>` +
      `${tKeyword('subasm.cycleBreakAuto', 'auto')}</option>`].concat((c.candidates || [])
      .filter(j => {
        const source = j.source_joint || j.joint || '';
        if (!source || seen.has(source)) { return false; }
        seen.add(source);
        return true;
      }).map(j => {
        const source = j.source_joint || j.joint || '';
        const label = j.parent && j.child
          ? edgeText(nm, j.parent, j.child) : shortName(nm, source);
        const full = j.parent && j.child
          ? `${j.parent} → ${j.child}\n${source}` : source;
        return optionHtml(source, `drop: ${label}`, `drop: ${full}`,
          selected === source);
      })).join('');
    // a stale saved drop needs attention, so it stays in view
    const stalePath = stale
      ? `<div style="color:#d6c18c">${t('subasm.cycleBreakStale')}</div>` : '';
    const path = stale ? '' : `<div style="color:#6b7480">links: ` +
      `${(c.links || []).map(l => nameHtml(nm, l)).join(' → ')}</div>`;
    const joints = (c.candidates || []).map(j => {
      const source = j.source_joint || j.joint || '';
      const edge = j.parent && j.child ? edgeHtml(nm, j.parent, j.child) : '';
      return `<div style="color:#6b7480">${nameHtml(nm, source)}` +
        `${edge ? `: ${edge}` : ''}</div>`;
    }).join('');
    return `<div class="subasm-grid" style="display:grid;` +
      `grid-template-columns:minmax(0,0.6fr) minmax(0,1.8fr);` +
      `gap:6px;align-items:start;margin-top:5px">` +
      `<div><div style="color:#cfe3ff">${stale ? 'saved drop' : `cycle ${i + 1}`}</div>` +
      stalePath + `</div>` +
      `<div><select class="subasm-cycle-break-choice" ` +
      `data-prev="${htmlEsc(selected)}">` + opts +
      `</select>${detailsHtml(path + joints)}</div></div>`;
  }).join('');
  return `<div style="border:1px solid #5a3940;background:#271e22;` +
    `border-radius:4px;padding:6px 8px;margin:8px 0;font-size:var(--text-compact)">` +
    `<div style="color:#e2a6b1">${t('subasm.cycleBreakChoicesTitle')}</div>` +
    rows + `</div>`;
}

async function setSubassemblyCycleBreakChoice(sourceJoint, previousSourceJoint, ov) {
  const label = sourceJoint || t('subasm.cycleBreakAuto');
  const target = sourceJoint || previousSourceJoint;
  op('subassembly_cycle_break', {
    source_joint: sourceJoint,
    previous_source_joint: previousSourceJoint,
  });
  log(t('subasm.cycleBreakSetting', { sourceJoint: label }));
  try {
    const resp = await fetch('/api/set_subassembly_cycle_break', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(withVariant({
        source_joint: sourceJoint,
        previous_source_joint: previousSourceJoint,
        drop: !!sourceJoint,
      })) });
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    log(t('subasm.cycleBreakSetOk', { sourceJoint: target || label }), 'ok');
    refreshHistory();
    await openSubassemblyPreview(ov);
    if (viewer.robot && effectiveTreeViewMode() === 'subassembly') {
      buildJointRows(viewer.robot);
    }
  } catch (e) {
    log(t('subasm.cycleBreakSetFail', { e: e.message ?? e }), 'err');
    await openSubassemblyPreview(ov);
  }
}

function bindSubassemblyCycleBreakChoices(root, ov) {
  root.querySelectorAll('.subasm-cycle-break-choice').forEach(sel => {
    sel.addEventListener('change', () => {
      const sourceJoint = sel.value;
      const previousSourceJoint = sel.dataset.prev || '';
      root.querySelectorAll('.subasm-cycle-break-choice')
        .forEach(x => { x.disabled = true; });
      setSubassemblyCycleBreakChoice(sourceJoint, previousSourceJoint, ov);
    });
  });
}

async function loadCollapsedPreviewRobot() {
  if (!packageState.currentInfo) { log(t('common.openFirst'), 'wrn'); return; }
  log(t('subasm.previewRobotLoading'));
  try {
    const resp = await fetch('/api/collapsed_preview_urdf' + variantQuery());
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    loadRobot({
      ...packageState.currentInfo,
      name: `${packageState.currentInfo.name} [${r.variant}]`,
      urdf: r.urdf,
    }, {
      keepPose: false,
      previewOnly: true,
      followCamera: true,
      restoreAngles: {},
    });
    log(t('subasm.previewRobotOk'), 'ok');
  } catch (e) {
    log(t('subasm.previewRobotFail', { e: e.message ?? e }), 'err');
  }
}

function loadNormalRobot() {
  if (!packageState.currentInfo) { log(t('common.openFirst'), 'wrn'); return; }
  loadRobot(packageState.currentInfo, { keepPose: false });
  log(t('subasm.normalRobotOk'), 'ok');
}

// the build variant the panel edits: one of the config's `variants:`, or a
// new name (it is saved on the first change)
function variantPickerHtml(r) {
  const names = r.variants || [];
  const opts = names.map(n => `<option value="${htmlEsc(n)}"` +
    `${n === r.variant ? ' selected' : ''}>${htmlEsc(n)}</option>`).join('');
  return `<div style="display:flex;gap:6px;align-items:center;` +
    `margin-bottom:8px;font-size:var(--text-label)">` +
    `<span style="color:#cfe3ff">${htmlEsc(t('subasm.variantLabel'))}</span>` +
    `<select class="subasm-variant">${opts}</select>` +
    `<button class="subasm-variant-new">${htmlEsc(t('subasm.variantNew'))}` +
    `</button></div>`;
}

// the tree panel's sub-assembly view shows the variant the card edits, so a
// switch re-renders both
async function switchVariant(name, ov) {
  const prev = treeState.variant;
  treeState.variant = name;
  if (!await openSubassemblyList(ov)) {
    // refused (e.g. a name whose packages would take another's): stay on
    // the variant the panel was editing
    treeState.variant = prev;
    return;
  }
  if (viewer.robot && effectiveTreeViewMode() === 'subassembly') {
    buildJointRows(viewer.robot);
  }
}

function bindVariantPicker(card, ov) {
  card.querySelector('.subasm-variant')?.addEventListener('change', e => {
    switchVariant(e.target.value, ov);
  });
  card.querySelector('.subasm-variant-new')?.addEventListener('click', () => {
    const name = (prompt(t('subasm.variantNewPrompt')) || '').trim();
    if (!name) { return; }
    switchVariant(name, ov);
  });
}

function pathBase(p) {
  const s = String(p ?? '');
  return s.split(/[\\/]/).pop() || s;
}

function subasmOverrideLabel(v) {
  if (v === 'expand') { return tKeyword('subasm.overrideExpand', 'expand'); }
  if (v === 'no_expand') { return tKeyword('subasm.overrideNoExpand', 'no_expand'); }
  return tKeyword('subasm.overrideAuto', 'auto');
}

async function setSubassemblyMode(name, mode, ov) {
  op('subassembly_mode', { name, mode });
  log(t('subasm.settingPreview', { name, mode }));
  try {
    const resp = await fetch('/api/set_subassembly_mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(withVariant({ name, mode })) });
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    log(t('subasm.setPreviewOk', { name, mode }), 'ok');
    refreshHistory();
    await openSubassemblyList(ov);
    if (viewer.robot && effectiveTreeViewMode() === 'subassembly') {
      buildJointRows(viewer.robot);
    }
  } catch (e) {
    log(t('subasm.setFail', { e: e.message ?? e }), 'err');
    await openSubassemblyList(ov);
  }
}

// resolves true when the card was drawn, false when the server refused
export async function openSubassemblyList(ov) {
  if (!viewer.robot && !packageState.currentInfo) { log(t('common.openFirst'), 'wrn'); return false; }
  document.getElementById('masslist')?.remove();
  if (!ov) { document.getElementById('renamelist')?.remove(); }
  const owned = ov || document.createElement('div');
  // a card closed before the answer arrives (a language switch or undo
  // refreshes the open one) stays closed
  const wasOpen = owned.isConnected;
  owned.id = 'renamelist';
  dockPanelBelowViews(owned);
  try {
    const resp = await fetch('/api/subassemblies' + variantQuery());
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    if (r.variant) { treeState.variant = r.variant; }
    if (wasOpen && !owned.isConnected) { return true; }
    const card = document.createElement('div');
    card.className = 'card subasm-card';
    card.dataset.subasmView = 'list';
    let html =
      '<div style="font-size:var(--text-title);margin-bottom:2px;color:#9fe0a8">' +
      t('subasm.title') + '</div>' +
      '<div style="font-size:var(--text-compact);color:#8a93a3;margin-bottom:8px">' +
      t('subasm.help') + '</div>' + variantPickerHtml(r);
    const rows = r.subassemblies || [];
    if (r.mode === 'urdf') {
      html += '<div style="color:#d6b36b">' + t('subasm.urdfMode') + '</div>';
    } else if (!rows.length) {
      html += '<div style="color:#8a93a3">' + t('subasm.none') + '</div>';
    } else {
      html += '<table class="rntable"><thead><tr><th>' +
        t('subasm.thName') + '</th><th>' + t('subasm.thLink') +
        '</th><th>' + t('subasm.thChildren') + '</th><th>' +
        t('subasm.thEdges') + '</th><th>' + t('subasm.thState') +
        '</th><th>' + t('subasm.thMode') +
        '</th><th>' + t('subasm.thPath') + '</th></tr></thead><tbody>';
      for (const s of rows) {
        const state = s.expanded ? t('subasm.stateExpanded')
                                 : t('subasm.stateKept');
        const col = s.expanded ? '#9fe0a8' : '#d6b36b';
        const modeSource = s.mode_source === 'default'
          ? `, ${t('subasm.modeDefault')}` : '';
        const opt = v => `<option value="${v}"${s.override === v ? ' selected' : ''}>` +
          `${subasmOverrideLabel(v)}</option>`;
        html += `<tr title="${htmlEsc(s.reason)}">` +
          `<td>${htmlEsc(s.name)}</td>` +
          `<td style="color:#cfe3ff">${htmlEsc(s.link_name)}</td>` +
          `<td>${s.children ?? 0}</td>` +
          `<td>${s.internal_edges ?? 0}</td>` +
          `<td><span style="color:${col}">${state}</span>` +
          ` <span style="color:#8a93a3">` +
          `(${subasmOverrideLabel(s.override)}${htmlEsc(modeSource)})</span></td>` +
          `<td><select class="subasm-mode" data-name="${htmlEsc(s.name)}" ` +
          `data-prev="${htmlEsc(s.override)}" data-children="${s.children ?? 0}" ` +
          `data-edges="${s.internal_edges ?? 0}">` +
          opt('auto') + opt('expand') + opt('no_expand') + '</select></td>' +
          `<td title="${htmlEsc(s.path)}">${htmlEsc(pathBase(s.path))}</td></tr>`;
      }
      html += '</tbody></table>';
    }
    card.innerHTML = html;
    const bar = document.createElement('div');
    bar.style.cssText = 'display:flex;gap:8px;margin-top:10px';
    const preview = document.createElement('button');
    preview.textContent = t('subasm.previewBtn');
    preview.addEventListener('click', () => openSubassemblyPreview(owned));
    const close = document.createElement('button');
    close.textContent = t('common.close');
    close.addEventListener('click', () => owned.remove());
    bar.append(preview, close);
    card.appendChild(bar);
    owned.replaceChildren(card);
    bindVariantPicker(card, owned);
    card.querySelectorAll('.subasm-mode').forEach(sel => {
      sel.addEventListener('change', () => {
        const name = sel.dataset.name;
        const mode = sel.value;
        card.querySelectorAll('.subasm-mode').forEach(x => { x.disabled = true; });
        setSubassemblyMode(name, mode, owned);
      });
    });
    if (!owned.parentElement) {
      (document.getElementById('viewer').parentElement || document.body)
        .appendChild(owned);
    }
    return true;
  } catch (e) {
    log(t('subasm.fail', { e: e.message ?? e }), 'err');
    return false;
  }
}

// undo / redo can change what the open card shows (a mode, parent, frame or
// variant edit), so re-fetch the card that is open; none open, nothing to do
function refreshOpenSubassemblyCard() {
  const owned = document.getElementById('renamelist');
  const view = owned?.querySelector('.subasm-card')?.dataset.subasmView;
  if (view === 'list') { openSubassemblyList(owned); }
  if (view === 'preview') { openSubassemblyPreview(owned); }
}
treeState.refreshSubasmCard = refreshOpenSubassemblyCard;

export async function openSubassemblyPreview(ov, preparedPayload = null) {
  if (!viewer.robot && !packageState.currentInfo) { log(t('common.openFirst'), 'wrn'); return; }
  if (!ov) { document.getElementById('masslist')?.remove(); }
  const owned = ov || document.getElementById('renamelist') ||
    document.createElement('div');
  const wasOpen = owned.isConnected;    // see openSubassemblyList
  owned.id = 'renamelist';
  dockPanelBelowViews(owned);
  try {
    let r = preparedPayload;
    if (!r) {
      const resp = await fetch('/api/collapse_preview' + variantQuery());
      r = await resp.json();
      if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    }
    if (r.variant) { treeState.variant = r.variant; }
    if (wasOpen && !owned.isConnected) { return; }
    const card = document.createElement('div');
    card.className = 'card subasm-card';
    card.dataset.subasmView = 'preview';
    const nm = cardNames(r);
    const cc = r.canonical_counts || {};
    const pc = r.preview_counts || {};
    let html =
      '<div style="font-size:var(--text-title);margin-bottom:2px;color:#9fe0a8">' +
      t('subasm.previewTitle') + '</div>' +
      '<div style="font-size:var(--text-compact);color:#8a93a3;margin-bottom:8px">' +
      t('subasm.previewHelp') + '</div>' +
      '<div style="margin-bottom:8px;color:#cfe3ff">' +
      t('subasm.previewCounts', {
        cl: cc.links ?? 0, cj: cc.joints ?? 0,
        pl: pc.links ?? 0, pj: pc.joints ?? 0,
      }) + '</div>' +
      validationIssuesHtml(r.validation, nm) +
      parentChoicesHtml(r.parent_choices, nm) +
      subassemblyFrameChoicesHtml(r.frame_choices, nm) +
      driverJointChoicesHtml(r.driver_joint_choices, nm) +
      collapsedJointAxisChoicesHtml(r.joint_axis_choices, nm) +
      jointTypeChoicesHtml(r.joint_type_choices, nm) +
      cycleBreakChoicesHtml(r.cycle_break_choices, nm);
    const rows = r.collapsed_subassemblies || [];
    if (!rows.length) {
      html += '<div style="color:#8a93a3">' + t('subasm.previewNone') + '</div>';
    } else {
      html += '<table class="rntable"><thead><tr><th>' +
        t('subasm.thName') + '</th><th>' + t('subasm.thLink') +
        '</th><th>' + t('subasm.thMembers') + '</th><th>' +
        t('subasm.thDropped') + '</th><th>' +
        t('subasm.thMode') + '</th></tr></thead><tbody>';
      for (const s of rows) {
        html += `<tr title="${htmlEsc(s.reason)}">` +
          `<td>${nameHtml(nm, s.name)}</td>` +
          `<td style="color:#cfe3ff">${nameHtml(nm, s.link_name)}</td>` +
          `<td>${s.member_links?.length ?? 0}</td>` +
          `<td>${s.internal_joints?.length ?? 0}</td>` +
          `<td>${subasmOverrideLabel(s.override)}</td></tr>`;
      }
      html += '</tbody></table>';
    }
    card.innerHTML = html;
    bindSubassemblyParentChoices(card, owned);
    bindSubassemblyFrameChoices(card, r.frame_choices, nm);
    bindSubassemblyDriverJointChoices(card);
    bindCollapsedJointAxisChoices(card, r.joint_axis_choices, nm);
    bindJointTypeChoices(card);
    bindSubassemblyCycleBreakChoices(card, owned);
    const bar = document.createElement('div');
    bar.style.cssText = 'display:flex;gap:8px;margin-top:10px';
    const back = document.createElement('button');
    back.textContent = t('subasm.backSubasm');
    back.addEventListener('click', () => openSubassemblyList(owned));
    const applyCoordinates = document.createElement('button');
    applyCoordinates.className = 'subasm-preview-apply';
    applyCoordinates.textContent = t('subasm.coordinateApplyBtn');
    applyCoordinates.title = t('subasm.coordinateApplyTitle');
    applyCoordinates.disabled = true;
    applyCoordinates.addEventListener('click', () =>
      applyCollapsedPreviewChoices(card, owned));
    const previewRobot = document.createElement('button');
    previewRobot.className = 'subasm-preview-robot';
    previewRobot.textContent = t('subasm.previewRobotBtn');
    previewRobot.addEventListener('click', () => loadCollapsedPreviewRobot());
    const normalRobot = document.createElement('button');
    normalRobot.textContent = t('subasm.normalRobotBtn');
    normalRobot.addEventListener('click', () => loadNormalRobot());
    const close = document.createElement('button');
    close.textContent = t('common.close');
    close.addEventListener('click', () => owned.remove());
    bar.append(back, applyCoordinates, previewRobot, normalRobot, close);
    card.appendChild(bar);
    owned.replaceChildren(card);
    if (!owned.parentElement) {
      (document.getElementById('viewer').parentElement || document.body)
        .appendChild(owned);
    }
    // the card holds the decisions; the collapsed tree they produce is shown
    // in the tree panel, so bring that into its sub-assembly view
    treeState.treeViewMode = 'subassembly';
    if (viewer.robot) { buildJointRows(viewer.robot); }
    // Other panels can replace this card or remove its container directly.
    const observer = new MutationObserver(() => {
      if (card.isConnected) { return; }
      observer.disconnect();
      if (viewer.robot && !owned.querySelector('[data-subasm-view="preview"]')?.isConnected) {
        restoreTreeViewMode();
        buildJointRows(viewer.robot);
      }
    });
    observer.observe(owned, { childList: true });
    observer.observe(owned.parentElement, { childList: true });
  } catch (e) {
    log(t('subasm.fail', { e: e.message ?? e }), 'err');
  }
}

