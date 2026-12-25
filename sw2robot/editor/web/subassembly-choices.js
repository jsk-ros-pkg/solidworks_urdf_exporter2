import { viewer } from './dom.js';
import { refreshHistory } from './root-frame.js';
import { op } from './session-log.js';
import { treeState } from './state.js';
import { expandedNamesIn, shortNames } from './short-names.js';
import { openSubassemblyPreview } from './subassembly-preview.js';
import { buildJointRows, effectiveTreeViewMode } from './tree.js';
// dock a floating list panel (#renamelist / #masslist) just below the viewer's
// button row (#views), which may wrap to several rows, instead of overlapping it.
// `besideGizmo`: the panel ends left of #navgizmo, so only the row is in its way.
export function dockPanelBelowViews(ov, { besideGizmo = false } = {}) {
  const views = document.getElementById('views');
  const gizmo = document.getElementById('navgizmo');
  const top = document.getElementById('viewwrap').getBoundingClientRect().top;
  const bottom = Math.max(...(besideGizmo ? [views] : [views, gizmo])
    .map(el => el.getBoundingClientRect().bottom - top));
  ov.style.top = `${bottom + 6}px`;
}

// every sub-assembly request names the build variant the panel shows; none
// (before the first answer) lets the server pick the config's first variant
export function variantQuery() {
  return treeState.variant
    ? `?variant=${encodeURIComponent(treeState.variant)}` : '';
}

export function withVariant(body) {
  return treeState.variant ? { ...body, variant: treeState.variant } : body;
}

export function htmlEsc(s) {
  return String(s ?? '').replace(/[&<>"]/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'
  }[c]));
}

// display names for one card: every expanded-model name in the payload maps
// to a short form that is unique across the card (see short-names.js)
export function cardNames(payload) {
  return shortNames(expandedNamesIn(payload));
}

export function shortName(nm, full) {
  return nm?.get(full) ?? String(full ?? '');
}

// a name as it is shown in the card: short text, the full name as a tooltip
export function nameHtml(nm, full) {
  if (!full) { return ''; }
  return `<span class="subasm-name" title="${htmlEsc(full)}">` +
    `${htmlEsc(shortName(nm, full))}</span>`;
}

export function edgeHtml(nm, parent, child) {
  return `${nameHtml(nm, parent)} → ${nameHtml(nm, child)}`;
}

export function edgeText(nm, parent, child) {
  return `${shortName(nm, parent)} → ${shortName(nm, child)}`;
}

// an <option> whose text is shortened; the title keeps the full text
export function optionHtml(value, label, fullLabel, selected, disabled = false) {
  return `<option value="${htmlEsc(value)}"` +
    `${fullLabel && fullLabel !== label ? ` title="${htmlEsc(fullLabel)}"` : ''}` +
    `${selected ? ' selected' : ''}${disabled ? ' disabled' : ''}>` +
    `${htmlEsc(label)}</option>`;
}

// per-row candidate / diagnostic lines, folded away until asked for;
// anything that needs attention is rendered outside this
export function detailsHtml(inner) {
  if (!inner) { return ''; }
  return `<details class="subasm-details"><summary>` +
    `${htmlEsc(t('subasm.details'))}</summary>${inner}</details>`;
}

export function validationIssuesHtml(validation, nm) {
  const issues = validation?.issues || [];
  if (!issues.length) { return ''; }
  function previewList(values, limit = 5) {
    const arr = (values || []).filter(v => v !== null && v !== undefined);
    if (!arr.length) { return ''; }
    const head = arr.slice(0, limit).map(v => nameHtml(nm, v)).join(', ');
    const more = arr.length > limit ? `, +${arr.length - limit} more` : '';
    return head + more;
  }
  function issueDetailHtml(issue) {
    const parts = [];
    const parents = previewList(issue.parents);
    if (parents) {
      parts.push(`<div>candidates: ${parents}</div>`);
    }
    const joints = previewList(issue.source_joints || issue.joints);
    if (joints) {
      parts.push(`<div>joints: ${joints}</div>`);
    }
    const links = previewList(issue.links, 8);
    if (links) {
      parts.push(`<div>links: ${links}</div>`);
    }
    const comps = issue.components || [];
    if (comps.length) {
      const rows = comps.slice(0, 3).map((comp, i) => {
        const label = previewList(comp, 4);
        return `<div>group ${i + 1} (${comp.length}): ${label}</div>`;
      });
      if (comps.length > 3) {
        rows.push(`<div>+${comps.length - 3} groups</div>`);
      }
      parts.push(rows.join(''));
    }
    if (!parts.length) { return ''; }
    return `<div style="color:#c6ad79;margin:2px 0 5px 12px">` +
      detailsHtml(parts.join('')) + `</div>`;
  }
  const rows = issues.slice(0, 6).map(issue =>
    `<div style="margin-top:2px">` +
    `<span style="color:#d6b36b">${htmlEsc(issue.code || 'warning')}</span>` +
    `: ${htmlEsc(issue.message || '')}</div>` +
    issueDetailHtml(issue)).join('');
  const more = issues.length > 6
    ? `<div style="color:#8a93a3;margin-top:2px">+${issues.length - 6}</div>`
    : '';
  return `<div style="border:1px solid #6b5730;background:#2b251b;` +
    `color:#f0d49a;border-radius:4px;padding:6px 8px;margin:8px 0;` +
    `font-size:var(--text-compact)">` +
    `<div>${t('subasm.validationTitle', { n: issues.length })}</div>` +
    rows + more + `</div>`;
}

export function parentChoicesHtml(parentChoices, nm) {
  const choices = (parentChoices || []).filter(c =>
    (c.parents || []).length > 1 || c.selected_parent);
  if (!choices.length) { return ''; }
  const rows = choices.map(c => {
    const selected = c.selected_parent || '';
    const parents = c.parents || [];
    // a saved parent that is no longer a candidate stays shown (and
    // selected) rather than reading as "auto", so picking auto clears it
    const stale = selected && !parents.some(p => p.link === selected)
      ? [optionHtml(selected,
        `${shortName(nm, selected)} (${t('subasm.parentUnavailable')})`,
        `${selected} (${t('subasm.parentUnavailable')})`, true, true)]
      : [];
    const opts = [`<option value=""${selected ? '' : ' selected'}>` +
      `${tKeyword('subasm.parentAuto', 'auto')}</option>`].concat(stale, parents.map(p =>
      optionHtml(p.link, shortName(nm, p.link), p.link, selected === p.link)))
      .join('');
    const joints = (c.parents || []).map(p => {
      const js = (p.joints || []).slice(0, 3).map(j => nameHtml(nm, j)).join(', ');
      const more = (p.joints || []).length > 3
        ? `, +${(p.joints || []).length - 3} more` : '';
      return `<div style="color:#6b7480">${nameHtml(nm, p.link)}: ${js}${more}</div>`;
    }).join('');
    return `<div class="subasm-grid" style="display:grid;` +
      `grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);` +
      `gap:6px;align-items:start;margin-top:5px">` +
      `<div><div style="color:#cfe3ff">${nameHtml(nm, c.subassembly)}</div>` +
      `<div style="color:#6b7480">${nameHtml(nm, c.link_name)}</div></div>` +
      `<div><select class="subasm-parent-choice" ` +
      `data-link="${htmlEsc(c.link_name)}">` +
      opts + `</select>${detailsHtml(joints)}</div></div>`;
  }).join('');
  return `<div style="border:1px solid #3c4654;background:#1f242c;` +
    `border-radius:4px;padding:6px 8px;margin:8px 0;font-size:var(--text-compact)">` +
    `<div style="color:#9fb7de">${t('subasm.parentChoicesTitle')}</div>` +
    rows + `</div>`;
}

async function setSubassemblyParentChoice(link, parent, ov) {
  const label = parent || t('subasm.parentAuto');
  const name = link;
  op('subassembly_parent', { link, parent });
  log(t('subasm.parentSetting', { name, parent: label }));
  try {
    const resp = await fetch('/api/set_subassembly_parent', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(withVariant({ link, parent })) });
    const r = await resp.json();
    if (!resp.ok || r.error) { throw new Error(r.error ?? resp.status); }
    log(t('subasm.parentSetOk', { name, parent: label }), 'ok');
    refreshHistory();
    await openSubassemblyPreview(ov);
    if (viewer.robot && effectiveTreeViewMode() === 'subassembly') {
      buildJointRows(viewer.robot);
    }
  } catch (e) {
    log(t('subasm.parentSetFail', { e: e.message ?? e }), 'err');
    await openSubassemblyPreview(ov);
  }
}

export function bindSubassemblyParentChoices(root, ov) {
  root.querySelectorAll('.subasm-parent-choice').forEach(sel => {
    sel.addEventListener('change', () => {
      const link = sel.dataset.link;
      const parent = sel.value;
      root.querySelectorAll('.subasm-parent-choice')
        .forEach(x => { x.disabled = true; });
      setSubassemblyParentChoice(link, parent, ov);
    });
  });
}

function subassemblyFrameSourceLabel(source) {
  if (source === 'subassembly_coordinate_system') {
    return t('subasm.frameSourceSubassembly');
  }
  if (source === 'top_level_coordinate_system') {
    return t('subasm.frameSourceTop');
  }
  return t('subasm.frameSourceOrigin');
}

function subassemblyFrameSelectionLabel(selection) {
  if (selection === 'manual') { return t('subasm.frameSelectionManual'); }
  if (selection === 'base_link') { return t('subasm.frameSelectionBase'); }
  return t('subasm.frameSelectionAuto');
}

function subassemblyFrameDiagnosticsHtml(choice, nm) {
  const source = choice.selected_frame_source || choice.configured_source ||
    choice.configured_frame_source || 'origin_link';
  const name = choice.selected_frame_name || choice.configured_frame_name ||
    t('subasm.frameAutoRepresentative');
  const selection = choice.selection || choice.frame_selection || 'auto';
  const used = `<div style="color:#a9bdd8">${htmlEsc(t('subasm.frameUsed'))}: ` +
    `<span style="color:#cfe3ff">${nameHtml(nm, name)}</span> ` +
    `<span style="color:#6b7480">(` +
    `${htmlEsc(subassemblyFrameSourceLabel(source))}, ` +
    `${htmlEsc(subassemblyFrameSelectionLabel(selection))})</span></div>`;
  let html = '';
  if (choice.error || choice.frame_error) {
    html += `<div style="color:#d68c8c">` +
      `${htmlEsc(choice.error || choice.frame_error)}</div>`;
  }
  const stale = choice.stale_origin_link || '';
  if (stale) {
    html += `<div style="color:#d68c8c">` +
      `${htmlEsc(t('subasm.originStaleFallback', { link: stale }))}</div>`;
  }
  return html + detailsHtml(used);
}

export function subassemblyFrameChoicesHtml(frameChoices, nm) {
  const choices = frameChoices || [];
  if (!choices.length) { return ''; }
  const rows = choices.map(choice => {
    const source = choice.configured_source || choice.selected_frame_source ||
      'origin_link';
    const origins = choice.origin_links || [];
    const localFrames = choice.subassembly_coordinate_systems || [];
    const topFrames = choice.top_level_coordinate_systems || [];
    const sourceOption = (value, label, available = true) =>
      `<option value="${value}"${source === value ? ' selected' : ''}` +
      `${available ? '' : ' disabled'}>${htmlEsc(label)}` +
      `${available ? '' : ` (${htmlEsc(t('subasm.frameNoneFound'))})`}` +
      `</option>`;
    const sourceOptions = [
      sourceOption('origin_link', t('subasm.frameSourceOrigin')),
      sourceOption('subassembly_coordinate_system',
        t('subasm.frameSourceSubassembly'), localFrames.length > 0),
      sourceOption('top_level_coordinate_system',
        t('subasm.frameSourceTop'), topFrames.length > 0),
    ].join('');

    let candidates = origins;
    let selected = choice.selected_origin_source === 'user' &&
      !choice.stale_origin_link ? (choice.configured_origin_link || '') : '';
    const nameOptions = [];
    if (source === 'origin_link') {
      nameOptions.push(`<option value=""${selected ? '' : ' selected'}>` +
        `${htmlEsc(t('subasm.frameAutoRepresentative'))}</option>`);
    } else {
      candidates = source === 'subassembly_coordinate_system'
        ? localFrames : topFrames;
      selected = choice.configured_frame_name || choice.selected_frame_name || '';
    }
    if (selected && !candidates.includes(selected)) {
      const unavailable = ` (${t('subasm.frameUnavailable')})`;
      nameOptions.push(optionHtml(selected, shortName(nm, selected) + unavailable,
        selected + unavailable, true, true));
    }
    for (const name of candidates) {
      nameOptions.push(optionHtml(name, shortName(nm, name), name,
        selected === name));
    }
    if (!nameOptions.length) {
      nameOptions.push(`<option value="" selected disabled>` +
        `${htmlEsc(t('subasm.frameNoneFound'))}</option>`);
    }
    return `<div class="subasm-frame-row subasm-grid" style="display:grid;` +
      `grid-template-columns:minmax(0,1fr) minmax(0,2fr);` +
      `gap:6px;align-items:start;margin-top:7px">` +
      `<div><div style="color:#cfe3ff">${nameHtml(nm, choice.subassembly)}</div>` +
      `<div style="color:#6b7480">${nameHtml(nm, choice.link_name)}</div></div>` +
      `<div><select class="subasm-frame-source" ` +
      `data-link="${htmlEsc(choice.link_name)}">${sourceOptions}</select> ` +
      `<select class="subasm-frame-name" ` +
      `data-link="${htmlEsc(choice.link_name)}">` +
      `${nameOptions.join('')}</select>` +
      `<div style="margin-top:3px">` +
      `${subassemblyFrameDiagnosticsHtml(choice, nm)}</div></div></div>`;
  }).join('');
  return `<div style="border:1px solid #4d4536;background:#24231d;` +
    `border-radius:4px;padding:6px 8px;margin:8px 0;font-size:var(--text-compact)">` +
    `<div style="color:#d6c18c">${htmlEsc(t('subasm.frameChoicesTitle'))}</div>` +
    `<div style="color:#8a93a3;margin:2px 0 5px">` +
    `${htmlEsc(t('subasm.frameChoicesHelp'))}</div>${rows}</div>`;
}

function markCollapsedPreviewChoicesDirty(root, row) {
  root.dataset.previewChoicesDirty = '1';
  row.dataset.previewChoiceDirty = '1';
  const apply = root.querySelector('.subasm-preview-apply');
  if (apply) { apply.disabled = false; }
  const preview = root.querySelector('.subasm-preview-robot');
  if (preview) { preview.disabled = true; }
}

function replaceSelectOptions(select, rows, selected) {
  select.replaceChildren(...rows.map(row => {
    const option = document.createElement('option');
    option.value = row.value;
    option.textContent = row.label;
    if (row.title && row.title !== row.label) { option.title = row.title; }
    option.disabled = !!row.disabled;
    return option;
  }));
  select.value = selected;
}

function populateSubassemblyFrameName(row, choice, source, preferred, nm) {
  const select = row.querySelector('.subasm-frame-name');
  let candidates = choice.origin_links || [];
  const options = [];
  if (source === 'origin_link') {
    options.push({ value: '', label: t('subasm.frameAutoRepresentative') });
  } else if (source === 'subassembly_coordinate_system') {
    candidates = choice.subassembly_coordinate_systems || [];
  } else {
    candidates = choice.top_level_coordinate_systems || [];
  }
  for (const name of candidates) {
    options.push({ value: name, label: shortName(nm, name), title: name });
  }
  if (!options.length) {
    options.push({ value: '', label: t('subasm.frameNoneFound'), disabled: true });
  }
  const selected = candidates.includes(preferred)
    ? preferred : (source === 'origin_link' ? '' : (candidates[0] || ''));
  replaceSelectOptions(select, options, selected);
  select.disabled = !options.some(option => !option.disabled);
  return selected;
}

export function bindSubassemblyFrameChoices(root, frameChoices, nm) {
  const byLink = new Map((frameChoices || []).map(choice =>
    [choice.link_name, choice]));
  root.querySelectorAll('.subasm-frame-row').forEach(row => {
    const sourceSelect = row.querySelector('.subasm-frame-source');
    const nameSelect = row.querySelector('.subasm-frame-name');
    const link = sourceSelect?.dataset.link || '';
    const choice = byLink.get(link) || {};
    const remembered = new Map([[sourceSelect.value, nameSelect.value]]);
    row.dataset.frameSource = sourceSelect.value;
    sourceSelect.addEventListener('change', () => {
      remembered.set(row.dataset.frameSource || 'origin_link', nameSelect.value);
      const source = sourceSelect.value;
      let preferred = remembered.get(source);
      if (preferred === undefined && source === 'origin_link') {
        preferred = choice.selected_origin_source === 'user'
          ? (choice.configured_origin_link || '') : '';
      } else if (preferred === undefined && choice.configured_source === source) {
        preferred = choice.configured_frame_name || '';
      }
      const selected = populateSubassemblyFrameName(
        row, choice, source, preferred || '', nm);
      remembered.set(source, selected);
      row.dataset.frameSource = source;
      markCollapsedPreviewChoicesDirty(root, row);
    });
    nameSelect.addEventListener('change', () => {
      remembered.set(sourceSelect.value, nameSelect.value);
      markCollapsedPreviewChoicesDirty(root, row);
    });
  });
}

export function driverJointChoicesHtml(driverChoices, nm) {
  const choices = (driverChoices || []).filter(c =>
    (c.candidates || []).length || c.selected_driver_joint);
  if (!choices.length) { return ''; }
  const rows = choices.map(c => {
    const selected = c.selected_driver_joint || '';
    const auto = c.auto_driver_joint || '';
    const ambiguous = !!c.requires_explicit_selection;
    const effective = c.effective_driver_joint || '';
    const edge = c.edge || '';
    const edgeLabel = c.parent && c.child
      ? edgeHtml(nm, c.parent, c.child) : nameHtml(nm, edge);
    const autoLabel = tKeyword('subasm.driverJointAuto', 'auto');
    const opts = [optionHtml('',
      auto ? `${autoLabel}: ${shortName(nm, auto)}` : autoLabel,
      auto ? `${autoLabel}: ${auto}` : autoLabel, !selected)]
      .concat((c.candidates || []).map(j => {
        const source = j.source_joint || j.joint || '';
        const [ep, ec] = j.source_parent && j.source_child
          ? [j.source_parent, j.source_child] : [j.parent, j.child];
        const head = `${j.role || 'joint'} ${j.type || ''}: `;
        const label = ep && ec ? head + edgeText(nm, ep, ec)
          : head + shortName(nm, source);
        const full = ep && ec ? `${head}${ep} → ${ec}\n${source}` : head + source;
        return optionHtml(source, label, full, selected === source);
      })).join('');
    const details = (c.candidates || []).slice(0, 5).map(j => {
      const source = j.source_joint || j.joint || '';
      const mov = j.movable ? 'movable' : 'fixed';
      const edge = j.source_parent && j.source_child
        ? ` (${edgeHtml(nm, j.source_parent, j.source_child)})` : '';
      return `<div style="color:#6b7480">${htmlEsc(j.role || 'joint')}: ` +
        `${nameHtml(nm, source)} ${htmlEsc(j.type || '')} ${htmlEsc(mov)}` +
        `${edge}</div>`;
    }).join('');
    const more = (c.candidates || []).length > 5
      ? `<div style="color:#6b7480">+${(c.candidates || []).length - 5} more</div>`
      : '';
    // no driver at all needs a decision, so it stays in view
    const effectiveLine = `<div style="color:#a9bdd8;margin-top:3px">` +
      `${htmlEsc(t('subasm.driverEffective'))}: ` +
      `<span style="color:${effective ? '#cfe3ff' : '#e0b45d'}">` +
      `${effective ? nameHtml(nm, effective)
        : htmlEsc(t('subasm.driverJointNotSelected'))}</span></div>`;
    const configured = selected ? `<div style="color:#6b7480">` +
      `${htmlEsc(t('subasm.driverConfigured'))}: ${nameHtml(nm, selected)}</div>`
      : '';
    const shown = effective ? '' : effectiveLine;
    const folded = (effective ? effectiveLine : '') + configured;
    return `<div class="subasm-driver-row subasm-grid" style="display:grid;` +
      `grid-template-columns:minmax(0,1fr) minmax(0,1.7fr);` +
      `gap:6px;align-items:start;margin-top:5px">` +
      `<div><div style="color:#cfe3ff">${edgeLabel}</div>` +
      `<div style="color:#6b7480">` +
      `${nameHtml(nm, c.subassembly || c.link_name || edge)}</div></div>` +
      `<div><select class="subasm-driver-joint-choice" ` +
      `data-edge="${htmlEsc(edge)}">` +
      opts + `</select>` +
      `${ambiguous ? `<div style="color:#e0b45d;margin-top:3px">` +
        `${htmlEsc(t('subasm.driverJointAmbiguous'))}</div>` : ''}` +
      `${shown}${detailsHtml(folded + details + more)}</div></div>`;
  }).join('');
  return `<div style="border:1px solid #3d5244;background:#1f2a25;` +
    `border-radius:4px;padding:6px 8px;margin:8px 0;font-size:var(--text-compact)">` +
    `<div style="color:#9bd6ad">${t('subasm.driverJointChoicesTitle')}</div>` +
    `<div style="color:#8a93a3;margin:2px 0 5px">` +
    `${htmlEsc(t('subasm.driverJointChoicesHelp'))}</div>` +
    rows + `</div>`;
}

export function bindSubassemblyDriverJointChoices(root) {
  root.querySelectorAll('.subasm-driver-joint-choice').forEach(sel => {
    sel.addEventListener('change', () => {
      const row = sel.closest('.subasm-driver-row');
      if (row) { markCollapsedPreviewChoicesDirty(root, row); }
    });
  });
}

export function collapsedJointAxisChoicesHtml(axisChoices, nm) {
  const choices = (axisChoices || []).filter(choice =>
    choice.applies || choice.configured_source);
  if (!choices.length) { return ''; }
  const rows = choices.map(choice => {
    const source = choice.configured_source ||
      choice.selected_axis_source || 'normal_joint';
    const axes = choice.top_level_reference_axes || [];
    const normal = choice.normal_source_joint ||
      choice.selected_axis_name || t('subasm.driverJointNotSelected');
    const sourceOptions = [
      `<option value="normal_joint"` +
        `${source === 'normal_joint' ? ' selected' : ''}>` +
        `${htmlEsc(t('subasm.axisSourceNormal'))}</option>`,
      `<option value="top_level_reference_axis"` +
        `${source === 'top_level_reference_axis' ? ' selected' : ''}` +
        `${axes.length ? '' : ' disabled'}>` +
        `${htmlEsc(t('subasm.axisSourceTop'))}` +
        `${axes.length ? '' : ` (${htmlEsc(t('subasm.axisNoneFound'))})`}` +
        `</option>`,
    ].join('');
    const selected = choice.configured_axis_name ||
      choice.selected_axis_name || '';
    const nameOptions = [];
    if (source === 'normal_joint') {
      nameOptions.push(optionHtml('', shortName(nm, normal), normal, true));
    } else {
      if (selected && !axes.includes(selected)) {
        nameOptions.push(`<option value="${htmlEsc(selected)}" selected disabled>` +
          `${htmlEsc(selected)} (${htmlEsc(t('subasm.axisUnavailable'))})</option>`);
      }
      for (const axis of axes) {
        nameOptions.push(`<option value="${htmlEsc(axis)}"` +
          `${selected === axis ? ' selected' : ''}>${htmlEsc(axis)}</option>`);
      }
      if (!nameOptions.length) {
        nameOptions.push(`<option value="" selected disabled>` +
          `${htmlEsc(t('subasm.axisNoneFound'))}</option>`);
      }
    }
    const edgeLabel = choice.parent && choice.child
      ? edgeHtml(nm, choice.parent, choice.child) : nameHtml(nm, choice.edge);
    const used = choice.selected_axis_name || selected || normal;
    const selection = choice.selection === 'manual'
      ? t('subasm.axisSelectionManual') : t('subasm.axisSelectionDefault');
    const diagnostics = (choice.error ? `<div style="color:#d68c8c">` +
        `${htmlEsc(choice.error)}</div>` : '') +
      detailsHtml(`<div style="color:#a9bdd8;margin-top:3px">` +
        `${htmlEsc(t('subasm.axisUsed'))}: ` +
        `<span style="color:#cfe3ff">${nameHtml(nm, used)}</span> ` +
        `<span style="color:#6b7480">(${htmlEsc(selection)})</span></div>`);
    return `<div class="subasm-axis-row subasm-grid" style="display:grid;` +
      `grid-template-columns:minmax(0,1fr) minmax(0,2fr);` +
      `gap:6px;align-items:start;margin-top:7px">` +
      `<div><div style="color:#cfe3ff">${edgeLabel}</div>` +
      `<div style="color:#6b7480">${htmlEsc(choice.joint_type || '')}</div></div>` +
      `<div><select class="subasm-axis-source" ` +
      `data-edge="${htmlEsc(choice.edge)}">${sourceOptions}</select> ` +
      `<select class="subasm-axis-name" ` +
      `data-edge="${htmlEsc(choice.edge)}"` +
      `${source === 'normal_joint' ? ' disabled' : ''}>` +
      `${nameOptions.join('')}</select>${diagnostics}</div></div>`;
  }).join('');
  return `<div style="border:1px solid #46506a;background:#20242d;` +
    `border-radius:4px;padding:6px 8px;margin:8px 0;font-size:var(--text-compact)">` +
    `<div style="color:#aebfe8">${htmlEsc(t('subasm.axisChoicesTitle'))}</div>` +
    `<div style="color:#8a93a3;margin:2px 0 5px">` +
    `${htmlEsc(t('subasm.axisChoicesHelp'))}</div>${rows}</div>`;
}

function populateCollapsedJointAxisName(row, choice, source, preferred, nm) {
  const select = row.querySelector('.subasm-axis-name');
  const axes = choice.top_level_reference_axes || [];
  if (source === 'normal_joint') {
    const normal = choice.normal_source_joint ||
      choice.selected_axis_name || t('subasm.driverJointNotSelected');
    replaceSelectOptions(select,
      [{ value: '', label: shortName(nm, normal), title: normal }], '');
    select.disabled = true;
    return '';
  }
  const options = axes.length
    ? axes.map(name => ({ value: name, label: name }))
    : [{ value: '', label: t('subasm.axisNoneFound'), disabled: true }];
  const selected = axes.includes(preferred) ? preferred : (axes[0] || '');
  replaceSelectOptions(select, options, selected);
  select.disabled = !axes.length;
  return selected;
}

export function bindCollapsedJointAxisChoices(root, axisChoices, nm) {
  const byEdge = new Map((axisChoices || []).map(choice =>
    [choice.edge, choice]));
  root.querySelectorAll('.subasm-axis-row').forEach(row => {
    const sourceSelect = row.querySelector('.subasm-axis-source');
    const nameSelect = row.querySelector('.subasm-axis-name');
    const edge = sourceSelect?.dataset.edge || '';
    const choice = byEdge.get(edge) || {};
    const remembered = new Map([[sourceSelect.value, nameSelect.value]]);
    row.dataset.axisSource = sourceSelect.value;
    sourceSelect.addEventListener('change', () => {
      remembered.set(row.dataset.axisSource || 'normal_joint', nameSelect.value);
      const source = sourceSelect.value;
      let preferred = remembered.get(source);
      if (preferred === undefined && choice.configured_source === source) {
        preferred = choice.configured_axis_name || '';
      }
      const selected = populateCollapsedJointAxisName(
        row, choice, source, preferred || '', nm);
      remembered.set(source, selected);
      row.dataset.axisSource = source;
      markCollapsedPreviewChoicesDirty(root, row);
    });
    nameSelect.addEventListener('change', () => {
      remembered.set(sourceSelect.value, nameSelect.value);
      markCollapsedPreviewChoicesDirty(root, row);
    });
  });
}

function collapsedPreviewChoicePayload(root) {
  const changed = '[data-preview-choice-dirty="1"]';
  const frames = [...root.querySelectorAll(`.subasm-frame-row${changed}`)]
    .map(row => {
      const source = row.querySelector('.subasm-frame-source');
      const name = row.querySelector('.subasm-frame-name');
      return {
        link: source?.dataset.link || '',
        source: source?.value || 'origin_link',
        frame_name: name?.value || '',
      };
    });
  const drivers = [
    ...root.querySelectorAll(`.subasm-driver-row${changed}`),
  ].map(row => {
    const select = row.querySelector('.subasm-driver-joint-choice');
    return {
      link: select?.dataset.edge || '',
      source_joint: select?.value || '',
    };
  });
  const axes = [...root.querySelectorAll(`.subasm-axis-row${changed}`)]
    .map(row => {
      const source = row.querySelector('.subasm-axis-source');
      const name = row.querySelector('.subasm-axis-name');
      return {
        link: source?.dataset.edge || '',
        source: source?.value || 'normal_joint',
        axis_name: name?.value || '',
      };
    });
  const types = [...root.querySelectorAll(`.subasm-type-row${changed}`)]
    .map(row => {
      const value = cls => row.querySelector(cls)?.value ?? '';
      return {
        link: row.dataset.link || '',
        type: value('.subasm-type-choice'),
        lower: value('.subasm-type-lower'),
        upper: value('.subasm-type-upper'),
      };
    });
  return { frames, drivers, axes, types };
}

function setCollapsedPreviewControlsDisabled(root, disabled) {
  root.querySelectorAll(
    '.subasm-frame-source, .subasm-driver-joint-choice, .subasm-axis-source, ' +
    '.subasm-type-choice, .subasm-type-lower, .subasm-type-upper')
    .forEach(select => { select.disabled = disabled; });
  root.querySelectorAll('.subasm-frame-name').forEach(select => {
    const available = [...select.options].some(option => !option.disabled);
    select.disabled = disabled || !available;
  });
  root.querySelectorAll('.subasm-axis-name').forEach(select => {
    const source = select.closest('.subasm-axis-row')
      ?.querySelector('.subasm-axis-source')?.value || 'normal_joint';
    const available = [...select.options].some(option => !option.disabled);
    select.disabled = disabled || source === 'normal_joint' || !available;
  });
  const apply = root.querySelector('.subasm-preview-apply');
  if (apply) { apply.disabled = disabled; }
}

export async function applyCollapsedPreviewChoices(root, ov) {
  if (root.dataset.previewChoicesDirty !== '1') { return; }
  const choices = collapsedPreviewChoicePayload(root);
  op('collapsed_coordinate_choices', choices);
  log(t('subasm.coordinateApplySetting'));
  setCollapsedPreviewControlsDisabled(root, true);
  try {
    const resp = await fetch('/api/set_collapsed_preview_choices', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(withVariant(choices)),
    });
    const result = await resp.json();
    if (!resp.ok || result.error) {
      throw new Error(result.error ?? resp.status);
    }
    log(t('subasm.coordinateApplyOk', {
      frames: result.frames_applied ?? choices.frames.length,
      drivers: result.drivers_applied ?? choices.drivers.length,
      axes: result.axes_applied ?? choices.axes.length,
      types: result.types_applied ?? choices.types.length,
    }), 'ok');
    refreshHistory();
    await openSubassemblyPreview(ov, result);
    if (viewer.robot && effectiveTreeViewMode() === 'subassembly') {
      buildJointRows(viewer.robot);
    }
  } catch (e) {
    log(t('subasm.coordinateApplyFail', { e: e.message ?? e }), 'err');
    setCollapsedPreviewControlsDisabled(root, false);
    const apply = root.querySelector('.subasm-preview-apply');
    if (apply) { apply.disabled = false; }
  }
}


function typeLimitValue(value) {
  return value === null || value === undefined ? '' : String(value);
}

export function jointTypeChoicesHtml(typeChoices, nm) {
  const choices = typeChoices || [];
  if (!choices.length) { return ''; }
  const rows = choices.map(c => {
    const configured = c.configured_type || '';
    const opts = [`<option value=""${configured ? '' : ' selected'}>` +
      `${htmlEsc(t('subasm.typeAuto', { type: c.source_type || '' }))}` +
      `</option>`].concat((c.types || []).map(type =>
      `<option value="${htmlEsc(type)}"` +
      `${configured === type ? ' selected' : ''}>${htmlEsc(type)}</option>`))
      .join('');
    const limit = (cls, key, label) =>
      `<label style="color:#8a93a3;margin-left:6px">${htmlEsc(label)} ` +
      `<input class="${cls}" type="number" step="any" style="width:64px" ` +
      `value="${htmlEsc(typeLimitValue(c['configured_' + key]))}" ` +
      `placeholder="${htmlEsc(typeLimitValue(c[key]))}"></label>`;
    const edgeLabel = c.parent && c.child
      ? edgeHtml(nm, c.parent, c.child) : nameHtml(nm, c.edge);
    return `<div class="subasm-type-row subasm-grid" data-link="${htmlEsc(c.edge)}" ` +
      `style="display:grid;grid-template-columns:minmax(0,1fr) ` +
      `minmax(0,2fr);gap:6px;align-items:start;margin-top:7px">` +
      `<div><div style="color:#cfe3ff">${edgeLabel}</div>` +
      `<div style="color:#6b7480">${nameHtml(nm, c.source_joint)}</div></div>` +
      `<div><select class="subasm-type-choice">${opts}</select>` +
      limit('subasm-type-lower', 'lower', t('subasm.typeLower')) +
      limit('subasm-type-upper', 'upper', t('subasm.typeUpper')) +
      (c.error ? `<div style="color:#d68c8c">${htmlEsc(c.error)}</div>` : '') +
      `</div></div>`;
  }).join('');
  return `<div style="border:1px solid #4a4458;background:#221f29;` +
    `border-radius:4px;padding:6px 8px;margin:8px 0;font-size:var(--text-compact)">` +
    `<div style="color:#c6b4e8">${htmlEsc(t('subasm.typeChoicesTitle'))}</div>` +
    `<div style="color:#8a93a3;margin:2px 0 5px">` +
    `${htmlEsc(t('subasm.typeChoicesHelp'))}</div>${rows}</div>`;
}

export function bindJointTypeChoices(root) {
  root.querySelectorAll('.subasm-type-row').forEach(row => {
    row.querySelectorAll('select, input').forEach(el => {
      el.addEventListener('change', () =>
        markCollapsedPreviewChoicesDirty(root, row));
    });
  });
}
