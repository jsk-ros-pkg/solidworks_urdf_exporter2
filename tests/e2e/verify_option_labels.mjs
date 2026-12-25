// Browser E2E for the translated option labels: the sub-assembly mode menu
// (auto / expand / no_expand), the joint-type menus (bulk editor, tree rows and the selected joint's menu,
// mass-only included) and "auto" in the attach parent, driver joint and cycle
// break menus.  Every language but English shows the translation with the
// English keyword in brackets; English shows the keyword alone.  The tree
// mode menu (expanded / subassembly) keeps its translated labels without the
// keyword, and the filter field beside it keeps its room.  The narrow
// tree rows show the translation alone and keep the full label in the menu's
// title.  The option values never change, an open menu or card follows a
// language switch without losing its value, a card closed while its refresh
// is on the way stays closed, and the longer labels fit the panels, also with
// the larger text on: no tree row menu is cut off or wider than with the
// English keywords (so the names keep their room), and the bulk area keeps
// its two lines.
//
// The served package needs sub-assemblies (e.g. examples/jefy, see
// verify_subassembly_ui.mjs).  Attach parent and cycle break rows only appear
// when the CAD asks for them, so one of each is added to the preview answer.
//
// Run:  node tests/e2e/verify_option_labels.mjs [url]
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:8093';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=zh-TW&textsize=default';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const SHOTS = process.env.E2E_DIAG_DIR;
let fails = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`);
  if (!ok) { fails += 1; }
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const EXTRA_ARGS = (process.env.CHROME_ARGS ?? '')
  .split(',').map(s => s.trim()).filter(Boolean);
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--no-sandbox', ...EXTRA_ARGS],
  defaultViewport: { width: 1400, height: 900 } });
const page = await browser.newPage();
page.on('pageerror', e => { console.log('PAGEERROR', e.message); fails += 1; });

// add one attach-parent and one cycle-break row to the preview answer
await page.evaluateOnNewDocument(() => {
  const orig = window.fetch.bind(window);
  window.fetch = async (url, ...rest) => {
    // a tree row type change must not edit the served package
    if (String(url).startsWith('/api/set_types') && window.__holdSetTypes) {
      return new Promise(() => {});
    }
    // a slow answer, to close a card while its refresh is on the way
    if (window.__delaySubasm
        && /^\/api\/(subassemblies|collapse_preview)/.test(String(url))) {
      await new Promise(r => setTimeout(r, window.__delaySubasm));
    }
    const resp = await orig(url, ...rest);
    if (!String(url).startsWith('/api/collapse_preview')) { return resp; }
    const r = await resp.json();
    const [a, b, c] = (r.links || []).map(l => l.link_name);
    r.parent_choices = [{ subassembly: 'arm', link_name: a, selected_parent: '',
      parents: [{ link: b, joints: ['j1'] }, { link: c, joints: ['j2'] }] }];
    r.cycle_break_choices = [{ selected_source_joint: '', links: [a, b],
      candidates: [{ source_joint: 'j1', parent: a, child: b }] }];
    return new Response(JSON.stringify(r),
      { status: resp.status, headers: { 'Content-Type': 'application/json' } });
  };
});

await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(() => document.getElementById('viewer').robot
  && document.querySelectorAll('#joints .jtypesel').length, { timeout: 90000 });

// [value, label] of each option of the first menu `sel` finds
const optionsOf = sel => page.$eval(sel,
  s => [...s.options].map(o => [o.value, o.textContent]));
const setLang = code => page.evaluate(c => window.setLang(c), code);
// the menus that must not stick out of their panel
const overflow = () => page.evaluate(() => {
  const bad = [];
  const card = document.querySelector('#renamelist .subasm-card');
  if (card && card.scrollWidth > card.clientWidth + 1) {
    bad.push(`card ${card.scrollWidth}>${card.clientWidth}`);
  }
  for (const id of ['treemode', 'bulktype']) {
    const el = document.getElementById(id);
    const box = el.parentElement.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    if (r.right > box.right + 1) { bad.push(`${id} ${r.right}>${box.right}`); }
  }
  const jp = document.querySelector('.jp-type');
  const panel = jp?.closest('.jpanel');
  if (jp && jp.getBoundingClientRect().right > panel.getBoundingClientRect().right + 1) {
    bad.push('jp-type');
  }
  return bad;
});
const shot = async name => {
  if (!SHOTS) { return; }
  fs.mkdirSync(SHOTS, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS, `option-labels-${name}.png`) });
};

// the order of the tree row and selected joint menus
const TYPES = ['revolute', 'continuous', 'prismatic', 'planar', 'floating',
  'fixed', 'mass_only'];
const ZH_TW_TYPES = [['fixed', '固定 (fixed)'], ['revolute', '旋轉關節 (revolute)'],
  ['continuous', '連續關節 (continuous)'], ['prismatic', '移動關節 (prismatic)'],
  ['planar', '平面關節 (planar)'], ['floating', '浮動關節 (floating)'],
  ['mass_only', '僅質量 (mass-only)']];

// ---- tree mode, bulk editor, tree rows, selected joint menu ---------------
check('tree mode menu keeps its translated labels, no keyword',
      same(await optionsOf('#treemode'),
           [['expanded', '完全展開'], ['subassembly', '次組合件']]),
      JSON.stringify(await optionsOf('#treemode')));
const bulk = await optionsOf('#bulktype');
check('bulk type menu: the catalog names, keyword in brackets',
      same([...bulk].sort(), [...ZH_TW_TYPES].sort()), JSON.stringify(bulk));
const row = await optionsOf('#joints .jtypesel');
check('tree row type menu uses the same names, without the keyword',
      same(row, TYPES.map(ty => ZH_TW_TYPES.find(p => p[0] === ty))
        .map(([v, l]) => [v, l.replace(/ \(.*\)$/, '')])), JSON.stringify(row));
const rowTitles = await page.$$eval('#joints .jtypesel', ss => ss.map(s => [s.value, s.title]));
check('tree row type menu keeps the full label in its title',
      rowTitles.every(([v, ti]) => ti === ZH_TW_TYPES.find(p => p[0] === v)[1]),
      JSON.stringify(rowTitles.slice(0, 3)));

// ---- room: tree rows and the bulk area, every language, both text sizes ----
// jefy has more links than the tree lists ungrouped by default; the rows
// measured here are the expanded tree's
await page.select('#treemode', 'expanded');
await page.waitForFunction(() => document.getElementById('jcheckonly').offsetParent,
  { timeout: 10000 }).catch(() => {});
const room = () => page.evaluate(() => {
  // the width a menu needs for its selected choice
  const need = s => {
    const c = s.cloneNode(true);
    c.removeAttribute('id');
    c.style.position = 'absolute';
    [...c.options].forEach(o => { if (o.value !== s.value) { o.remove(); } });
    s.parentElement.appendChild(c);
    const w = c.getBoundingClientRect().width;
    c.remove();
    return w;
  };
  const box = id => document.getElementById(id).getBoundingClientRect();
  const sels = [...document.querySelectorAll('#joints .jtypesel')];
  const [tm, bt] = ['treemode', 'bulktype'].map(id => document.getElementById(id));
  const bulk = document.getElementById('bulk');
  // the filter field takes all the room its line leaves, and the tree mode
  // menu beside it is no wider than its longest choice
  const wrap = document.getElementById('jfilterwrap');
  const shown = [...wrap.children].filter(el => el.offsetParent);
  const natural = (() => {
    const c = tm.cloneNode(true);
    c.removeAttribute('id');
    c.style.position = 'absolute';
    wrap.appendChild(c);
    const w = c.getBoundingClientRect().width;
    c.remove();
    return w;
  })();
  const ws = getComputedStyle(wrap);
  const left = wrap.clientWidth - parseFloat(ws.paddingLeft) - parseFloat(ws.paddingRight)
    - parseFloat(ws.columnGap) * (shown.length - 1)
    - shown.filter(el => el.id !== 'jfilter')
      .reduce((a, el) => a + el.getBoundingClientRect().width, 0);
  return {
    filterRoom: [box('jfilter').width, left],
    treeModeNatural: tm.getBoundingClientRect().width <= natural + 0.5,
    cut: sels.filter(s => need(s) > s.getBoundingClientRect().width + 0.5).length,
    menus: sels.map(s => s.getBoundingClientRect().width),
    // filter and tree mode on the first line, the bulk controls on the second
    twoLines: box('treemode').top < box('jfilter').bottom
      && box('bulktype').top >= box('jfilter').bottom
      && ['selall', 'bulkset', 'bulkdel'].every(id => box(id).top < box('bulktype').bottom),
    // the default "expanded" / "fixed" choices show whole
    readable: [tm.value, bt.value].join() === 'expanded,fixed'
      && need(tm) <= tm.getBoundingClientRect().width + 0.5
      && need(bt) <= bt.getBoundingClientRect().width + 0.5,
    sideways: bulk.scrollWidth > bulk.clientWidth + 1
      || [...bulk.querySelectorAll('input, select, button')].some(el => el.offsetParent
        && el.getBoundingClientRect().right > bulk.getBoundingClientRect().right + 1),
  };
});
for (const size of ['default', 'large']) {
  await page.evaluate(sz => window.setTextSize(sz), size);
  await setLang('en');
  const en = await room();
  for (const lang of ['en', 'ja', 'zh-TW', 'zh-CN']) {
    await setLang(lang);
    const r = await room();
    check(`${lang} ${size}: no tree row type menu cut off`, r.cut === 0, `${r.cut} cut`);
    // every language showed the English keywords before the translations
    const wider = r.menus.filter((w, i) => w > en.menus[i] + 0.5).length;
    check(`${lang} ${size}: no tree row type menu wider than in English`,
          wider === 0, `${wider} wider`);
    check(`${lang} ${size}: the default bulk choices show whole`, r.readable);
    check(`${lang} ${size}: the bulk area does not scroll sideways`, !r.sideways);
    check(`${lang} ${size}: the filter field keeps the room its line leaves`,
          Math.abs(r.filterRoom[0] - r.filterRoom[1]) <= 1 && r.treeModeNatural,
          JSON.stringify(r.filterRoom));
    if (size === 'default') {
      check(`${lang} ${size}: the bulk area keeps its two lines`, r.twoLines);
    }
    if (size === 'default' && lang === 'ja') { await shot('bulk-ja'); }
  }
}
await page.evaluate(() => window.setTextSize('default'));
await setLang('zh-TW');

// select the child of a movable joint so the joint menu shows
const picked = await page.evaluate(async () => {
  const j = Object.values(document.getElementById('viewer').robot.joints)
    .find(x => x.jointType !== 'fixed');
  const { selectLink } = await import('/link-info.js');
  selectLink(j.children.find(c => c.isURDFLink).name);
  return j.jointType;
});
await page.waitForSelector('.jp-type', { timeout: 10000 });
const jpOpts = await optionsOf('.jp-type');
check('selected joint menu uses the same names',
      same(jpOpts, TYPES.map(ty => ZH_TW_TYPES.find(p => p[0] === ty))), JSON.stringify(jpOpts));
check('selected joint menu keeps the joint type',
      await page.$eval('.jp-type', s => s.value) === picked);

// ---- sub-assembly list: mode menu ----------------------------------------
await page.click('#subassemblybtn');
await page.waitForSelector('#renamelist .subasm-mode', { timeout: 30000 });
const modes = await optionsOf('#renamelist .subasm-mode');
check('sub-assembly mode menu translated, keyword in brackets',
      same(modes, [['auto', '自動 (auto)'], ['expand', '展開 (expand)'],
                   ['no_expand', '不展開 (no_expand)']]), JSON.stringify(modes));
const modeValues = await page.$$eval('#renamelist .subasm-mode', ss => ss.map(s => s.value));
check('larger text: the list card and the menus fit (zh-TW)',
      (await page.evaluate(() => window.setTextSize('large')), (await overflow()).length === 0),
      JSON.stringify(await overflow()));
await shot('list-zh-TW-large');

// ---- a language switch with everything open --------------------------------
await page.select('#bulktype', 'prismatic');
await page.select('#treemode', 'expanded');
await setLang('ja');
await page.waitForFunction(() => document.querySelector('#renamelist .subasm-mode')
  ?.options[2].textContent === '展開しない (no_expand)', { timeout: 30000 }).catch(() => {});
const jaModes = await optionsOf('#renamelist .subasm-mode');
check('open list card follows the switch',
      same(jaModes, [['auto', '自動 (auto)'], ['expand', '展開 (expand)'],
                     ['no_expand', '展開しない (no_expand)']]), JSON.stringify(jaModes));
check('list card keeps each mode',
      same(await page.$$eval('#renamelist .subasm-mode', ss => ss.map(s => s.value)), modeValues));
check('bulk menu follows the switch and keeps its value',
      await page.$eval('#bulktype', s => [s.value, s.selectedOptions[0].textContent].join('|'))
        === 'prismatic|直動 (prismatic)');
check('tree mode menu follows the switch and keeps its value',
      await page.$eval('#treemode', s => [s.value, s.selectedOptions[0].textContent].join('|'))
        === 'expanded|全展開');
check('selected joint menu follows the switch and keeps its value',
      await page.$eval('.jp-type', s => [s.value, s.selectedOptions[0].textContent].join('|'))
        === `${picked}|${{ revolute: '回転', continuous: '連続回転', prismatic: '直動',
          planar: '平面', floating: '浮動' }[picked]} (${picked})`);

// ---- preview card: attach parent, driver joint, cycle break ---------------
await page.evaluate(async () => {
  const { openSubassemblyPreview } = await import('/subassembly-preview.js');
  await openSubassemblyPreview(document.getElementById('renamelist'));
});
await page.waitForSelector('#renamelist .subasm-cycle-break-choice', { timeout: 30000 })
  .catch(async e => { console.log(await page.$eval('#log', l => l.innerText.slice(-800))); throw e; });
const firstLabels = () => page.evaluate(() => Object.fromEntries(
  ['subasm-parent-choice', 'subasm-driver-joint-choice', 'subasm-cycle-break-choice']
    .map(c => [c, [...document.querySelectorAll(`#renamelist .${c}`)]
      .map(s => [s.options[0].value, s.options[0].textContent.split(':')[0]])])));
// the injected parent and cycle rows always show; driver rows when the CAD has them
const autoShown = f => f['subasm-parent-choice'].length > 0
  && f['subasm-cycle-break-choice'].length > 0;
let first = await firstLabels();
check('auto translated in the parent, driver and cycle menus (ja)',
      autoShown(first) && Object.values(first).every(v => v.every(([val, txt]) =>
        val === '' && txt === '自動 (auto)')), JSON.stringify(first));
await setLang('zh-CN');
await page.waitForFunction(() => document.querySelector('#renamelist .subasm-parent-choice')
  ?.options[0].textContent === '自动 (auto)', { timeout: 30000 }).catch(() => {});
first = await firstLabels();
check('open preview card follows the switch (zh-CN)',
      autoShown(first) && Object.values(first).every(v => v.every(([val, txt]) =>
        val === '' && txt === '自动 (auto)')), JSON.stringify(first));
check('larger text: the preview card fits (zh-CN)', (await overflow()).length === 0,
      JSON.stringify(await overflow()));
await shot('preview-zh-CN-large');

// ---- English: the keyword alone --------------------------------------------
await setLang('en');
await page.waitForFunction(() => document.querySelector('#renamelist .subasm-parent-choice')
  ?.options[0].textContent === 'auto', { timeout: 30000 }).catch(() => {});
first = await firstLabels();
check('English shows the keyword alone in the preview card',
      Object.values(first).every(v => v.every(([, txt]) => txt === 'auto')),
      JSON.stringify(first));
check('English bulk menu shows the keywords',
      same(await optionsOf('#bulktype'), (await optionsOf('#bulktype'))
        .map(([v]) => [v, v === 'mass_only' ? 'mass-only' : v])));
check('English tree mode menu shows the keywords',
      same(await optionsOf('#treemode'),
           [['expanded', 'expanded'], ['subassembly', 'subassembly']]));
await page.evaluate(async () => {
  const { openSubassemblyList } = await import('/subassembly-preview.js');
  await openSubassemblyList(document.getElementById('renamelist'));
});
await page.waitForSelector('#renamelist .subasm-mode', { timeout: 30000 });
check('English mode menu shows the keywords',
      same(await optionsOf('#renamelist .subasm-mode'),
           [['auto', 'auto'], ['expand', 'expand'], ['no_expand', 'no_expand']]));

// ---- a refresh must not reopen a card closed meanwhile ---------------------
const cardShown = () => page.evaluate(() =>
  !!document.querySelector('#renamelist .subasm-card'));
for (const [open, what] of [['openSubassemblyList', 'list'],
                            ['openSubassemblyPreview', 'preview']]) {
  await page.evaluate(async o => {
    const m = await import('/subassembly-preview.js');
    await m[o](document.getElementById('renamelist'));
  }, open);
  await page.evaluate(() => {
    window.__delaySubasm = 1500;
    window.__closeBtn = [...document.querySelectorAll('#renamelist .subasm-card button')]
      .find(b => b.textContent === window.t('common.close'));
  });
  await setLang('ja');                     // the open card asks for a refresh ...
  await page.evaluate(() => window.__closeBtn.click()); // ... closed before the answer
  await new Promise(r => setTimeout(r, 2500));
  check(`a ${what} card closed before its refresh answer stays closed`,
        !(await cardShown()));
  // opening it anew with the same slow answer still draws it
  await page.evaluate(async o => {
    const m = await import('/subassembly-preview.js');
    m[o]();
  }, open);
  await page.waitForSelector('#renamelist .subasm-card', { timeout: 10000 }).catch(() => {});
  check(`a ${what} card opened anew still shows`, await cardShown());
  await page.evaluate(() => {
    window.__delaySubasm = 0;
    document.getElementById('renamelist')?.remove();
  });
  await setLang('en');
}

// ---- a tree row type change: the title follows -----------------------------
await setLang('ja');
await page.select('#treemode', 'expanded');  // the preview card switched it
await page.waitForFunction(() => [...document.querySelectorAll('#joints .jtypesel')]
  .some(s => s.value === 'fixed'), { timeout: 30000 });
const changed = await page.evaluate(() => {
  window.__holdSetTypes = true;
  const s = [...document.querySelectorAll('#joints .jtypesel')]
    .find(x => x.value === 'fixed');
  const before = [s.selectedOptions[0].textContent, s.title];
  s.value = 'revolute';
  s.dispatchEvent(new Event('change'));
  return [...before, s.selectedOptions[0].textContent, s.title];
});
check('tree row: name alone in the menu, the full label in the title, after a change too',
      same(changed, ['固定', '固定 (fixed)', '回転', '回転 (revolute)']),
      JSON.stringify(changed));

await page.evaluate(() => window.setTextSize('default'));
await browser.close();
console.log(fails ? `\n${fails} check(s) failed` : '\nall option-label checks passed');
process.exit(fails ? 1 : 0);
