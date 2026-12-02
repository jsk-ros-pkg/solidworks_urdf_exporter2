// Browser E2E for the sub-assembly view's split between the tree panel and
// the docked collapse-preview card.  The card owns every editable decision
// (validation issues, frame / boundary-joint / axis / joint-type / parent /
// cycle-break choices, Apply) and the per-sub-assembly summary; the tree panel
// shows only the collapsed tree, plus a one-line pointer to the card when the
// preview has unresolved issues.  The script checks that each piece appears in
// exactly one of the two places, that a choice made in the card still applies
// (and is undone again), and that the pointer opens the card.  It also checks
// the card's layout: long expanded-model names show short with the full name
// as a tooltip, per-row details start folded, and nothing scrolls sideways.
//
// Prereqs (needs a CAD package WITH sub-assemblies, e.g. examples/jefy):
//   1. build once:  cp -r examples/jefy <pkg> && \
//                   uv run python -m sw2robot.exporter.build <pkg> \
//                     --config <pkg>/jefy.joints.yaml
//   2. server:      uv run python -m sw2robot.editor.webserver <pkg> --port 8093
//   3. once:        cd tests/e2e && npm i
// Run:
//   node tests/e2e/verify_subassembly_ui.mjs [url]
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:8093';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=en';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
// every control the card owns; none of them may render in the tree panel
const CHOICE_SELECTORS = [
  '.subasm-frame-row', '.subasm-driver-row', '.subasm-axis-row',
  '.subasm-type-row', '.subasm-parent-choice', '.subasm-cycle-break-choice',
  '.subasm-preview-apply',
];
let fails = 0;
const check = (n, ok, d = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  -- ' + d : ''}`);
  if (!ok) { fails += 1; }
};

const EXTRA_ARGS = (process.env.CHROME_ARGS ?? '')
  .split(',').map(s => s.trim()).filter(Boolean);
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--no-sandbox', ...EXTRA_ARGS],
  defaultViewport: { width: 1600, height: 1000 } });
const page = await browser.newPage();
page.on('pageerror', e => {
  console.log('PAGEERROR', e.stack ?? e.message);
  fails += 1;
});

// count each owned control inside one container
const countIn = (sel) => page.evaluate((root, sels) => {
  const el = document.querySelector(root);
  return Object.fromEntries(sels.map(s => [s, el ? el.querySelectorAll(s).length : -1]));
}, sel, CHOICE_SELECTORS);
const sum = counts => Object.values(counts).reduce((a, b) => a + b, 0);
const preview = () => page.evaluate(async () =>
  (await fetch('/api/collapse_preview')).json());

await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(
  () => [...document.querySelectorAll('#log div')]
    .some(d => d.textContent.includes('camera')), { timeout: 60000 })
  .catch(() => {});

const api = await preview();
check('package has collapsed sub-assemblies',
      (api.collapsed_subassemblies || []).length > 0,
      String((api.collapsed_subassemblies || []).length));

// ---- tree panel: the collapsed tree only ---------------------------------
await page.select('#treemode', 'subassembly');
await page.waitForSelector('#joints .subasmrow', { timeout: 30000 })
  .catch(() => {});
const treeRows = await page.$$eval('#joints .subasmrow', els => els.length);
check('tree panel lists every collapsed tree row',
      treeRows === (api.tree_rows || []).length,
      `${treeRows} vs ${(api.tree_rows || []).length}`);
const treeCounts = await countIn('#joints');
check('tree panel renders no choice rows or Apply', sum(treeCounts) === 0,
      JSON.stringify(treeCounts));
const treePointer = await page.$$eval('#joints .subasm-issues-pointer',
  els => els.length);
const issueCount = (api.validation?.issues || []).length;
check('tree panel points at the card only when there are issues',
      treePointer === (issueCount ? 1 : 0), `${treePointer} / ${issueCount}`);

// ---- side card: every decision + the summary -----------------------------
// opened from the expanded tree, so this also proves the card brings the
// tree panel into its sub-assembly view
await page.select('#treemode', 'expanded');
await page.click('#subassemblybtn');
await page.waitForFunction(() => [...document.querySelectorAll('#renamelist button')]
  .some(b => b.textContent.includes('preview')), { timeout: 30000 });
await page.evaluate(() => [...document.querySelectorAll('#renamelist button')]
  .find(b => b.textContent.includes('preview')).click());
await page.waitForSelector('#renamelist .subasm-preview-apply', { timeout: 30000 });
await page.waitForSelector('#joints .subasmrow', { timeout: 30000 })
  .catch(() => {});
check('opening the card shows the collapsed tree in the tree panel',
      await page.$eval('#treemode', e => e.value) === 'subassembly'
      && await page.$$eval('#joints .subasmrow', els => els.length) === treeRows);

const cardCounts = await countIn('#renamelist');
check('card renders a frame row per collapsed link',
      cardCounts['.subasm-frame-row'] === (api.frame_choices || []).length,
      JSON.stringify(cardCounts));
check('card renders a joint-type row per boundary joint',
      cardCounts['.subasm-type-row'] === (api.joint_type_choices || []).length);
check('card has exactly one Apply button',
      cardCounts['.subasm-preview-apply'] === 1);
const cardTables = await page.$$eval('#renamelist table', ts =>
  ts.map(t => t.querySelectorAll('tbody tr').length));
check('card shows one summary table, one row per collapsed sub-assembly',
      cardTables.length === 1
      && cardTables[0] === (api.collapsed_subassemblies || []).length,
      JSON.stringify(cardTables));
check('card does not repeat the collapsed tree',
      await page.$$eval('#renamelist .subasmrow', els => els.length) === 0);
check('tree panel still renders no choice rows with the card open',
      sum(await countIn('#joints')) === 0);

// ---- card layout: short names, folded details, no sideways scroll --------
const longJoint = (api.joint_type_choices || [])
  .map(c => c.source_joint).find(n => (n || '').includes('__'));
const shown = await page.evaluate(full => {
  const span = [...document.querySelectorAll('#renamelist .subasm-name')]
    .find(s => s.title === full);
  return span ? span.textContent : null;
}, longJoint);
check('a long expanded-model name renders short with the full name as title',
      !!longJoint && shown !== null && shown.length < longJoint.length
      && !shown.includes('__'), `${shown} <- ${longJoint}`);
const options = await page.$$eval(
  '#renamelist .subasm-driver-joint-choice option', os =>
    os.filter(o => o.value.includes('__'))
      .map(o => ({ v: o.value, text: o.textContent, title: o.title })));
check('long option values keep the full name, show a short text with a title',
      options.length > 0 && options.every(o => !o.text.includes(o.v)
        && o.title.includes(o.v)), JSON.stringify(options[0]));
const folded = await page.$$eval('#renamelist .subasm-details',
  ds => ({ n: ds.length, open: ds.filter(d => d.open).length }));
check('per-row details are folded by default',
      folded.n > 0 && folded.open === 0, JSON.stringify(folded));
const overflow = () => page.$eval('#renamelist .card',
  c => ({ sw: c.scrollWidth, cw: c.clientWidth }));
const closedWidth = await overflow();
check('card has no horizontal overflow',
      closedWidth.sw <= closedWidth.cw, JSON.stringify(closedWidth));
await page.$$eval('#renamelist .subasm-details', ds => ds.forEach(d => {
  d.open = true;
}));
const openWidth = await overflow();
check('card has no horizontal overflow with every detail open',
      openWidth.sw <= openWidth.cw, JSON.stringify(openWidth));
await page.$$eval('#renamelist .subasm-details', ds => ds.forEach(d => {
  d.open = false;
}));

// ---- a choice made in the card still applies ------------------------------
const edge = api.joint_type_choices?.[0]?.edge;
try {
  await page.evaluate(() => {
    const input = document.querySelector('#renamelist .subasm-type-row .subasm-type-upper');
    input.value = '1.25';
    input.dispatchEvent(new Event('change'));
  });
  check('editing a choice enables Apply', await page.$eval(
    '#renamelist .subasm-preview-apply', b => !b.disabled));
  await page.click('#renamelist .subasm-preview-apply');
  await page.waitForFunction(() => [...document.querySelectorAll('#log div')]
    .some(d => /applied|failed/i.test(d.textContent)
               && /frame|motion|choice/i.test(d.textContent)),
  { timeout: 60000 }).catch(() => {});
  const after = await preview();
  const row = (after.joint_type_choices || []).find(c => c.edge === edge);
  check('applied upper limit reaches the collapse preview',
        Number(row?.configured_upper) === 1.25, JSON.stringify(row?.configured_upper));
  await page.waitForFunction(() =>
    document.querySelector('#renamelist .subasm-preview-apply')?.disabled === true,
  { timeout: 30000 }).catch(() => {});
  check('card re-renders clean after Apply', await page.$eval(
    '#renamelist .subasm-preview-apply', b => b.disabled));
} finally {
  const undo = await page.evaluate(async () =>
    (await fetch('/api/undo', { method: 'POST' })).status);
  const restored = await preview();
  const row = (restored.joint_type_choices || []).find(c => c.edge === edge);
  check('choice undone', undo === 200 && row?.configured_upper == null,
        `${undo} ${JSON.stringify(row?.configured_upper)}`);
}

// ---- unresolved issues: a one-line pointer that opens the card -----------
await page.click('#renamelist .card button:last-child');   // close the card
await page.setRequestInterception(true);
page.on('request', req => {
  if (!req.url().includes('/api/collapse_preview')) { req.continue(); return; }
  fetch(req.url()).then(r => r.json()).then(body => {
    body.validation = { ok: false, issue_count: 1, issues: [
      { code: 'e2e_issue', message: 'injected by the e2e script' }] };
    req.respond({ status: 200, contentType: 'application/json',
                  body: JSON.stringify(body) });
  }).catch(() => req.continue());
});
await page.select('#treemode', 'expanded');
await page.select('#treemode', 'subassembly');
await page.waitForSelector('#joints .subasm-issues-pointer', { timeout: 30000 })
  .catch(() => {});
const pointer = await page.$$eval('#joints .subasm-issues-pointer',
  els => els.map(e => e.textContent));
check('one pointer line for unresolved issues',
      pointer.length === 1 && pointer[0].includes('1'), JSON.stringify(pointer));
check('the issue itself is not listed in the tree panel',
      !(await page.$eval('#joints', e => e.textContent.includes('e2e_issue'))));
await page.click('#joints .subasm-issues-pointer');
await page.waitForSelector('#renamelist .subasm-preview-apply', { timeout: 30000 })
  .catch(() => {});
check('pointer opens the card, which lists the issue',
      await page.$eval('#renamelist', e => e.textContent.includes('e2e_issue'))
        .catch(() => false));

await browser.close();
console.log(fails ? `${fails} FAILED` : 'ALL PASS');
process.exit(fails ? 1 : 0);
