// Browser E2E: a panel that an edit repaints stays where the user left it --
// its scroll position, the focused control and the rows it had opened.  For
// each panel that is rebuilt while it is open (the mass list, the sub-assembly
// card, the link info, the joint tree) the script scrolls it, focuses a control
// in it, has it repainted the way an edit does, and checks that the new
// contents are in place, scrolled and focused as before.  A panel opened anew
// (another link's info) starts at its top with nothing focused in it.
//
// Prereqs (a CAD package with sub-assemblies and many links, e.g. examples/jefy):
//   1. build once:  cp -r examples/jefy <pkg> && \
//                   uv run python -m sw2robot.exporter.build <pkg> \
//                     --config <pkg>/jefy.joints.yaml
//   2. server:      uv run python -m sw2robot.editor.webserver <pkg> --port 8093
//   3. once:        cd tests/e2e && npm i
// Run:
//   node tests/e2e/verify_panel_keep.mjs [url]
import puppeteer from 'puppeteer-core';

const BASE = process.argv[2] ?? 'http://127.0.0.1:8093';
const URL = BASE + (BASE.includes('?') ? '&' : '?') + 'lang=en';
const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const SHOT = process.env.E2E_SHOT ?? null;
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
  // short enough that every panel here scrolls
  defaultViewport: { width: 1400, height: 700 } });
const page = await browser.newPage();
page.on('pageerror', e => {
  console.log('PAGEERROR', e.stack ?? e.message);
  fails += 1;
});

await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
await page.waitForFunction(async () => {
  const { viewer } = await import('./dom.js');
  return !!viewer.robot && document.querySelectorAll('#joints .joint').length > 0;
}, { timeout: 60000 });
await page.waitForFunction(async () => {
  const { packageState } = await import('./state.js');
  return Object.keys(packageState.compMeta ?? {}).length > 0;
}, { timeout: 60000 });

// mark the current contents of `sel` so a repaint can be told apart
const mark = sel => page.evaluate(s => {
  const el = document.querySelector(s);
  if (el) { el.__e2eOld = true; }
}, sel);
const repainted = (sel, timeout = 30000) => page.waitForFunction(
  s => { const el = document.querySelector(s); return !!el && !el.__e2eOld; },
  { timeout }, sel);
// what has the focus, told by its kind and data-* (the element is new)
const focusDesc = () => page.evaluate(() => {
  const a = document.activeElement;
  if (!a || a === document.body) { return null; }
  return `${a.tagName}.${a.className}|${JSON.stringify({ ...a.dataset })}`
    + `|${a.closest('[data-link]')?.dataset.link ?? ''}`;
});
const scrollOf = sel => page.evaluate(s => document.querySelector(s)?.scrollTop ?? -1, sel);
const near = (a, b) => Math.abs(a - b) <= 2;

// ---- the mass list: tick "reviewed" at its end --------------------------
await page.click('#masslistbtn');
await page.waitForSelector('#masslist .card .rv', { timeout: 30000 });
const massRow = await page.evaluate(() => {
  const card = document.querySelector('#masslist .card');
  const boxes = [...card.querySelectorAll('.rv')];
  const box = boxes[boxes.length - 1];
  const tr = box.closest('tr[data-link]');
  // open the last row that has inertial details, so the repaint must keep it
  const opener = [...card.querySelectorAll('.ie-open')].pop();
  opener?.click();
  card.scrollTop = card.scrollHeight;
  return { link: tr.dataset.link, checked: box.checked,
           opened: opener?.closest('tr[data-link]')?.dataset.link ?? null,
           scrollable: card.scrollHeight > card.clientHeight + 50 };
});
check('mass list scrolls', massRow.scrollable);
const massTop = await scrollOf('#masslist .card');
await mark('#masslist .card');
const box = await page.$(`#masslist tr[data-link="${massRow.link}"] .rv`);
await box.click();
await repainted('#masslist .card');
const massAfter = await scrollOf('#masslist .card');
check('mass list keeps its scroll after a tick', near(massAfter, massTop),
      `${massTop} -> ${massAfter}`);
const massFocus = await focusDesc();
check('mass list keeps the ticked box focused',
      !!massFocus && massFocus.includes('rv') && massFocus.endsWith('|' + massRow.link),
      String(massFocus));
const massState = await page.evaluate((link, opened) => ({
  checked: document.querySelector(`#masslist tr[data-link="${link}"] .rv`)?.checked,
  shown: opened ? !document.querySelector(`#masslist tr.ie-row[data-link="${opened}"]`)?.hidden
    : true,
}), massRow.link, massRow.opened);
check('the tick was saved', massState.checked === !massRow.checked);
check('the opened inertial row stays open', massState.shown, String(massRow.opened));
if (SHOT) { await page.screenshot({ path: SHOT + '-mass.png' }); }
// put the tick back (the same path once more)
await mark('#masslist .card');
await (await page.$(`#masslist tr[data-link="${massRow.link}"] .rv`)).click();
await repainted('#masslist .card');
// a list opened anew starts at its top
await page.click('#masslistbtn');      // closes
await page.click('#masslistbtn');      // opens anew
await page.waitForSelector('#masslist .card', { timeout: 30000 });
check('a mass list opened anew starts at its top',
      (await scrollOf('#masslist .card')) === 0);
await page.click('#masslistbtn');

// ---- the sub-assembly card: repainted by undo / redo ---------------------
await page.click('#subassemblybtn');
await page.waitForSelector('#renamelist .subasm-card .subasm-mode', { timeout: 30000 });
const subName = await page.evaluate(() => {
  // the docked container outlives its card: shorten it so the card scrolls
  document.getElementById('renamelist').style.bottom = '400px';
  const card = document.querySelector('#renamelist .subasm-card');
  card.scrollTop = card.scrollHeight;
  const sels = [...card.querySelectorAll('.subasm-mode')];
  const sel = sels[sels.length - 1];
  sel.focus({ preventScroll: true });
  return sel.dataset.name;
});
const subTop = await scrollOf('#renamelist .subasm-card');
check('sub-assembly card scrolls', subTop > 0, String(subTop));
await mark('#renamelist .subasm-card');
await page.evaluate(async () => {
  const { treeState } = await import('./state.js');
  treeState.refreshSubasmCard();
});
await repainted('#renamelist .subasm-card');
check('sub-assembly card keeps its scroll',
      near(await scrollOf('#renamelist .subasm-card'), subTop), String(subTop));
const subFocus = await focusDesc();
check('sub-assembly card keeps its menu focused',
      !!subFocus && subFocus.includes('subasm-mode') && subFocus.includes(subName),
      String(subFocus));
await page.evaluate(() => document.getElementById('renamelist')?.remove());

// ---- the link info and the joint tree in the side panel ------------------
const links = await page.evaluate(async () => {
  const { viewer } = await import('./dom.js');
  return Object.keys(viewer.robot.links);
});
const pick = links[links.length - 1];
await page.evaluate(async name => {
  const { selectLink } = await import('./link-info.js');
  selectLink(name);
}, pick);
await page.waitForSelector('#linkinfo input, #linkinfo select', { timeout: 30000 });
const liFocus0 = await page.evaluate(() => {
  const el = [...document.querySelectorAll('#linkinfo input, #linkinfo select')]
    .filter(x => !x.disabled && x.offsetParent).pop();
  el.focus({ preventScroll: true });
  const panel = document.getElementById('panel');
  panel.scrollTop = Math.min(120, panel.scrollHeight - panel.clientHeight);
  return `${el.tagName}.${el.className}`;
});
const panelTop = await scrollOf('#panel');
await mark('#linkinfo table');
await page.evaluate(async name => {
  const { fillLinkInfo } = await import('./link-info.js');
  fillLinkInfo(name);       // what an edit's reselect does
}, pick);
await repainted('#linkinfo table');
const liFocus = await focusDesc();
check('link info keeps its focused control',
      !!liFocus && liFocus.startsWith(liFocus0), `${liFocus0} vs ${liFocus}`);
check('side panel keeps its scroll after the link info repaints',
      near(await scrollOf('#panel'), panelTop), String(panelTop));
await page.evaluate(async name => {
  const { fillLinkInfo } = await import('./link-info.js');
  fillLinkInfo(name);
}, links[0]);
check('another link\'s info is opened anew (nothing focused in it)',
      await page.evaluate(() =>
        !document.getElementById('linkinfo').contains(document.activeElement)));

// the joint tree: an edit redraws every row
const treeInfo = await page.evaluate(async () => {
  const { selectLink } = await import('./link-info.js');
  selectLink(null);
  const panel = document.getElementById('panel');
  panel.scrollTop = panel.scrollHeight;
  const ctl = [...document.querySelectorAll('#joints input, #joints select')]
    .filter(x => !x.disabled && x.offsetParent).pop();
  ctl?.focus({ preventScroll: true });
  return { found: !!ctl, desc: ctl ? `${ctl.tagName}.${ctl.className}` : '' };
});
check('the joint tree has a control to focus', treeInfo.found);
const treeTop = await scrollOf('#panel');
await mark('#joints .joint');
await page.evaluate(async () => {
  const { viewer } = await import('./dom.js');
  const { buildJointRows } = await import('./tree.js');
  buildJointRows(viewer.robot);
});
await repainted('#joints .joint');
check('side panel keeps its scroll after the joint tree repaints',
      near(await scrollOf('#panel'), treeTop), String(treeTop));
const treeFocus = await focusDesc();
check('joint tree keeps its focused control',
      !!treeFocus && treeFocus.startsWith(treeInfo.desc), `${treeInfo.desc} vs ${treeFocus}`);
if (SHOT) { await page.screenshot({ path: SHOT + '-tree.png' }); }

await browser.close();
console.log(fails ? `\n${fails} FAILED` : '\nALL PASS');
process.exit(fails ? 1 : 0);
