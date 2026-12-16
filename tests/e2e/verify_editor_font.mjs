// Editor typography: each display language gets its own font stack, the
// default text sizes stay the long-standing ones, and the A+ setting raises
// them, is remembered across reloads, and still fits the panel.
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});
const base = process.argv[2] ?? 'http://localhost:8090';
const failures = [];

// computed sizes (px) of a few representative elements, per text size
const SIZES = {
  default: { body: 13, langButton: 11, button: 13.333, status: 12 },
  large: { body: 14, langButton: 12, button: 13, status: 13 },
};
const FAMILIES = [
  ['en', 'Segoe UI'],
  ['zh-TW', 'Microsoft JhengHei UI'],
  ['zh-CN', 'Microsoft YaHei UI'],
  ['ja', 'Yu Gothic UI'],
];

function editorUrl(params) {
  const url = new URL(base);
  url.searchParams.set('lang', 'en');
  for (const [k, v] of Object.entries(params)) { url.searchParams.set(k, v); }
  return url.href;
}

async function open(page, params) {
  await page.goto(editorUrl(params), { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => document.querySelector('#log')?.textContent.includes('camera fitted'),
    { timeout: 60000 },
  );
}

function measure() {
  const panel = document.querySelector('#panel');
  const langButton = document.querySelector('#langbar button.active');
  const px = el => parseFloat(getComputedStyle(el).fontSize);
  return {
    lang: document.documentElement.lang,
    textSize: document.documentElement.dataset.textSize ?? 'default',
    body: px(document.body),
    langButton: px(langButton),
    button: px(document.querySelector('#fsbrowse')),
    status: px(document.querySelector('#status')),
    family: getComputedStyle(panel).fontFamily,
    controlFamily: getComputedStyle(langButton).fontFamily,
    overflow: panel.scrollWidth - panel.clientWidth,
  };
}

function check(label, fn) {
  try {
    fn();
    console.log('PASS', label);
  } catch (error) {
    failures.push(label);
    console.error('FAIL', label, error.message);
  }
}

try {
  const page = await browser.newPage();
  for (const viewport of [
    { width: 1366, height: 768 },
    { width: 1024, height: 768 },
  ]) {
    await page.setViewport(viewport);
    for (const size of ['default', 'large']) {
      await open(page, { textsize: size });
      for (const [lang, family] of FAMILIES) {
        await page.click(`#langbar button[data-lang="${lang}"]`);
        const r = await page.evaluate(measure);
        check(`${viewport.width} ${size} ${lang}`, () => {
          assert.equal(r.lang, lang);
          assert.equal(r.textSize, size);
          for (const [key, want] of Object.entries(SIZES[size])) {
            assert.ok(Math.abs(r[key] - want) < 0.01, `${key} ${r[key]} != ${want}`);
          }
          assert.ok(r.family.includes(family), r.family);
          // Chinese and Japanese controls take the panel font stack;
          // English ones keep the browser control font
          if (lang !== 'en') { assert.equal(r.controlFamily, r.family); }
          assert.ok(r.overflow <= 1, `panel scrolls horizontally (${r.overflow}px)`);
        });
      }
    }
  }

  // the A+ button flips the size and the choice survives a reload
  await page.setViewport({ width: 1366, height: 768 });
  await open(page, { textsize: 'default' });
  await page.click('#textsize');
  const clicked = await page.evaluate(measure);
  const pressed = await page.$eval('#textsize', b => b.getAttribute('aria-pressed'));
  await page.goto(new URL(base).href, { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#langbar button');
  const reloaded = await page.evaluate(measure);
  await page.click('#textsize');
  const back = await page.evaluate(measure);
  check('A+ toggles and persists', () => {
    assert.equal(clicked.textSize, 'large');
    assert.equal(clicked.body, SIZES.large.body);
    assert.equal(pressed, 'true');
    assert.equal(reloaded.textSize, 'large');
    assert.equal(back.textSize, 'default');
    assert.equal(back.body, SIZES.default.body);
  });
} finally {
  await browser.close();
}

assert.deepEqual(failures, []);
