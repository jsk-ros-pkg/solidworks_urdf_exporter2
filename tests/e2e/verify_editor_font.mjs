import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});
const url = new URL(process.argv[2] ?? 'http://localhost:8090');
url.searchParams.set('lang', 'en');
const failures = [];

try {
  const page = await browser.newPage();
  for (const viewport of [
    { width: 1366, height: 768 },
    { width: 1024, height: 768 },
  ]) {
    await page.setViewport(viewport);
    await page.goto(url.href, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(
      () => document.querySelector('#log')?.textContent.includes('camera fitted'),
      { timeout: 60000 },
    );

    for (const [lang, family] of [
      ['en', 'Segoe UI'],
      ['zh-TW', 'Microsoft JhengHei UI'],
      ['zh-CN', 'Microsoft YaHei UI'],
      ['ja', 'Yu Gothic UI'],
    ]) {
      await page.select('#langbar', lang);
      const result = await page.evaluate(() => {
        const panel = document.querySelector('#panel');
        const control = document.querySelector('#langbar');
        return {
          lang: document.documentElement.lang,
          size: getComputedStyle(document.body).fontSize,
          family: getComputedStyle(panel).fontFamily,
          controlFamily: getComputedStyle(control).fontFamily,
          controlSize: parseFloat(getComputedStyle(control).fontSize),
          overflow: panel.scrollWidth - panel.clientWidth,
        };
      });
      if (process.env.FONT_SCREENSHOT && viewport.width === 1366 && lang === 'zh-TW') {
        await page.screenshot({ path: process.env.FONT_SCREENSHOT });
      }
      try {
        assert.equal(result.lang, lang);
        assert.equal(result.size, '14px');
        assert.ok(result.family.includes(family), result.family);
        assert.equal(result.controlFamily, result.family);
        assert.ok(result.controlSize >= 12, 'language selector below 12px');
        assert.ok(result.overflow <= 1, 'panel scrolls horizontally');
        console.log('PASS', viewport.width, lang, result);
      } catch (error) {
        failures.push(lang);
        console.error('FAIL', viewport.width, lang, result, error.message);
      }
    }
  }
} finally {
  await browser.close();
}

assert.deepEqual(failures, []);
