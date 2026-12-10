import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  args: (process.env.CHROME_ARGS ?? '').split(',').filter(Boolean),
});
try {
  const url = new URL(process.argv[2]);
  for (const [locale, lang, font] of [
    ['zh-HK', 'zh-TW', 'Microsoft JhengHei UI'],
    ['zh-MO', 'zh-TW', 'Microsoft JhengHei UI'],
    ['zh-Hant-HK', 'zh-TW', 'Microsoft JhengHei UI'],
    ['zh-SG', 'zh-CN', 'Microsoft YaHei UI'],
  ]) {
    const context = await browser.createBrowserContext();
    const page = await context.newPage();
    await page.setViewport({ width: 1366, height: 768 });
    await page.evaluateOnNewDocument(() => {
      Object.defineProperty(navigator, 'languages', { get: () => ['en-US'] });
    });
    url.searchParams.set('lang', locale);
    await page.goto(url.href, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => {
      const fitted = window.t?.('fit.ok');
      return fitted && document.querySelector('#log')?.textContent.includes(fitted);
    }, { timeout: 60000 });
    const actual = await page.evaluate(() => ({
      lang: document.documentElement.lang,
      font: getComputedStyle(document.querySelector('#panel')).fontFamily,
      saved: localStorage.getItem('sw2robot.lang'),
    }));
    if (locale === 'zh-HK' && process.argv[3]) {
      await page.screenshot({ path: process.argv[3] });
    }
    assert.equal(actual.lang, lang, `${locale} selected ${actual.lang} (${actual.font})`);
    assert.ok(actual.font.includes(font), actual.font);
    assert.equal(actual.saved, lang);
    console.log('PASS', locale, actual);
    await context.close();
  }
} finally {
  await browser.close();
}
