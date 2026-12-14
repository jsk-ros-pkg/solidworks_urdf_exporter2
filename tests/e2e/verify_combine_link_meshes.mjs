// Usage: node verify_combine_link_meshes.mjs <editor-url> [screenshot]
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const [base, screenshot] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH,
  headless: true,
  args: ['--no-sandbox', ...(process.env.CHROME_ARGS ?? '').split(',').filter(Boolean)],
});
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 1500, height: 950 });
  page.on('dialog', dialog => dialog.accept());
  await page.goto(base + '?lang=en', { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => document.querySelector('urdf-manipulator')?.robot,
    { timeout: 60000 });

  assert.equal(await page.$eval('#combinelinkmeshes', input => input.checked), false);
  await page.click('#combinelinkmeshes');
  await page.click('#mergefixed');
  if (screenshot) await (await page.$('#exportbox')).screenshot({ path: screenshot });

  const exportStarted = page.waitForRequest(request => {
    const url = new URL(request.url());
    return url.pathname === '/api/export/zip/start'
      && url.searchParams.get('combine_link_meshes') === '1'
      && url.searchParams.get('mergefixed') === '1';
  });
  const downloaded = page.waitForResponse(response =>
    new URL(response.url()).pathname === '/api/export/zip/download', { timeout: 90000 });
  await page.$eval('#expros2', button => button.click());
  await exportStarted;
  const response = await downloaded;
  assert.equal(response.status(), 200);
  assert.match(response.headers()['content-type'], /zip/);
  console.log('Verified opt-in checkbox, ROS 2 export request, and ZIP download.');
} finally {
  await browser.close();
}
