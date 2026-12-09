// Failure diagnostics for the e2e scripts, loaded with
//   NODE_OPTIONS="--import ./diag.mjs"  E2E_DIAG_DIR=<dir>
// and inert when E2E_DIAG_DIR is unset.
//
// Every page a script opens records its console, page errors and failed
// requests.  Just before the browser closes (the scripts close it, then exit
// 1 on any FAIL) and on an uncaught error (a waitFor* timeout), each open
// page is saved as <script>-<n>.png plus <script>-<n>.log.  A script that
// exits 0 leaves nothing behind.
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const DIR = process.env.E2E_DIAG_DIR;
if (DIR) {
  fs.mkdirSync(DIR, { recursive: true });
  const script = path.basename(process.argv[1] ?? 'e2e', '.mjs');
  const pages = [];        // {page, lines}
  const written = [];      // files this run wrote
  const stamp = () => new Date().toISOString().slice(11, 23);

  const watch = page => {
    const rec = { page, lines: [] };
    pages.push(rec);
    page.on('console', m => rec.lines.push(`${stamp()} console.${m.type()} ${m.text()}`));
    page.on('pageerror', e => rec.lines.push(`${stamp()} pageerror ${e.stack ?? e.message}`));
    page.on('requestfailed', r =>
      rec.lines.push(`${stamp()} requestfailed ${r.url()} ${r.failure()?.errorText ?? ''}`));
    page.on('response', r => {
      if (r.status() >= 400) { rec.lines.push(`${stamp()} http ${r.status()} ${r.url()}`); }
    });
  };

  const dump = async why => {
    for (const [i, { page, lines }] of pages.entries()) {
      const base = path.join(DIR, `${script}-${i}`);
      fs.writeFileSync(`${base}.log`, [`# ${why}`, ...lines].join('\n') + '\n');
      written.push(`${base}.log`);
      if (page.isClosed()) { continue; }
      try {
        await page.screenshot({ path: `${base}.png`, fullPage: true });
        written.push(`${base}.png`);
      } catch (e) {
        fs.appendFileSync(`${base}.log`, `# screenshot failed: ${e.message}\n`);
      }
    }
  };

  const launch = puppeteer.launch.bind(puppeteer);
  puppeteer.launch = async (...args) => {
    const browser = await launch(...args);
    const newPage = browser.newPage.bind(browser);
    browser.newPage = async (...a) => {
      const page = await newPage(...a);
      watch(page);
      return page;
    };
    const close = browser.close.bind(browser);
    browser.close = async () => {
      await dump('browser closing');
      return close();
    };
    return browser;
  };

  const exit = process.exit.bind(process);
  process.exit = code => {
    if (!code) { written.forEach(f => fs.rmSync(f, { force: true })); }
    exit(code);
  };

  const fatal = async e => {
    console.error(e);
    await dump(`uncaught: ${e?.message ?? e}`);
    exit(1);
  };
  process.on('uncaughtException', fatal);
  process.on('unhandledRejection', fatal);
}
