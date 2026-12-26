import assert from 'node:assert/strict';
import { chromium } from '../../webapp/node_modules/playwright/index.mjs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { readFile } from 'node:fs/promises';

const data = JSON.parse(await readFile('docs/deeppcb-evaluation.json', 'utf8'));
const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH});
const errors = [];
const url = file => pathToFileURL(resolve('docs', file)).href;
try {
  for (const width of [320, 390, 768, 900, 1056, 1440]) {
    const page = await browser.newPage({
      viewport: {width, height: 880}, colorScheme: width === 900 ? 'dark' : 'light',
    });
    page.setDefaultTimeout(3500);
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
    const checkSize = async () => {
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'overflow ' + width);
    };
    const screen = async label => {
      if (process.env.QA_DIR) await page.screenshot({path: resolve(process.env.QA_DIR, label + '-' + width + '.png')});
    };
    await page.goto(url('index.html'));
    await page.locator('.ready #step').waitFor();
    await page.locator('.product img').evaluate(img => img.decode());
    await checkSize();
    await screen('overview');
    assert.equal(await page.locator('h1').count(), 1);
    assert(await page.evaluate(() => [...document.querySelectorAll('a[href^="#"]')].every(a => document.getElementById(a.hash.slice(1)))));
    assert(await page.evaluate(() => {
      const ids = [...document.querySelectorAll('[id]')].map(el => el.id);
      return new Set(ids).size === ids.length;
    }));
    assert.equal(await page.locator('#results tbody tr').count(), 5);
    await page.locator('#results').evaluate(el => el.scrollIntoView());
    await screen('results');
    await page.locator('.overview a[href="#runtime"]').press('Enter');
    assert.equal(new URL(page.url()).hash, '#runtime');
    const runtime = await page.locator('#runtime').innerText();
    for (const key of ['React', 'FastAPI', 'SQLite', 'MPS', 'Colab', 'ZIP']) assert(runtime.includes(key));
    await screen('runtime');
    await page.locator('#how').evaluate(el => el.scrollIntoView());
    await screen('decisions');
    const rows = await page.locator('#experiment tbody tr').allTextContents();
    for (const [i, prop] of ['detections','matched','extra','missing','recall'].entries()) {
      for (const profile of [data.operating_point, data.recall_profile]) {
        const value = prop === 'recall' ? (100 * profile[prop]).toFixed(1) + '%' : profile[prop].toLocaleString('en-US');
        assert(rows[i].includes(value), rows[i]);
      }
    }
    const step = page.locator('#step');
    for (const [i, n] of [3, 4, 4].entries()) {
      await page.locator('#samples button').nth(i).click();
      await page.locator('#photo').evaluate(img => img.decode());
      await page.locator('#why').evaluate(el => el.scrollIntoView());
      await checkSize();
      assert.equal(await page.locator('.box').count(), n);
      assert.equal(await page.locator('.exports').isVisible(), false);
      await screen('sample' + i);
      for (const [view, count] of [['sam3', 2], ['gdino', [3, 4, 3][i]], ['merged', n]]) {
        await page.locator('[data-view=' + view + ']').click();
        assert.equal(await page.locator('.box').count(), count);
        await checkSize();
      }
      await page.locator('#original').click();
      assert.equal(await page.locator('#boxes').isVisible(), false);
      await page.locator('#original').click();
      await step.press('Enter');
      assert.equal(await page.locator('.box').count(), 2);
      await step.press('Space');
      assert(await page.locator('.exports').isVisible());
      const name = ['fetch', 'street', 'cafe'][i];
      assert.equal(await page.getByText('YOLO TXT').getAttribute('href'), 'examples/' + name + '.txt');
      const labels = await readFile('docs/examples/' + name + '.txt', 'utf8');
      assert.equal(labels.trim().split('\n').length, 2);
      await checkSize();
      await step.click();
      assert.equal(await page.locator('.box').count(), n);
    }
    await page.locator('#proof').scrollIntoViewIfNeeded();
    await screen('proof');
    await page.locator('#experiment').evaluate(e => e.scrollIntoView());
    await screen('lab');
    const impact = page.locator('#impact');
    assert.match(await impact.innerText(), /누락 664개 감소 · 오탐 2,374개 증가/);
    await page.locator('[data-preset=standard]').click();
    assert.match(await impact.innerText(), /누락 변동 없음 · 오탐 변동 없음/);
    await page.locator('#threshold').press('Home');
    await page.locator('#threshold').press('ArrowRight');
    assert.match(await impact.innerText(), /누락 523개 감소/);
    await page.locator('#augment').check();
    assert.match(await impact.innerText(), /누락 664개 감소/);
    await page.locator('#defect').selectOption('open');
    assert.match(await page.locator('#tracks').innerText(), /424개 검토/);
    await page.locator('#threshold').press('End');
    assert.equal(await page.locator('#threshold-value').innerText(), '0.80');
    await page.locator('[data-preset=tta]').click();
    assert.equal(await page.locator('#threshold-value').innerText(), '0.10');
    for (const summary of await page.locator('summary').all()) await summary.click();
    await page.evaluate(() => Promise.all([...document.images].map(img => img.decode())));
    await checkSize();
    await page.close();
    console.log('OK', width);
  }
  const fallback = await browser.newPage({javaScriptEnabled: false});
  await fallback.goto(url('index.html'));
  assert(await fallback.locator('.fallback').isVisible());
  await fallback.locator('.fallback').evaluate(img => img.decode());
  assert(!(await fallback.locator('#step').isVisible()));
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
