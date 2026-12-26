// 실행 방법은 이 폴더의 README.md 참고. 정적 HTML을 이미지로 렌더링한다.
import { chromium } from '../../webapp/node_modules/playwright/index.mjs';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, unlinkSync, rmdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
const url = file => pathToFileURL(resolve('docs', file)).href;
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, colorScheme: 'light' });
  await page.goto(url('index.html'));
  const scene = page.locator('.scene');
  const style = await page.addStyleTag({ content: `
    .scene { position:fixed; inset:0 auto auto 0; z-index:5; width:1536px; border-radius:0; pointer-events:none; }
  ` });
  const dir = mkdtempSync(resolve(tmpdir(), 'autolabel-render-'));
  await page.setViewportSize({width: 1536, height: 1024});
  const input = resolve(dir, 'review-example.png');
  await scene.screenshot({ path: input });
  try {
    execFileSync('cwebp', ['-quiet', '-q', '92', '-sharp_yuv', input, '-o', 'docs/review-example.webp']);
  } finally {
    unlinkSync(input);
    rmdirSync(dir);
  }
  await style.evaluate(el => el.remove());
  await page.reload();
  await page.setViewportSize({ width: 1200, height: 630 });
  await page.addStyleTag({content: `
    body { background:#f3f7ff; }
    nav, main > section, .hero, footer, figcaption, .skip { display:none; }
    .overview { display:flex; gap:0; align-items:center; justify-content:space-between;
      margin:auto; padding:0; width:1100px; height:630px; }
    .product { width:660px; }
    .overview .brand { font-size:38px; gap:12px; margin-bottom:48px; }
    .brand img { width:46px; height:46px; }
    h1 { font-size:47px; line-height:1.29; }
    .caption { font-size:22px; margin-top:25px; font-weight:550; }
  `});
  await page.evaluate(() => {
    const copy = document.querySelector('.overview > div');
    copy.replaceChildren(document.querySelector('.brand').cloneNode(true), copy.querySelector('h1'));
    copy.insertAdjacentHTML('beforeend', '<p class="caption">Apple Silicon Mac에서 개발한<br>개인용 로컬 웹 앱</p>');
  });
  await page.locator('.product img').evaluate(img => img.decode());
  await page.locator('.overview').evaluate(el => el.scrollIntoView());
  await page.screenshot({path:'docs/og.png'});
  // 선택 사항. 별도 테스트 DB에 실제 모델의 검수 전 초안 한 장을 저장한 뒤 실행한다.
  if (process.env.CAPTURE_REVIEW === '1') {
    const app = await browser.newPage({viewport: {width: 1440, height: 900}});
    await app.goto(process.env.APP_URL || 'http://127.0.0.1:5274/');
    await app.getByText('일상 사물 검수', {exact:true}).click({timeout: 5000});
    await app.getByText('두 모델 일치 2', {exact:true}).waitFor({timeout: 5000});
    await app.locator('canvas').first().waitFor();
    await app.waitForLoadState('networkidle');
    await app.screenshot({path: 'docs/workspace.png'});
    // 세 장을 승인한 뒤 앱이 집계한 비교 창
    for (let n = 1; n <= 3; n++) {
      await app.keyboard.press('a');
      await app.getByText(`${n}/3 승인`, {exact:true}).waitFor({timeout: 5000});
    }
    await app.waitForTimeout(3500); // 승인 알림이 사라진 뒤 찍는다
    await app.setViewportSize({width: 1440, height: 1100});
    await app.locator('.setup-toggle').click();
    await app.locator('details.advanced > summary').click();
    await app.getByRole('button', {name: /기반 모델 비교/}).click();
    await app.locator('.fp-scores').first().waitFor();
    await app.waitForTimeout(300);
    await app.screenshot({path: 'docs/model-comparison.png'});
  }
} finally {
  await browser.close();
}
