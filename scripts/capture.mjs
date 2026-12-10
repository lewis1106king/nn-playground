import { chromium } from '@playwright/test';
import { mkdir } from 'node:fs/promises';

const baseURL = process.env.BASE_URL ?? 'http://127.0.0.1:5173/nn-playground/';
const outDir = 'docs';

async function trainUntil(page, accuracy) {
  await page.getByRole('button', { name: '학습 시작' }).click();
  await page.waitForFunction(
    (target) => Number(document.querySelector('[data-accuracy]')?.getAttribute('data-accuracy')) >= target,
    accuracy,
    { timeout: 20_000 },
  );
  await page.getByRole('button', { name: '일시정지' }).click();
}

const browser = await chromium.launch();
await mkdir(outDir, { recursive: true });

const shot = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
await shot.addInitScript(() => localStorage.setItem('nn-theme', 'light'));
await shot.goto(baseURL);
await shot.locator('[data-ready="true"]').waitFor();
await shot.evaluate(() => document.fonts.ready);
await trainUntil(shot, 0.9);
await shot.screenshot({ path: `${outDir}/hero.png` });

await shot.getByRole('button', { name: '다크 모드' }).click();
await shot.screenshot({ path: `${outDir}/dark.png` });
await shot.getByRole('button', { name: '라이트 모드' }).click();
await shot.getByRole('button', { name: '역전파 살펴보기' }).click();
await shot.getByRole('heading', { name: '입력' }).waitFor();
await shot.getByRole('button', { name: '다음' }).click();
await shot.getByRole('button', { name: '다음' }).click();
await shot.getByRole('heading', { name: /순전파/ }).waitFor();
await shot.screenshot({ path: `${outDir}/backprop.png` });
await shot.close();

const videoContext = await browser.newContext({
  viewport: { width: 1280, height: 800 },
  recordVideo: { dir: '/tmp/nn-video', size: { width: 1280, height: 800 } },
});
const page = await videoContext.newPage();
await page.addInitScript(() => localStorage.setItem('nn-theme', 'light'));
await page.goto(baseURL);
await page.locator('[data-ready="true"]').waitFor();
await page.evaluate(() => document.fonts.ready);
await page.waitForTimeout(400);
await trainUntil(page, 0.9);
await page.waitForTimeout(500);
await page.getByRole('button', { name: '역전파 살펴보기' }).click();
await page.getByRole('heading', { name: '입력' }).waitFor();
for (let i = 0; i < 3; i++) {
  await page.getByRole('button', { name: '다음' }).click();
  await page.waitForTimeout(700);
}
await page.keyboard.press('Escape');
await page.getByRole('radio', { name: '나선' }).click();
await page.waitForTimeout(400);
await page.getByRole('button', { name: '학습 시작' }).click();
await page.waitForTimeout(1800);
await page.getByRole('button', { name: '일시정지' }).click();
await page.waitForTimeout(300);
const video = page.video();
await page.close();
await videoContext.close();
const videoPath = await video?.path();
console.log(videoPath ?? 'no video');
await browser.close();
