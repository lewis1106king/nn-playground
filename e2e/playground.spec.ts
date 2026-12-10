import { expect, test } from '@playwright/test';

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('nn-theme', 'light'));
  await page.goto('/');
  await expect(page.locator('[data-ready="true"]')).toBeVisible();
});

test('데이터 선택이 주소에 남는다', async ({ page }) => {
  await page.getByRole('radio', { name: 'XOR' }).click();
  await expect(page).toHaveURL(/ds=xor/);
  await page.getByRole('radio', { name: '나선' }).click();
  await expect(page).toHaveURL(/ds=spiral/);
});

test('은닉층을 추가하고 뺄 수 있다', async ({ page }) => {
  await expect(page.getByRole('button', { name: /층 삭제/ })).toHaveCount(2);
  await page.getByRole('button', { name: '층 추가' }).click();
  await expect(page.getByRole('button', { name: /층 삭제/ })).toHaveCount(3);
  await page.getByRole('button', { name: '은닉 3층 삭제' }).click();
  await expect(page.getByRole('button', { name: /층 삭제/ })).toHaveCount(2);
});

test('학습하면 단계가 올라가고 멈출 수 있다', async ({ page }) => {
  await page.getByRole('button', { name: '학습 시작' }).click();
  await page.waitForFunction(() => {
    const node = document.querySelector('[data-epoch]');
    return Number(node?.getAttribute('data-epoch')) >= 2;
  });
  await page.getByRole('button', { name: '일시정지' }).click();
  await page.waitForTimeout(1000);
  const epoch = Number(await page.locator('[data-epoch]').getAttribute('data-epoch'));
  await page.waitForTimeout(700);
  const later = Number(await page.locator('[data-epoch]').getAttribute('data-epoch'));
  expect(later).toBe(epoch);
  expect(epoch).toBeGreaterThan(0);
});

test('역전파 설명을 단계별로 본다', async ({ page }) => {
  await page.getByRole('button', { name: '역전파 살펴보기' }).click();
  await expect(page.getByRole('heading', { name: '입력' })).toBeVisible();
  await page.getByRole('button', { name: '다음' }).click();
  await expect(page.getByRole('heading', { name: /순전파/ })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('heading', { name: '입력' })).toHaveCount(0);
});

test('다크 모드로 바꿨다가 되돌린다', async ({ page }) => {
  await page.getByRole('button', { name: '다크 모드' }).click();
  await expect(page.locator('html')).toHaveClass(/dark/);
  await page.getByRole('button', { name: '라이트 모드' }).click();
  await expect(page.locator('html')).not.toHaveClass(/dark/);
});

test('스페이스로 학습을 시작한다', async ({ page }) => {
  await page.getByRole('heading', { name: '신경망 놀이터' }).click();
  await page.keyboard.press('Space');
  await expect(page.getByRole('button', { name: '일시정지' })).toBeVisible();
});

test('직접 그린 점이 주소에 담긴다', async ({ page }) => {
  await page.getByRole('radio', { name: '직접 그리기' }).click();
  await expect(page.getByText('점 0개')).toBeVisible();
  const canvas = page.getByTestId('decision');
  const box = await canvas.boundingBox();
  if (!box) throw new Error('canvas missing');
  await canvas.click({ position: { x: box.width / 2, y: box.height / 2 } });
  await expect(page.getByText('점 1개')).toBeVisible();
  await expect(page).toHaveURL(/pts=/);
});

test('링크 복사를 알린다', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.getByRole('button', { name: '링크 복사' }).click();
  await expect(page.getByRole('status')).toHaveText('링크를 복사했습니다');
  const text = await page.evaluate(() => navigator.clipboard.readText());
  expect(text).toContain('ds=');
});
