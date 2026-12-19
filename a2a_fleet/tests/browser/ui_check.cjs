// Drives the local runtime's screens in a real Chromium: sign in, ask pc-doctor,
// allow the read_file question on the consent card, read the answer.
//   node tests/browser/ui_check.cjs <login-url> [screenshot.png]
// Prints {cardText, output, errors} as JSON.
const { chromium } = require('playwright');

(async () => {
  const [loginUrl, screenshot] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: 1280, height: 860 },
    deviceScaleFactor: Number(process.env.SCALE || 1),
  });
  const errors = [];
  page.on('pageerror', (error) => errors.push(String(error)));
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });

  await page.goto(loginUrl);
  await page.locator('button.agent[data-id="pc-doctor"]').click();
  await page.fill('#text', process.env.QUESTION || '디스크가 왜 꽉 찼어?');
  await page.keyboard.press('Enter');
  const card = page.locator('.card.consent');
  await card.waitFor({ timeout: 30000 });
  const cardText = await card.innerText();
  await card.getByRole('button', { name: '허용' }).click();
  await page.waitForFunction(() => !document.querySelector('#send').disabled, null, { timeout: 30000 });
  const reply = page.locator('.message.agent').last();
  const output = (await reply.locator('.message-text').allInnerTexts()).join('\n');
  // The reply is a timeline: the text after the consent card holds what the PC sent.
  const order = await reply.evaluate((node) => [...node.children].map((child) => child.className));
  if (screenshot) await page.screenshot({ path: screenshot });
  console.log(JSON.stringify({ cardText, output, order, errors }));
  await browser.close();
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
