// Drives the local runtime's screens in a real Chromium through the PC-side agent forms:
// report-builder (install card, then the agent's own question, answered in the text box) and
// notes-assistant (install card for its MCP server on the PC, then the tool-call card).
//   node tests/browser/ui_pc_tools.cjs <login-url> [screenshot.png]
// Prints {cards, reportOutput, notesOutput, errors} as JSON.
const { chromium } = require('playwright');

async function run(page, agent, text, steps) {
  await page.locator(`button.agent[data-id="${agent}"]`).click();
  await page.fill('#text', text);
  await page.keyboard.press('Enter');
  const cards = [];
  for (const step of steps) {
    const card = page.locator(`.card.${step.card}:not(.done)`).last();
    await card.waitFor({ timeout: 30000 });
    cards.push(await card.innerText());
    if (step.type) {
      await card.locator('input').fill(step.type);
      await card.getByRole('button', { name: '답하기' }).click();
    } else {
      await card.getByRole('button', { name: step.button }).click();
    }
    await card.evaluate((node) => node.classList.add('done'));
  }
  await page.waitForFunction(() => !document.querySelector('#send').disabled, null, { timeout: 30000 });
  const reply = page.locator('.message.agent').last();
  return { cards, output: (await reply.locator('.message-text').allInnerTexts()).join('\n') };
}

(async () => {
  const [loginUrl, screenshot] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: Number(process.env.SCALE || 1) });
  const errors = [];
  page.on('pageerror', (error) => errors.push(String(error)));
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
  await page.goto(loginUrl);

  const report = await run(page, 'report-builder', 'A팀 주간 보고', [
    { card: 'consent', button: '설치' },
    { card: 'question', type: '12월 셋째 주' },
  ]);
  const notes = await run(page, 'notes-assistant', '우유 사기 메모해줘', [
    { card: 'consent', button: '설치' },
    { card: 'consent', button: '허용' },
  ]);
  if (screenshot) await page.screenshot({ path: screenshot, fullPage: true });
  console.log(JSON.stringify({ cards: [...report.cards, ...notes.cards], reportOutput: report.output, notesOutput: notes.output, errors }));
  await browser.close();
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
