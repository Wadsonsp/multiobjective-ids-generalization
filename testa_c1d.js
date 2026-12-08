const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const errs = [];
  for (const w of [1280, 400]) {
    const p = await b.newPage({ viewport: { width: w, height: 900 }, deviceScaleFactor: 1 });
    p.on('pageerror', e => errs.push(e.message));
    await p.goto('file://' + process.cwd() + '/estudo.html'); await p.waitForTimeout(400);
    await p.locator('#rail button', { hasText: 'Camada 1d' }).click(); await p.waitForTimeout(300);
    console.log(w, 'tabs', await p.locator('#rail button').count(), 'ex', (await p.locator('#ex-b').innerText()).length, 'lu', (await p.locator('#lu-b').innerText()).length,
      'overflow-x', await p.evaluate(() => document.documentElement.scrollWidth - window.innerWidth));
    await p.screenshot({ path: 'shot_c1d_' + w + '.png', fullPage: false });
    await p.close();
  }
  const p = await b.newPage(); p.on('pageerror', e => errs.push('flash: ' + e.message));
  await p.goto('file://' + process.cwd() + '/flashcards.html'); await p.waitForTimeout(300);
  console.log('flash', (await p.locator('body').innerText()).match(/1\/\d+/)[0]);
  console.log('erros', JSON.stringify(errs)); await b.close();
})();
