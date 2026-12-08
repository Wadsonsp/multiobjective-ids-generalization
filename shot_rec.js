const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const errs = [];
  for (const w of [1280, 400]) {
    const p = await b.newPage({ viewport: { width: w, height: 1000 }, deviceScaleFactor: 1 });
    p.on('pageerror', e => errs.push(e.message));
    await p.goto('file://' + process.cwd() + '/pub/estudo/index.html'); await p.waitForTimeout(700);
    console.log(w, 'abas', await p.locator('#rail button').count(), 'primeira', (await p.locator('#rail button').first().innerText()).trim(),
      '| pre', await p.locator('#ex-b pre').count(), 'img', await p.locator('#ex-b img').count(), 'links', await p.locator('#ex-b a').count(),
      'overflow-x', await p.evaluate(() => document.documentElement.scrollWidth - window.innerWidth),
      'imgs ok', await p.evaluate(() => [...document.querySelectorAll('#ex-b img')].every(i => i.complete && i.naturalWidth > 0)),
      'CARDS', await p.evaluate(() => CARDS.length), 'tema Recomeço', await p.evaluate(() => CARDS.filter(c => c.t === 'Recomeço').length));
    if (w === 1280) {
      await p.screenshot({ path: 'rec_1.png' });
      await p.locator('#ex-b h3', { hasText: '9. Passo 5' }).scrollIntoViewIfNeeded(); await p.evaluate(() => window.scrollBy(0, 500)); await p.waitForTimeout(200);
      await p.screenshot({ path: 'rec_2.png' });
      require('fs').writeFileSync('rec_links.txt', (await p.evaluate(() => [...document.querySelectorAll('#ex-b a')].map(a => a.href))).join('\n'));
      for (const nome of ['Camada 1d', 'Guia das orientações']) { await p.locator('#rail button', { hasText: nome }).click(); await p.waitForTimeout(250); console.log('  ', nome, 'img', await p.locator('#ex-b img').count()); }
    }
    await p.close();
  }
  const p = await b.newPage(); p.on('pageerror', e => errs.push(e.message));
  await p.goto('file://' + process.cwd() + '/pub/flashcards/index.html'); await p.waitForTimeout(400);
  console.log('flashcards CARDS', await p.evaluate(() => CARDS.length), 'opções', await p.evaluate(() => [...document.querySelectorAll('select option')].map(o => o.textContent).join('|')));
  console.log('erros', JSON.stringify(errs)); await b.close();
})();
