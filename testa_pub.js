const { chromium } = require('playwright');
(async () => { const b = await chromium.launch(); const errs = [];
  for (const n of ['estudo', 'flashcards']) { const p = await b.newPage({ viewport: { width: 400, height: 900 } }); p.on('pageerror', e => errs.push(n + ': ' + e.message));
    await p.goto('file://' + process.cwd() + '/pub/' + n + '/index.html'); await p.waitForTimeout(500);
    console.log(n, 'CARDS', await p.evaluate(() => CARDS.length), 'overflow-x', await p.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), 'title', await p.title()); await p.close(); }
  console.log('erros', JSON.stringify(errs)); await b.close(); })();
