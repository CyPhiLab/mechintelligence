// Export a page-sized SVG to PNG (300 dpi by default) and PDF (vector, live text).
// usage: node export.js out/concept.svg      (DPI=600 node export.js ... for a sharper PNG)
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const dpi = Number(process.env.DPI || 300);
  const b = await chromium.launch();
  for (const f of process.argv.slice(2)) {
    const svg = fs.readFileSync(f, 'utf8');
    const wi = parseFloat(svg.match(/width="([\d.]+)in"/)[1]);
    const hi = parseFloat(svg.match(/height="([\d.]+)in"/)[1]);
    const html = `<html><head><style>@page{size:${wi}in ${hi}in;margin:0}
      html,body{margin:0;padding:0} svg{display:block}</style></head><body>${svg}</body></html>`;
    const p = await b.newPage({ deviceScaleFactor: dpi / 96 });
    await p.setViewportSize({ width: Math.ceil(wi * 96), height: Math.ceil(hi * 96) });
    await p.setContent(html);
    await p.screenshot({ path: f.replace(/\.svg$/, '.png') });
    await p.pdf({ path: f.replace(/\.svg$/, '.pdf'), width: `${wi}in`, height: `${hi}in`,
                  printBackground: true, pageRanges: '1' });
    await p.close();
  }
  await b.close();
})();
