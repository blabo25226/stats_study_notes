// 公式集の Markdown を HTML にする。make_pdf.py から呼ぶ。
// VS Code 拡張（Marp for VS Code、Markdown Preview Enhanced）に入っている KaTeX とスタイルを使う。
const fs = require('fs'), path = require('path'), os = require('os'), { pathToFileURL } = require('url');
const [, , src, out] = process.argv;
const ext = path.join(os.homedir(), '.vscode/extensions');
const find = p => {
  const d = fs.readdirSync(ext).find(x => x.startsWith(p));
  if (!d) { console.error('VS Code 拡張がない: ' + p); process.exit(2); }
  return path.join(ext, d);
};
const marp = path.join(find('marp-team.marp-vscode'), 'node_modules/@marp-team/marp-core/node_modules');
const mpe = path.join(find('shd101wyy.markdown-preview-enhanced'), 'crossnote');
const katex = require(path.join(marp, 'katex/dist/katex.js'));

let md = fs.readFileSync(src, 'utf8').replace(/\r\n/g, '\n');
const store = [];
let errors = 0;
const math = (tex, display) => {
  let html;
  try { html = katex.renderToString(tex.trim(), { displayMode: display, throwOnError: true, strict: false }); }
  catch (e) { errors++; console.error(e.message); html = '<b>ERROR</b>'; }
  store.push(html);
  return `@@M${store.length - 1}@@`;
};
md = md.replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => math(t, true));
md = md.replace(/\$([^$\n]+?)\$/g, (_, t) => math(t, false));
const inline = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
const body = md.split(/\n{2,}/).map(b => b.trim()).filter(Boolean).map(b => {
  const h = b.match(/^(#+) (.*)$/);
  if (h) return `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`;
  if (b.startsWith('- ')) return '<ul>' + b.split('\n').map(l => `<li>${inline(l.slice(2))}</li>`).join('\n') + '</ul>';
  return `<p>${inline(b).replace(/\n/g, '<br>\n')}</p>`;
}).join('\n').replace(/@@M(\d+)@@/g, (_, i) => store[+i]);
const css = `<link rel="stylesheet" href="${pathToFileURL(path.join(marp, 'katex/dist/katex.min.css'))}">`;
const theme = fs.readFileSync(path.join(mpe, 'styles/preview_theme/github-light.css'), 'utf8');
fs.writeFileSync(out, `<!DOCTYPE html><html><head><title>${path.basename(src, '.md')}</title><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
${css}<style>${theme}</style></head><body><div class="crossnote markdown-preview">
${body}
</div></body></html>`);
console.log('数式', store.length, '個、変換エラー', errors, '個');
process.exit(errors ? 1 : 0);
