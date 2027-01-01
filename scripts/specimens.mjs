// Foundries' own specimens, indexed at the maintainer's decision (bench/foundries.json): what each typeface page already
// shows. Two readers. Words the page sets in its own faces (a style's name in the style, a headline, a tester's opening
// line) are set again in that page, in the same font, at one size, black on white, and screenshotted: not a photograph of
// the page; a style shown by fewer lines than three takes the page's other lines of its typeface. Pictures that show one face are taken as they are. No words of ours are typed, no font file is kept, nothing
// here trains the model. robots.txt allows every page read (checked 2026-12-31); a site that answers 403 or 429 is left.
//
//   node scripts/specimens.mjs latinotype,naipe [--only recoleta,brinell]   -> .data/previews/specimens/<id>
import { chromium } from 'playwright'
import { appendFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { decodePng, inkBounds, padRegion, readJsonl, sha256, weightFromName } from './preview-lib.mjs'

const ROOT = '.data/previews/specimens', AGENT = 'font-recognition-research/1.0', PAUSE = 1500, LINES = 3
const slug = text => text.normalize('NFKD').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
const squash = text => text.normalize('NFKD').toLowerCase().replace(/[^a-z0-9]/g, '')
const now = () => new Date().toISOString().replace(/\.\d+Z$/, 'Z')
const title = text => text.replace(/\b[a-z]/g, c => c.toUpperCase())

/** Each site: its typeface pages, and either `text` (faces set on the page) or `pictures` (one face an image).
 *  `font` gives the name to read a page's own font name as, null for one that is not its typeface's; `named`: that name is
 *  the family's ("Suisse Works" on Suisse's page). */
export const SITES = {
  latinotype: { name: 'Latinotype', list: 'https://www.latinotype.com/sitemap.xml', page: /\/typefaces\/(?!new-releases|best-sellers|collections)[^/]+$/, family: /^(.+?)(?: Font| Typeface)?(?: Family)?(?: [—–-] [^|]+)? \|/, more: /^Show all \d+ styles$/ },
  naipe: { name: 'Naipe Foundry', list: 'https://store.naipefoundry.com/sitemap.xml', at: url => url.replace('www.', 'store.'), page: /\/fonts\/[^/]+$/, family: /^(.+?)(?:(?::| Typeface by| Color Font)[^|—]*)?(?: —| \|)/ },
  'studio-type': { name: 'Studio Type', list: 'https://studiotype.be/sitemap.xml', page: /\/fonts\/[^/]+$/, family: /^(.+?) ·/ },
  'gallery-type': { name: 'Gallery Type', list: 'https://gallerytype.com/sitemap.xml', page: /\/fonts\/(?:se-collection\/)?(?!se-collection$)[^/]+$/, family: /^(.+?) \|/ },
  typemates: { name: 'TypeMates', list: 'https://www.typemates.com/fonts', page: /^https:\/\/www\.typemates\.com\/fonts\/(?!inspiration$)[^/]+$/, family: /^(.+?) Font \|/, css: { 'netto-and-icons': 'netto' } },
  klim: { name: 'Klim Type Foundry', list: 'https://klim.co.nz/fonts/', page: /^https:\/\/klim\.co\.nz\/fonts\/[^/]+\/?$/, family: /^(.+?) fonts ·/, font: css => css.startsWith('k-') ? css.slice(2).replace(/-vf$/, '') : null },
  grilli: { name: 'Grilli Type', list: 'https://www.grillitype.com/sitemap.xml', page: /\/font\/[^/]+$/, family: /^(.+?) \|/, font: css => /Arabic|Hebrew|Thai|Korean|Devanagari|subset/i.test(css) ? null : css.replace(/-(Latin|Cyrillic|Greek|Vietnamese)(?=-)/g, '') },
  'swiss-typefaces': { name: 'Swiss Typefaces', list: 'https://www.swisstypefaces.com/fonts/', page: /^https:\/\/www\.swisstypefaces\.com\/fonts\/[^/]+\/$/, family: /^(.+?) –/, named: true, font: css => css === 'Suisse Intl' ? null : css.replace('’', "'").replace(/ VF Variable$/, '') },
  'production-type': { name: 'Production Type', list: 'https://productiontype.com/sitemap.xml', page: /\/font\/[^/]+$/, family: /^(.+?) \|/, font: css => css.replace(/ (?:name|display|text|tester)$/, '') },
  displaay: { name: 'Displaay', list: 'https://displaay.net/sitemap.xml', page: /\/typeface\/[^/]+$/, family: /^(.+?)(?: Latin)? - /, font: (css, slug) => css.startsWith('font-') ? slug : css },
  cotype: { name: 'CoType', list: 'https://cotypefoundry.com/sitemap-fonts.xml', page: /\/our-fonts\/[^/]+$/, family: /^(.+?) \|/, font: css => /-(glyphs|greek|cyrillic|thai|hebrew|arabic|hangul)$/.test(css) ? null : css },
  fontwerk: { name: 'Fontwerk', list: 'https://fontwerk.com/en/fonts', page: /^https:\/\/fontwerk\.com\/en\/fonts\/[^/?#]+$/, family: /^(.+?)(?: Collection)? [-–|] Fontwerk/, font: css => css.replace(/-sitewide$/, '') },
  'designers-foundry': { name: 'The Designers Foundry', list: 'https://www.thedesignersfoundry.com/sitemap-0.xml', page: /\/typeface\/(?!random$)[^/]+$/, family: /^(.+?) \|/, font: css => css.replace(/ Var\b/, '') },
  order: { name: 'Order Type Foundry', list: 'https://order.design/otf', page: /\/otf\/(?!eula$)[^/]+$/, named: true },
  'okay-type': { name: 'Okay Type', list: 'https://okaytype.com/', page: /^https:\/\/okaytype\.com\/[a-z-]+$/, family: /✶ (.+)$/ },
  'socio-type': { name: 'Sociotype', list: 'https://socio-type.com/', page: /^https:\/\/socio-type\.com\/(?!about|faq|licenses|privacy|trials)[a-z-]+$/, family: /^(.+?) - /, named: true, css: { 'ceno-meso': 'ceno' }, font: css => /^Main | (Regular|Italics)$/.test(css) ? null : css },
  arillatype: { name: 'Arillatype', list: 'https://arillatype.studio/sitemap.xml', page: /\/font\/[^/]+$/, family: /^(.+?) —/ },
  newglyph: { name: 'Newglyph', list: 'https://newglyph.com/product-sitemap.xml', page: /\/typeface\/(?!.*collection)[^/]+\/$/, family: /^(.+?) - /, font: css => css.replace(/ No Variable$/, ''), pause: 10000 },
  djr: { name: 'DJR', list: 'https://djr.com/', page: /^https:\/\/djr\.com\/(?!about|cart|font-of|Condor)[a-z0-9-]+$/, family: /^(.+?) \|/, font: css => /X$|Ornaments/.test(css) ? null : css.replace(/Web$/, '').replace(/ ?DJRVariable/, '').replace(/ I$/, ' Italic') },
  'good-type': { name: 'Good Type Foundry', list: 'https://goodtypefoundry.com/', page: /^https:\/\/goodtypefoundry\.com\/(?!about|career|cart|custom-fonts|eula|faq|goods|my-account)[a-z-]+\/?$/, family: /^(.+?) – / },
  signal: { name: 'Signal Type Foundry', list: 'https://signalfoundry.com/typefaces/thalo', page: /\/typefaces\/[^/]+$/, family: /^(.+?) \|/ },
  'local-type': { name: 'Local Type', list: 'https://localtype.co/project-sitemap.xml', page: /\/fonts\/[^/]+$/, family: /^(.+?)(?: Variable)? by / },
  'mira-mayne': { name: 'Mira Mayne', list: 'https://www.mira.design/typefaces/', page: /\/typefaces\/[^/]+\/$/, family: /^(.+?) - /, css: { 'mira-display': 'mirafont' }, style: 'Regular', pause: 10000 },
  'the-foundry-types': { name: 'The Foundry Types', list: 'https://www.thefoundrytypes.com/fonts/', page: /^https:\/\/www\.thefoundrytypes\.com\/fonts\/[^/]+\/$/, family: /^(.+?) (?:-|–|\|) /,
    pictures: () => [...document.images].map(i => ({ src: i.currentSrc || i.src, alt: i.alt })).flatMap(({ src }) => { const m = src.match(/([^/]+)_Weight(?:-\d+)?\.svg$/i); return m ? [{ src, label: m[1].replace(/_/g, ' ') }] : [] }) },
  floodfonts: { name: 'Floodfonts', list: ['https://www.floodfonts.com/'], pictures: () => [...document.querySelectorAll('a[href*="floodfonts.com/"] img.gifstill, a[href*="floodfonts.com/"] img:only-child')].map(i => ({ src: i.src, family: i.alt.replace(/ (Typeface|Font).*$/i, ''), url: i.closest('a').href })) },
  cast: { name: 'CAST', list: ['https://www.c-a-s-t.com/typefaces/'], split: true, pictures: () => [...document.querySelectorAll('article img[alt]')].filter(i => i.alt).map(i => ({ src: i.currentSrc || i.src, family: i.alt.trim(), url: i.closest('article').querySelector('a[href*="/typefaces/"]')?.href })) },
  muirmcneil: { name: 'MuirMcNeil', list: ['https://muirmcneil.com/typefaces/'], split: true, pictures: () => { // a family's title and its picture are two links to one page
    const named = new Map([...document.querySelectorAll('a[href*="/project/"]')].filter(a => a.textContent.trim()).map(a => [a.href, a.textContent.trim().split(' / ')[0].replace(/ (Type System|Typefaces?|Type Family)$/i, '')]))
    return [...document.querySelectorAll('a[href*="/project/"] img')].map(i => ({ src: i.currentSrc || i.src, url: i.closest('a').href })).filter(p => named.has(p.url) && !/evaluation|\/mtc\//.test(p.url)).map(p => ({ ...p, family: named.get(p.url) })) } },
  // Two lines at the head of each picture show the face's name, in kana or kanji and in Latin; the sample below them runs vertically.
  'design-signal': { name: 'Design Signal', list: ['https://design-signal.co.jp/typefaces/index.html'], scripts: ['Jpan', 'Latn'], crops: [{ x: 0, y: 0, width: 1, height: .0725 }, { x: 0, y: .0845, width: 1, height: .066 }],
    pictures: () => [...document.images].filter(i => i.naturalWidth === 326 && i.naturalHeight === 640).map(i => ({ src: i.src, family: i.alt, id: i.src.match(/([^/]+)\.png$/)[1], url: location.href })) },
}

// The words foundries shorten in font names; "Ult" alone is UltraLight on The Foundry Types' own pictures.
const SHORT = [[/\bIta?\b/g, 'Italic'], [/\bRec\b/g, 'Reclined'], [/\bLgt\b/g, 'Light'], [/\bB(l?)d\b/g, 'Bold'], [/\bMed\b/g, 'Medium'], [/\bReg\b/g, 'Regular'], [/\bNrm\b/g, 'Normal'], [/\bExt? (?=Bold|Light)/g, 'Extra '], [/\bUlt (?=Light)/g, 'Ultra '], [/\bUlt\b/g, 'UltraLight'], [/\bSemi\b(?! ?(Bold|Light))/g, 'SemiBold']]
/** A style's name from the page's own font name, less the family's: "rosco-jr-light-italic" is Light Italic. */
export function styleOf(cssName, family) {
  const spaced = cssName.replace(/___|[-_]/g, ' ').replace(/([a-z])([A-Z])/g, '$1 $2').replace(/\b(VF|Variable|Trial|Web|DEMO|Family)\b/g, ' ')
  const words = SHORT.reduce((name, [short, word]) => name.replace(short, word), spaced).replace(/\s+/g, ' ').trim().split(' ')
  let seen = ''; const own = squash(family)
  while (words.length && own.startsWith(seen + squash(words[0]))) seen += squash(words.shift())
  const style = words.filter(w => !/^normal$/i.test(w)).join(' ').replace(/\b(Extra|Semi|Ultra|Demi) (Light|Bold|Black|Thin)\b/gi, '$1$2')
  return title(style) || 'Regular'
}

/** The style a line names, alone or after its family: "Reckham №1 Demi Italic" is №1 Demi Italic; a sentence names none. */
export function styleIn(text, family) {
  const line = text.replace(/\s+/g, ' ').trim(), rest = line.toLowerCase().startsWith(family.toLowerCase() + ' ') ? line.slice(family.length + 1) : line
  return /^((text|display|headline|deck|micro|caption|condensed|compressed|narrow|extended|expanded|wide) )*(№\d+|((extra|semi|ultra|demi)[ -]?)?(hairline|air|thin|light|book|regular|medium|bold|black|heavy)|demi|italic|oblique)( (№\d+|((extra|semi|ultra)[ -]?)?(light|bold|black)|demi|medium|regular|book|thin|heavy|italic|oblique))*$/i.test(rest) ? rest : null
}

/** The weight and slope a style's name states; a numbered style (№74) states no weight. */
export const stated = style => ({
  weight: /^№\d+( italic)?$/i.test(style) ? null : /^air( italic)?$/i.test(style) ? 100 : weightFromName(style),  // CoType's Air, under its Thin
  slant: /retalic|reclined|obli|slant/i.test(style) ? 'oblique' : /\bital/i.test(style) ? 'italic' : 'upright',
})

const NAMES = { 100: 'Thin', 200: 'ExtraLight', 300: 'Light', 400: 'Regular', 500: 'Medium', 600: 'SemiBold', 700: 'Bold', 800: 'ExtraBold', 900: 'Black' }
/** A variable font's settings by axis: '"wght" 600, "slnt" -11' is { wght: 600, slnt: -11 }. */
export const axesOf = variation => Object.fromEntries([...variation.matchAll(/"(\w{4})"\s+(-?[\d.]+)/g)].map(([, tag, v]) => [tag, Number(v)]))

/** The style of a setting whose font's name states no weight: what that name adds to its family's, the weight's name (the
 *  page's own for it, in `called`, or the common one) and the slope; null where the weight has no name (a slider, a headline
 *  drawn to fit). */
export function settingStyle(style, { weight, style: slant, variation = '' }, called = new Map()) {
  const { wght = Number(weight), ital = 0, slnt = 0, MONO = 0 } = axesOf(variation), name = called.get(wght) ?? NAMES[wght]
  if (!name || MONO % 100) return null
  const words = [style === 'Regular' ? '' : style, MONO ? 'Mono' : '', name === 'Regular' ? '' : name, slant === 'italic' || ital || slnt ? 'Italic' : '']
  return words.filter(Boolean).join(' ') || 'Regular'
}

/** The site's typeface whose name a font's name starts with, the longest one: "Andes Neue Bold" is Andes Neue's, not Andes'. */
export const ownerOf = (cssName, slugs, css = {}) => slugs.filter(s => squash(cssName).startsWith(squash(css[s] ?? s))).sort((a, b) => squash(css[b] ?? b).length - squash(css[a] ?? a).length)[0] ?? null

/** The lines to keep of a face: distinct, in Latin unless the foundry's script is another, those with most letters first,
 *  the family's own name last (previews.py shows it). */
export function chooseLines(texts, family, latin = true) {
  const count = (t, set) => (t.match(set) ?? []).length
  const clean = [...new Set(texts.map(t => t.replace(/\s+/g, ' ').trim()))].filter(t => count(t, /\p{L}/gu) >= 4 && (latin ? count(t, /\p{Script=Latin}/gu) * 2 > count(t, /\p{L}/gu) : true))
  const letters = t => new Set(t.toLowerCase().match(/\p{L}/gu)).size, name = clean.find(t => squash(t) === squash(family))
  return [...clean.filter(t => t !== name).sort((a, b) => letters(b) - letters(a)).slice(0, LINES), ...name ? [name] : []]
}

// In the page: bring into view each line whose font is not registered yet (a style list loads each style as it is seen).
const reveal = async () => {
  const have = new Set([...document.fonts].map(f => f.family.replace(/["']/g, ''))), due = new Map()
  for (const el of document.querySelectorAll('body *')) { const font = getComputedStyle(el).fontFamily.split(',')[0].replace(/["']/g, '').trim(); if (el.childElementCount === 0 && el.textContent.trim().length > 3 && !have.has(font) && !/^(serif|sans-serif|monospace|system-ui|ui-.*|-apple-system|Arial|Helvetica.*|Times.*|Georgia)$/i.test(font)) due.set(font, el) }
  for (const el of due.values()) { el.scrollIntoView({ block: 'center', inline: 'center' }); await new Promise(r => setTimeout(r, 180)) }
  if (due.size) await new Promise(r => setTimeout(r, 1200))
  return due.size
}

// In the page, shadow trees included: every text set in one of the page's own fonts.
const readText = () => {
  const own = new Set([...document.fonts].map(f => f.family.replace(/["']/g, ''))), found = []
  const walk = root => { for (const el of root.querySelectorAll('*')) {
    if (el.shadowRoot) walk(el.shadowRoot)
    if (/^(SCRIPT|STYLE|TITLE|OPTION)$/.test(el.tagName)) continue
    const text = el.tagName === 'TEXTAREA' ? el.value : [...el.childNodes].filter(n => n.nodeType === 3).map(n => n.data).join('')
    if (text.trim().length < 4) continue
    const css = getComputedStyle(el), font = css.fontFamily.split(',')[0].replace(/["']/g, '').trim()
    if (own.has(font)) found.push({ font, text, weight: css.fontWeight, style: css.fontStyle, variation: css.fontVariationSettings, transform: css.textTransform })
  } }
  walk(document); return found
}

// In the page: the same words in the same font, alone on white; false where a letter would fall to another font.
const setLine = async ({ face, text }) => {
  const own = `"${face.font}"`, spec = `${face.style} ${face.weight} 96px ${own}`
  const loaded = await Promise.race([document.fonts.load(spec, text).catch(() => []), new Promise(r => setTimeout(r, 15000, []))])
  if (!loaded.length || loaded.some(f => f.status !== 'loaded')) return null
  const css = { fontVariationSettings: face.variation, fontWeight: face.weight, fontStyle: face.style, fontSize: '96px', whiteSpace: 'pre', letterSpacing: 'normal', textTransform: 'none', fontSynthesis: 'none' }
  const width = fallback => { const s = document.createElement('span'); Object.assign(s.style, css, { fontFamily: `${own}, ${fallback}`, position: 'absolute', visibility: 'hidden' }); s.textContent = text; document.body.append(s); const w = s.getBoundingClientRect().width; s.remove(); return w }
  if (Math.abs(width('monospace') - width('serif')) > .01) return null
  let line = document.getElementById('gpu-font-line')
  if (!line) {
    const sheet = document.createElement('dialog'); sheet.id = 'gpu-font-sheet'  // the top layer: over every banner and header
    line = document.createElement('div'); line.id = 'gpu-font-line'; sheet.append(line); document.body.append(sheet); sheet.showModal()
    sheet.style.cssText = 'all:initial;position:fixed;inset:0;margin:0;padding:0;border:0;width:100vw;height:100vh;max-width:none;max-height:none;background:#fff;display:block;overflow:hidden'
  }
  line.style.cssText = 'all:initial;position:absolute;left:0;top:0;display:inline-block;padding:32px;line-height:1.6;color:#000;background:#fff'
  Object.assign(line.style, css, { fontFamily: own }); line.textContent = text
  while (line.getBoundingClientRect().width > innerWidth && line.textContent.includes(' ')) line.textContent = line.textContent.replace(/\s+\S*$/, '')
  return line.getBoundingClientRect().width <= innerWidth ? line.textContent : null
}

/** The lines of a picture of one or two: rows of ink, a dot or a dotted letter's rows joined to their nearest neighbour
 *  until each is a line's height; two lines that touch are cut where the least ink runs between them. */
export function bands(image, ink) {
  const { width, channels, pixels } = image, paper = pixels[0], rows = []
  const inked = (x, y, delta) => Math.abs(pixels[(y * width + x) * channels] - paper) > delta
  const filled = (y, delta) => { let n = 0; for (let x = ink.x; x < ink.x + ink.width; x++) if (inked(x, y, delta)) n++; return n }
  const box = (y, end) => {
    let left = ink.x + ink.width, right = ink.x
    for (let row = y; row < end; row++) for (let x = ink.x; x < ink.x + ink.width; x++) if (inked(x, row, 6)) { left = Math.min(left, x); right = Math.max(right, x + 1) }
    return { x: left, y, width: right - left, height: end - y }
  }
  for (let y = ink.y, open = null; y <= ink.y + ink.height; y++) {
    const on = y < ink.y + ink.height && filled(y, 6)
    if (on) open ??= y
    else if (open !== null) { rows.push([open, y]); open = null }
  }
  // A "new" badge at the picture's head is no line: narrow, and too tall for the dot of an i.
  if (rows.length > 1 && box(...rows[0]).width < width * .1 && rows[0][1] - rows[0][0] > ink.height * .12) rows.shift()
  const height = rows.at(-1)[1] - rows[0][0]
  while (rows.length > 1) {
    const short = rows.findIndex(([a, b]) => b - a < height * .2); if (short < 0) break
    const above = short ? rows[short][0] - rows[short - 1][1] : Infinity, below = short < rows.length - 1 ? rows[short + 1][0] - rows[short][1] : Infinity, first = above < below ? short - 1 : short
    rows.splice(first, 2, [rows[first][0], rows[first + 1][1]])
  }
  if (rows.length === 1 && box(...rows[0]).width < height * 4.5) {
    const [top, end] = rows[0]; let cut = 0, least = Infinity
    for (let y = Math.round(top + height * .35); y < top + height * .65; y++) { const n = filled(y, 128); if (n < least) { least = n; cut = y } }
    rows.splice(0, 1, [top, cut], [cut, end])
  }
  return rows.map(row => box(...row))
}

const records = (site, id, { family, key = slug(family), style, slant, axes = {}, url, text, shot, region, image, n, how }) => {
  const familyId = `${id}:family:${key}`, faceId = `${id}:face:${key}${style ? `/${slug(style)}` : ''}`, record = `${faceId.replace(`${id}:face:`, `${id}-`).replace('/', '-')}-${n}`
  return { record, row: { schemaVersion: 1, id: record, sourceGroup: record, role: 'reference', source: { key: id, name: site.name, category: null, role: 'catalogue' }, familyId, faceId, family, foundry: site.name,
    styleName: style ? `${family} ${style}` : null, weight: style ? stated(style).weight : null, slant, axes, sourceUrl: url, capturedAt: now(), recipeId: 'provided-v1', text, scripts: site.scripts ?? ['Latn'],
    acquisition: how, render: {}, image: { path: `images/${record}.png`, width: image.width, height: image.height, sha256: sha256(shot) }, region: padRegion(region, site.split ? 2 : 8, image), evidence: `images/${record}.png`, flags: ['foundry-specimen'] } }
}

async function collect(id, browser, only) {
  const site = SITES[id], out = path.join(ROOT, id); await mkdir(`${out}/images`, { recursive: true })
  const done = new Set((await readJsonl(`${out}/progress.jsonl`).catch(() => [])).filter(p => p.status === 'done').map(p => p.url))
  const context = await browser.newContext({ viewport: { width: 2000, height: 1200 } })
  const page = await context.newPage(), blank = await context.newPage()
  const open = async (url, target = page) => { const r = await target.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 }); if ([403, 429].includes(r?.status())) throw Object.assign(new Error(`refused with ${r.status()}`), { stop: true }); return r }
  let pages = site.list
  if (typeof pages === 'string') {
    const text = /\.xml$/.test(pages) ? await (await fetch(pages, { headers: { 'user-agent': AGENT } })).text() : (await open(pages), await page.waitForTimeout(1500), await page.evaluate(() => [...document.querySelectorAll('a[href]')].map(a => `<loc>${a.href.split('#')[0]}</loc>`).join('')))
    pages = [...new Set([...text.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => m[1].trim()))].filter(url => site.page.test(url)).map(site.at ?? (url => url))
  }
  const slugOf = url => url.replace(/\/$/, '').split('/').pop().toLowerCase(), slugs = pages.map(slugOf), kept = await readJsonl(`${out}/manifest.jsonl`).catch(() => []), used = new Set(kept.map(r => r.id))
  // One drawing is one face: a cut sold twice (Garden Pro, Garden Essential) or a page that never changed font keeps its first name.
  const drawings = new Map(kept.map(r => [`${r.familyId} ${r.image.sha256}`, r.faceId]))
  let faces = 0, lines = 0
  const keep = async (shot, fields, how) => {
    const image = decodePng(shot), rows = []
    for (const [k, region] of fields.regions(image).entries()) { if (!region) continue; const { record, row } = records(site, id, { ...fields, shot, region, image, how, n: fields.n + k }); if (used.has(record)) continue
      const drawing = `${row.familyId} ${row.image.sha256}`; if ((drawings.get(drawing) ?? row.faceId) !== row.faceId) continue
      drawings.set(drawing, row.faceId); used.add(record); await writeFile(`${out}/images/${record}.png`, shot); rows.push(row) }
    if (rows.length) await appendFile(`${out}/manifest.jsonl`, rows.map(r => JSON.stringify(r)).join('\n') + '\n')
    lines += rows.length; return rows.length
  }
  for (const url of pages.filter(url => !done.has(url) && (!only.size || only.has(slugOf(url))))) try {
    await open(url); await page.waitForTimeout(1200)
    for (let i = 0; i < 14; i++) { await page.mouse.wheel(0, 1100); await page.waitForTimeout(220) }  // testers and pictures load as they are reached
    if (site.more) await page.evaluate(source => [...document.querySelectorAll('button')].find(b => new RegExp(source).test(b.innerText.trim()))?.click(), site.more.source)
    for (let pass = 0; pass < 3 && !site.pictures; pass++) if (!await page.evaluate(reveal)) break
    const heading = await page.title(), family = (heading.match(site.family ?? /^$/)?.[1] ?? heading.split(/ [|·–—-] /)[0]).trim(), held = new Set()
    if (site.pictures) {
      const pictures = new Map((await page.evaluate(site.pictures)).filter(p => p.src && !p.src.startsWith('data:') && (p.family || p.label)).map(p => [p.src, p]))
      for (const p of pictures.values()) {
        const own = p.family ?? family, style = p.label ? styleOf(p.label, own) : null
        if (held.has(`${own}/${style}`)) continue
        await blank.setContent(`<body style="margin:0;background:#fff"><img src="${p.src.replaceAll('"', '%22')}" style="display:block;padding:24px;${site.crops ? '' : 'width:1200px'}">`, { waitUntil: 'load', timeout: 30000 })
        const box = await blank.locator('img').evaluate(i => i.naturalWidth); if (!box) continue
        const shot = await blank.locator('img').screenshot({ animations: 'disabled' })
        const crop = image => site.crops ? site.crops.map(c => { const w = image.width - 48, h = image.height - 48; const within = { x: 24 + 4, y: Math.round(24 + c.y * h) + 3, width: w - 8, height: Math.round(c.height * h) - 6 }; return inkBounds(image, { within }) }) : ((ink => !ink ? [] : site.split ? bands(image, ink) : [ink])(inkBounds(image)))
        if (await keep(shot, { family: own, ...(p.id ? { key: slug(p.id) } : {}), style, slant: style ? stated(style).slant : null, url: p.url ?? url, text: null, regions: crop, n: 1 }, 'provided-image')) { held.add(`${own}/${style}`); faces++ }
        await page.waitForTimeout(250)
      }
    } else {
      const groups = new Map()
      for (const t of await page.evaluate(readText)) {
        const name = site.font ? site.font(t.font, slugOf(url)) : t.font
        if (!name || ownerOf(name, slugs, site.css) !== slugOf(url)) continue
        const varied = t.variation !== 'normal', key = [t.font, t.weight, t.style, varied ? t.variation : ''].join('|')
        ;(groups.get(key) ?? groups.set(key, { face: t, name, texts: [], varied }).get(key)).texts.push(t.text)
      }
      // A font named for a weight is that face. Any other is set at weights, by the page's style or a variable font's axis: a
      // setting is a face where the page names it or its weight, or where the weight is a named one.
      const added = name => site.named ? 'Regular' : styleOf(name, site.css?.[slugOf(url)] ?? slugOf(url)), called = new Map()
      const said = texts => texts.map(t => styleIn(t, family)).find(Boolean), weightOf = face => axesOf(face.variation).wght ?? Number(face.weight)
      for (const { face, name, texts } of groups.values()) { const own = said(texts); if (own && !/italic|oblique/i.test(own)) (called.get(name) ?? called.set(name, new Map()).get(name)).set(weightOf(face), own) }
      const styleFor = ({ face, name, texts, varied }) => {
        const own = said(texts), style = added(name)
        if (varied) return own && !/^(italic|oblique)$/i.test(own) ? own : settingStyle(style, face, called.get(name)) ?? own ?? null
        return site.style ?? (style !== 'Regular' && /thin|\bair\b|light|book|regular|medium|demi|bold|black|heavy/i.test(style) ? style : settingStyle(style, face, called.get(name)))
      }
      const nameless = groups.size > 0 && [...groups.values()].every(g => g.varied && !styleFor(g))
      for (const group of groups.values()) {
        const { face, name, texts, varied } = group, own = site.named ? name : family, style = styleFor(group)?.replace(/\bRegular (?=Italic$)/, ''); let n = 0
        if (!style && !nameless) continue
        if (held.has(`${own}/${style}`) && !nameless) continue
        const shown = chooseLines(texts, own, !site.scripts), others = [...groups.values()].filter(g => !site.named || g.name === name).flatMap(g => g.texts.filter(t => !styleIn(t, family)))
        for (const text of [...shown, ...chooseLines(others, own, !site.scripts).filter(t => !shown.includes(t)).slice(0, Math.max(0, LINES - shown.length))]) {
          const set = await page.evaluate(setLine, { face, text }); if (!set) continue
          const shot = await page.locator('#gpu-font-line').screenshot({ animations: 'disabled' })
          const axes = varied ? axesOf(face.variation) : {}
          n += await keep(shot, { family: own, style, axes: nameless ? {} : axes, slant: nameless ? null : stated(style).slant === 'upright' && (face.style === 'italic' || / italic$/i.test(family)) ? 'italic' : stated(style).slant, url, text: set, regions: image => [inkBounds(image)], n: (nameless ? lines : n) + 1 }, 'browser-screenshot')
        }
        if (n) { held.add(`${own}/${style}`); faces++ }
      }
    }
    await appendFile(`${out}/progress.jsonl`, JSON.stringify({ at: now(), url, status: held.size ? 'done' : 'empty', family, faces: held.size }) + '\n')
    console.log(`${id} ${family}: ${held.size} faces`); await page.waitForTimeout(site.pause ?? PAUSE)
  } catch (error) {
    console.log(`${id} ${url}: ${error.message.split('\n')[0]}`); await appendFile(`${out}/progress.jsonl`, JSON.stringify({ at: now(), url, status: 'failed', error: error.message.split('\n')[0] }) + '\n')
    if (error.stop) break
  }
  await context.close(); console.log(`== ${id}: ${faces} faces, ${lines} lines, of ${pages.length} pages`)
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const [ids = '', ...rest] = process.argv.slice(2), only = new Set((rest[rest.indexOf('--only') + 1] ?? '').split(',').filter(Boolean))
  const ledger = new Map(JSON.parse(await readFile('bench/foundries.json', 'utf8')).sources.map(s => [s.id, s]))
  for (const id of ids.split(',')) if (!SITES[id] || !ledger.get(id)?.decision?.ship) throw new Error(`${id}: no recorded decision to index it in bench/foundries.json`)
  const browser = await chromium.launch({ channel: 'chromium' })
  await Promise.all(ids.split(',').map(id => collect(id, browser, only).catch(error => console.log(`${id}: ${error.message.split('\n')[0]}`))))
  await browser.close()
}
