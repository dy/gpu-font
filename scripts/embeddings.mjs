// Every real picture with a known font read once through the shipped encoder, so a ranking is tried in seconds without the
// browser: the forum's requests, the web screens, the WhatFontIs photographs and Wikipedia's specimens, each crop as the page reads it
// (src/clean.mjs readings), one unit embedding a reading and the detected script. Resumable; held-out pictures first.
//
//   node scripts/embeddings.mjs [forum|screens|photos|specimens ...]     needs `npm run demo` -> .data/reads/<encoder>/<set>.jsonl
import { readFile, mkdir, appendFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { extname } from 'node:path'
import { chromium } from 'playwright'
import { catalogNames } from './photos.mjs'
import { familyOf, plain, siteRole, unnamed, WEB, webRecords } from './screens.mjs'
import { threadRole, lineOf, padded, previewText } from './forum.mjs'
import { whatfontisSet } from './whatfontis.mjs'

const PAGES = 3, TYPES = { '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.webp': 'image/webp' }
const WHOLE = [0, 0, 1e9, 1e9]
const jsonl = async file => (await readFile(file, 'utf8')).trim().split('\n').filter(Boolean).map(line => JSON.parse(line))
const order = text => createHash('sha1').update(text).digest('hex')

/** At most `cap` of each group, in an order fixed by each item's hash. */
export function capped(items, group, cap) {
  const counts = new Map()
  return items.toSorted((a, b) => order(a.id) < order(b.id) ? -1 : 1).filter(item => { const key = group(item), n = counts.get(key) ?? 0; counts.set(key, n + 1); return n < cap })
}

/** Every held-out line, and of each font six hundred that may be learned from, six a site at most. */
async function websites(set) {
  const names = await catalogNames()
  const lines = (await webRecords(set)).filter(r => !unnamed(r.font?.family)).map(r => ({ id: r.image, role: siteRole(r.origin), name: r.font.family, family: familyOf(r.font.family, names)?.family ?? plain(r.font.family), text: r.text, px: r.css.fontSize, weight: r.css.fontWeight, origin: r.origin, path: `${WEB[set]}/${r.image}`, box: WHOLE }))
  const development = lines.filter(i => i.role === 'development')
  return [...lines.filter(i => i.role === 'held-out'), ...capped(capped(development, i => `${i.family}|${i.origin}`, 6), i => i.family, 600)]
}

const SETS = {
  /** Every answered thread, those held out first; every answer, indexed or not. */
  async forum() {
    const root = '.data/forum/dafont', boxes = new Map((await jsonl(`${root}/boxes.jsonl`)).map(b => [b.file, b]))
    const items = (await jsonl(`${root}/requests.jsonl`)).filter(r => r.identified?.length && r.files?.length).sort((a, b) => b.id - a.id).flatMap(r => {
      const line = lineOf(boxes.get(r.files[0].file)?.lines ?? [], previewText(r.identified[0].url))
      return line ? [{ id: String(r.id), role: threadRole(r.id), name: r.identified[0].name, url: r.identified[0].url, text: line.text, px: line.box[3] - line.box[1], path: `${root}/images/${r.files[0].file}`, box: padded(line.box) }] : []
    })
    return [...items.filter(i => i.role === 'fresh'), ...items.filter(i => i.role === 'held-out'), ...items.filter(i => i.role === 'development')]
  },
  /** Website lines at one pixel a point, at two as a Retina screen has, and those of sites visited for a font seldom seen. */
  ...Object.fromEntries(Object.keys(WEB).map(set => [set, () => websites(set)])),
  async photos() {
    const items = (await whatfontisSet()).indexed.map(({ label, truth, final, path, box }) => ({ id: String(label.id), role: final ? 'held-out' : 'development', name: truth.family, family: truth.family, text: label.text, path, box }))
    return items.sort((a, b) => (a.role === 'development') - (b.role === 'development'))
  },
  /** Each line of letters in the pictures of Wikipedia's articles on typefaces (scripts/wikipedia_specimens.py). */
  async specimens() {
    const root = '.data/photos/wikipedia', boxes = new Map((await jsonl(`${root}/boxes.jsonl`)).map(b => [b.file, b]))
    return (await jsonl(`${root}/articles.jsonl`)).flatMap(({ article, font, title, files }) => files.flatMap(file => lettered(boxes.get(file)?.lines ?? []).map((line, i) => ({ id: `${article}#${file}#${i}`, role: 'development', name: font, title, article, text: line.text, px: line.box[3] - line.box[1], path: `${root}/images/${boxes.get(file).path}`, box: padded(line.box) }))))
  },
  /** The same lines of the pictures Fonts In Use's feed shows (scripts/uses.mjs); which of its typefaces a line is set in, nobody wrote. */
  async uses() {
    const root = '.data/photos/uses', boxes = new Map((await jsonl(`${root}/boxes.jsonl`)).map(b => [b.file, b]))
    return (await jsonl(`${root}/uses.jsonl`)).flatMap(({ file, names }) => lettered(boxes.get(file)?.lines ?? []).map((line, i) => ({ id: `${file}#${i}`, role: 'held-out', name: names[0], names, file, text: line.text, px: line.box[3] - line.box[1], path: `${root}/images/${file}`, box: padded(line.box) })))
  }
}
/** The lines worth reading of a specimen, a dozen at most and the largest first: read with confidence, of four letters or digits and more, twelve pixels tall and wider than tall. */
export const lettered = lines => lines.filter(({ box: [x0, y0, x1, y1], text, confidence }) => confidence >= .5 && (text.match(/[\p{L}\p{N}]/gu) ?? []).length >= 4 && y1 - y0 >= 12 && x1 - x0 > y1 - y0).slice(0, 12)

async function read(set, items, folder) {
  const file = `${folder}/${set}.jsonl`, done = new Set((await jsonl(file).catch(() => [])).map(r => r.id)), queue = items.filter(i => !done.has(i.id))
  console.log(`${set}: ${items.length} pictures, ${queue.length} to read`)
  let next = 0, count = 0
  const worker = async () => {
    const launch = () => chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', ...(process.platform === 'darwin' ? ['--use-angle=metal'] : [])] })
    let browser = await launch()
    try {
      const fresh = async (tries = 3) => {
        try { if (!browser.isConnected()) browser = await launch(); return await open() } catch (error) {  // a crash can take the whole browser
          if (tries === 1) throw error
          await browser.close().catch(() => {}); browser = await launch(); return fresh(tries - 1)
        }
      }
      const open = async () => {
        const page = await browser.newPage()
        await page.route('**/embeddings', route => route.fulfill({ contentType: 'text/html', body: '<title>Embeddings</title>' }))
        await page.route('**/picture/*', async route => { const { path } = queue[Number(new URL(route.request().url()).pathname.split('/').pop())]; route.fulfill({ contentType: TYPES[extname(path).toLowerCase()] ?? 'application/octet-stream', body: await readFile(path) }) })
        await page.goto('http://localhost:4179/embeddings')
        await page.evaluate(async () => {
          const { createEncoder } = await import('/src/match.mjs'), { embedWindows, verdict } = await import('/src/catalog.mjs'), { prepareLine } = await import('/src/line.mjs'), { readings, principal } = await import('/src/clean.mjs')
          const encoder = await createEncoder()
          window.embed = async (url, [x0, y0, x1, y1]) => {
            const bitmap = await createImageBitmap(await (await fetch(url)).blob())
            x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(bitmap.width, x1); y1 = Math.min(bitmap.height, y1)
            const scale = Math.min(1, Math.sqrt(16e6 / ((x1 - x0) * (y1 - y0)))), w = Math.max(1, Math.round((x1 - x0) * scale)), h = Math.max(1, Math.round((y1 - y0) * scale))
            const ctx = new OffscreenCanvas(w, h).getContext('2d'); ctx.drawImage(bitmap, x0, y0, x1 - x0, y1 - y0, 0, 0, w, h); bitmap.close()
            const kept = [], embeddings = []
            for (const r of readings(ctx.getImageData(0, 0, w, h))) {
              const { status, windows } = prepareLine(r.image, { ...encoder.preparation, deskew: true, sampler: 'windows' })
              if (status === 'ok') { embeddings.push(embedWindows(await encoder.project(windows))); kept.push(r) }
            }
            if (!embeddings.length) return null
            const at = principal(kept), judged = verdict(embeddings[at], encoder.heads)
            return { at, script: judged.script[0].label, ...(kept.at(-1).line && { lines: kept.map(r => r.line) }), e: embeddings.map(e => btoa(String.fromCharCode(...new Uint8Array(Float32Array.from(e).buffer)))) }
          }
        })
        return page
      }
      let page = await fresh()
      while (next < queue.length) {
        const i = next++, { path, box, ...about } = queue[i]
        const answer = await Promise.race([page.evaluate(([url, box]) => window.embed(url, box), [`/picture/${i}`, box]), new Promise(ok => setTimeout(() => ok({ hung: true }), 45000).unref())]).catch(error => ({ error: String(error.message).slice(0, 120) }))
        if (answer?.hung || answer?.error) { await page.close().catch(() => {}); page = await fresh() }
        await appendFile(file, JSON.stringify({ ...about, ...(answer ?? { blank: true }) }) + '\n')
        if (++count % 1000 === 0) console.log(`${set}: ${count} / ${queue.length}`)
      }
    } finally { await browser.close() }
  }
  await Promise.all(Array.from({ length: PAGES }, worker))
  console.log(`${set}: done`)
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const encoder = createHash('sha256').update(await readFile('models/encoder/encoder.json')).digest('hex').slice(0, 8), folder = `.data/reads/${encoder}`, wanted = process.argv.slice(2)
  await mkdir(folder, { recursive: true })
  for (const set of wanted.length ? wanted : Object.keys(SETS)) await read(set, await SETS[set](), folder)
}
