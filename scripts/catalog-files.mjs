// Catalogs of the free families pinned in bench/open-fonts.json, one per source, indexed in Chromium by the page's
// own builder (src/references.mjs) from the pinned files in .data/fonts-open: the Latin reference lines, rasterizer,
// preparation and int8 encoder that My fonts uses. A variable file with named instances is indexed as its static
// instances (scripts/instances.py), one face each. A file is served to the page only when its bytes match its pinned git
// blob. Writes .data/catalogs/files/<source>.json; `npm run demo:build` ships those whose terms allow it.
//
//   node scripts/catalog-files.mjs [--hosted | --add | --digits] [source ...]     with the demo server running (npm run demo), after scripts/instances.py
//
// --add indexes only the faces the source's catalog lacks and joins them to it, its rows kept as packed: a new font costs its own
// lines, not the source's thousands. `google-fonts` holds the families Google published since the revision the model was built
// from (bench/corpus.json): they always join the shipped Google catalog, which train.style builds, until the next model takes them in.
// --digits adds the digits line (src/references.mjs DIGITS) to the faces of catalogs built before it, Google's shipped one
// included, their other rows kept as packed; a catalog that has the line is left alone.
// A source whose web fonts the page may draw (bench/foundries.json, `decision.webFonts`) has its faces carry the address its
// host serves each file from, and an instance its axes (scripts/catalog-faces.mjs), from .data/<source>/fonts.jsonl as the
// collector wrote it. --hosted carries them for every source that has the list, into <source>-hosted.json beside the catalog: a candidate to measure, never shipped by this flag.
import { readFile, writeFile, mkdir, rm } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { spawnSync } from 'node:child_process'
import { chromium } from 'playwright'
import { joinCatalogs, addLines } from '../src/references.mjs'
import { catalogFaces } from './catalog-faces.mjs'

const read = async path => JSON.parse(await readFile(path, 'utf8'))
const [inventory, registry, site] = await Promise.all(['bench/open-fonts.json', 'bench/foundries.json', 'site.json'].map(read))
const names = new Map(registry.sources.map(s => [s.id, s.name.replace(/\s*\(.*\)$/, '')])), homes = new Map(registry.sources.map(s => [s.id, s.url]))
const decisions = new Map(registry.sources.map(s => [s.id, s.decision ?? {}]))
// The host's address of each file of a source, by the file's store path (its folder is the file as collected).
async function hostedFiles(source) {
  if (!hostedFlag && decisions.get(source)?.webFonts !== true) return new Map()
  const list = (await readFile(`.data/${source.replace(/-pangram$/, '')}/fonts.jsonl`, 'utf8').catch(() => '')).split('\n').filter(Boolean).map(JSON.parse), byFile = new Map(list.map(f => [f.file, f.url]))
  return new Map(inventory.families.filter(f => f.source === source).flatMap(f => f.faces.map(face => [face.path, byFile.get(face.path.split('/')[1])])).filter(([, url]) => url))
}
// The static instances of the variable files, when scripts/instances.py has made them; without the manifest each file is one face at its default.
const instances = await read(`${inventory.store}/instances.json`).catch(() => { console.log('No instances.json: variable files index at their default; run node scripts/python.mjs scripts/instances.py'); return { faces: {}, families: {} } })
// Text catalogs index families with Latin letters; colour, letterless, icon and symbol-encoded families wait for a glyph mode.
const eligible = family => !family.excluded && !family.symbolEncoded && family.letters?.Latn
const hostedFlag = process.argv.includes('--hosted'), addFlag = process.argv.includes('--add'), digitsFlag = process.argv.includes('--digits'), wanted = process.argv.slice(2).filter(a => !a.startsWith('--')), sources = Map.groupBy(inventory.families.filter(f => eligible(f) && (!wanted.length || wanted.includes(f.source))), f => f.source)
const blob = bytes => createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex')
const pins = new Map([...inventory.families.flatMap(f => f.faces.map(face => [face.path, face.blob])), ...Object.values(instances.faces).flat().map(i => [i.path, i.blob])])
const googleFiles = digitsFlag ? await read('.data/style/reference-instances.json') : {}
const base = `http://127.0.0.1:${process.env.PORT || 4179}`

// A font can crash the renderer or the browser: faces go in batches, a crashed batch is retried one face at a time on a fresh page,
// and a face that crashes it alone is skipped and reported.
const launch = () => chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', ...(process.platform === 'darwin' ? ['--use-angle=metal'] : [])] })
let browser = await launch()
// A crash may take the whole browser down, not just its page, and a lost GPU process leaves the next page without WebGPU: a browser
// that cannot open a working page is relaunched.
async function session(tries = 3) {
  try { return await fresh() } catch (error) {
    if (tries === 1) throw error
    await browser.close().catch(() => {}); browser = await launch()
    return session(tries - 1)
  }
}
async function fresh() {
  if (!browser.isConnected()) browser = await launch()
  const page = await browser.newPage()
  await page.route('**/catalog-files', route => route.fulfill({ contentType: 'text/html', body: '<title>Catalog files</title>' }))
  await page.route('**/fonts-open/**', async route => {
    const path = decodeURIComponent(new URL(route.request().url()).pathname.replace(/^\/fonts-open\//, '')), bytes = await readFile(`${inventory.store}/${path}`).catch(() => null)
    if (!bytes || blob(bytes) !== pins.get(path)) return route.abort()
    route.fulfill({ body: bytes, contentType: 'font/ttf' })
  })
  await page.route('**/style-instances/*', async route => {  // Google's faces, each a static file train.style_bench made
    const { path, sha256 } = googleFiles[decodeURIComponent(new URL(route.request().url()).pathname.split('/').at(-1))] ?? {}, bytes = path && await readFile(path).catch(() => null)
    if (!bytes || createHash('sha256').update(bytes).digest('hex') !== sha256) return route.abort()
    route.fulfill({ body: bytes, contentType: 'font/ttf' })
  })
  await page.goto(`${base}/catalog-files`)
  await page.evaluate(async model => { const { createEncoder } = await import('/src/match.mjs'); window.encoder = await createEncoder(model) }, site.model)
  return page
}
let page = await session()
// A face can also hang the renderer without crashing it: a batch past its patience, a minute and two seconds a face, counts as crashed.
const patience = faces => 60000 + 2000 * faces.length
const timed = (promise, ms) => Promise.race([promise, new Promise((_, no) => setTimeout(() => no(new Error(`no answer in ${ms / 1000} s`)), ms).unref?.())])
async function build(faces, source) {
  try {
    return await timed(page.evaluate(async ({ faces, source, kinds }) => {
      const { buildCatalog } = await import('/src/references.mjs'), e = window.encoder
      return buildCatalog(faces, { project: e.project, preparation: e.preparation, binding: e.binding, source, kinds })
    }, { faces, source, kinds: digitsFlag ? ['digits'] : undefined }), patience(faces))
  } catch (error) {
    // A hung page may not close: the browser is closed in its place and launched anew.
    await timed(page.close(), 5000).catch(async () => { await timed(browser.close(), 5000).catch(() => {}); browser = await launch() }); page = await session()
    if (faces.length === 1) { console.log(`\n${faces[0].id}: ${error.message.split('\n')[0]}; skipped`); return { catalog: null, skipped: faces, crashed: true } }
    const parts = []
    for (const face of faces) parts.push(await build([face], source))
    const built = parts.map(p => p.catalog).filter(Boolean)
    return { catalog: built.length ? built.reduce((all, next) => joinCatalogs(all, next)) : null, skipped: parts.flatMap(p => p.skipped) }
  }
}
// Twins across every catalog, from the teacher (train.style twins): a default face names the families its letters cannot be told from.
const twins = await readFile('.data/style/twins.json', 'utf8').then(text => JSON.parse(text).families, () => { console.log('No .data/style/twins.json: faces carry no twins; run node scripts/python.mjs -m train.style twins'); return {} })
const BATCH = 100, GOOGLE = 'google-fonts', fileOf = source => source === GOOGLE ? 'models/encoder/google-fonts.json' : `.data/catalogs/files/${source}${hostedFlag ? '-hosted' : ''}.json`
// The page asks Google for a weight and a slope, never a width, so a Google family is indexed at its normal width alone.
const normalWidth = { ...instances, faces: Object.fromEntries(Object.entries(instances.faces).map(([path, list]) => [path, list.filter(i => i.width === 100)])) }
// The catalog new faces join: the source's own, when it was built for this model.
async function catalogToJoin(source) {
  if (!addFlag && !digitsFlag && source !== GOOGLE) return null
  const catalog = await read(fileOf(source)).catch(() => null), { encoderSha256, preparationSha256 } = await page.evaluate(() => window.encoder.binding)
  if (catalog && (catalog.encoderSha256 !== encoderSha256 || catalog.preparationSha256 !== preparationSha256)) throw new Error(`${fileOf(source)} was built for another encoder; index the source whole`)
  return catalog
}
try {
  await mkdir('.data/catalogs/files', { recursive: true })
  // A source left with no family to index (Font Awesome's, whose letters only spell icons) loses its earlier catalog.
  for (const source of new Set(inventory.families.map(f => f.source))) if (!sources.has(source) && (!wanted.length || wanted.includes(source))) await rm(`.data/catalogs/files/${source}.json`, { force: true })
  for (const [source, families] of sources) {
    const hosted = await hostedFiles(source), held = await catalogToJoin(source), known = new Set(held?.faces.map(f => f.id))
    const faces = families.flatMap(family => catalogFaces(family, { instances: source === GOOGLE ? normalWidth : instances, twins, home: homes.get(source), hosted }).map(({ path, ...face }) => ({ ...face, source: `url("/fonts-open/${path.split('/').map(encodeURIComponent).join('/')}")` }))).filter(face => known.has(face.id) === digitsFlag)
    if (digitsFlag) {
      if (!held || held.referenceMethod.includes('digits')) { console.log(`${source}: ${held ? 'has its digits' : 'no catalog'}`); continue }
      if (source === GOOGLE) faces.push(...held.faces.filter(f => googleFiles[f.id]).map(f => ({ ...f, source: `url("/style-instances/${encodeURIComponent(f.id)}")` })))
    }
    let catalog = null, skipped = []
    for (let i = 0; i < faces.length; i += BATCH) {
      process.stdout.write(`\r${source} ${i}/${faces.length}   `)
      const part = await build(faces.slice(i, i + BATCH), source)
      if (part.catalog) catalog = catalog ? joinCatalogs(catalog, part.catalog) : part.catalog
      skipped.push(...part.skipped)
    }
    if (!catalog) { console.log(`\n${source}: nothing indexed`); continue }
    if (digitsFlag) {
      await writeFile(fileOf(source), JSON.stringify({ ...addLines(held, catalog), referenceMethod: held.referenceMethod.replace('cover-', 'cover-digits-') }) + '\n')
      console.log(`\n${source}: digits for ${catalog.faces.length} of ${held.faces.length} faces`); continue
    }
    const { faces: every, vectors } = held ? joinCatalogs(held, catalog) : catalog
    await writeFile(fileOf(source), JSON.stringify({ ...(held ?? { ...catalog, name: names.get(source) ?? source }), faces: every, vectors }) + '\n')
    const indexed = new Set(catalog.faces.map(f => f.familyId)).size
    console.log(`\n${source}: ${indexed} families, ${catalog.faces.length} faces${held ? ` added to ${held.faces.length}` : ''}${skipped.length ? `; skipped ${skipped.length}: ${skipped.map(f => f.id).join(', ')}` : ''}`)
  }
} catch (error) { process.exitCode = 1; throw error } finally {
  // The page holds a WebGPU device; released first, the browser closes. One that still hangs after 15 s is killed: every catalog is written by now.
  await page.evaluate(() => window.encoder?.destroy()).catch(() => {}); await page.close().catch(() => {})
  setTimeout(() => { console.error('The browser did not close in 15 s; killed'); spawnSync('pkill', ['-P', String(process.pid)]); process.exit() }, 15000).unref()
  await browser.close()
}
