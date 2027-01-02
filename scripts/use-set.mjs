// What a training on use (train/style_use.py) needs of the page's side: every real picture read so far whose font a catalog
// holds, and the catalogs' rows as one matrix, each with its family, script, level of use, whether it was learned and whether
// it may train: a catalog shipped by its fonts' licences trains, one shipped by the maintainer's decision only where that
// decision lets its pictures train (bench/foundries.json), so Adobe's previews and the foundries' specimens never do. The
// pictures keep their roles, and of the held-out ones only those after the reported sample are listed to choose a step by.
//
//   node scripts/use-set.mjs     needs scripts/embeddings.mjs screens retina forum photos -> .data/use/pictures.jsonl, choose.json, rows.json, rows.f32
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { readCatalog } from '../src/catalog.mjs'
import { catalogs } from '../src/match.mjs'
import { catalogNames, normalize, twinSets } from './photos.mjs'
import { lineOf, padded, previewText } from './forum.mjs'
import { asMet, drawn, REPORTED } from './popular.mjs'
import { savedReads } from './ranked.mjs'
import { shownIn, WEB, webRecords } from './screens.mjs'
import { whatfontisSet } from './whatfontis.mjs'

const OUT = '.data/use', CHOOSE = 2400, jsonl = async file => (await readFile(file, 'utf8')).trim().split('\n').map(line => JSON.parse(line))
/** A family's key: its name without case or spaces, DaFont's apart, whose Gotham is not the typeface. */
const keyOf = ({ family, catalog }) => (catalog === 'dafont' ? 'd:' : '') + normalize(family)

async function pictures() {
  const names = await catalogNames(), out = [], choose = {}
  const add = (set, r, truth, from, about) => r.e && truth && out.push({ set, id: r.id, role: r.role, from, family: keyOf(truth), script: r.script, at: r.at, readings: r.e.length, ...about })
  for (const [set, folder] of Object.entries(WEB)) {
    const reads = await savedReads(set), records = await webRecords(set), sites = new Map(records.map(r => [r.image, r])), met = asMet(records, reads), ids = new Map([...reads].map(([id, r]) => [r.e, id]))
    for (const r of reads.values()) if (sites.has(r.id)) add(set, r, shownIn(r, names), sites.get(r.id).origin, { path: `${folder}/${r.id}` })
    choose[set] = drawn(met, CHOOSE, Math.min(REPORTED, met.length >> 1)).map(r => ids.get(r.e)).filter(Boolean)
  }
  const root = '.data/forum/dafont', boxes = new Map((await jsonl(`${root}/boxes.jsonl`)).map(b => [b.file, b])), asked = new Map((await jsonl(`${root}/requests.jsonl`)).map(r => [String(r.id), r])), forum = await savedReads('forum')
  for (const r of forum.values()) {
    const request = asked.get(r.id), file = request?.files[0].file, line = file && lineOf(boxes.get(file)?.lines ?? [], previewText(request.identified[0].url))
    if (line) add('forum', r, shownIn(r, names), `thread ${r.id}`, { path: `${root}/images/${file}`, box: padded(line.box) })
  }
  choose.forum = drawn([...forum.values()].filter(r => r.role === 'held-out'), CHOOSE, REPORTED).map(r => r.id)
  const photos = await savedReads('photos')
  for (const { label, truth, path, box } of (await whatfontisSet()).indexed) { const r = photos.get(String(label.id)); if (r) add('photos', r, truth, `photo ${r.id}`, { path, box }) }
  choose.photos = [...photos.values()].filter(r => r.role === 'held-out').toSorted((a, b) => a.id < b.id ? -1 : 1).filter((_, i) => i % 7 === 0).map(r => r.id)
  return { out, choose }
}

/** Whether a source's own rows may train the model, by its entry in bench/foundries.json. */
export const trains = ({ decision } = {}) => !decision?.ship || !!decision.training?.allowed

async function rows() {
  const ledger = new Map(JSON.parse(await readFile('bench/foundries.json', 'utf8')).sources.map(entry => [entry.id, entry]))
  const numbers = new Map(), about = { names: [], level: [], popular: [], family: [], script: [], learned: [], trains: [], scripts: [], twins: {} }, scripts = new Map(), ids = new Map(), chunks = []
  for (const [id, url] of Object.entries(catalogs)) {
    const data = JSON.parse(await readFile(url)), catalog = readCatalog(data, data), drawnRows = catalog.owners.length - (data.vectors.learned ?? 0)
    catalog.owners.forEach((owner, row) => {
      const face = catalog.faces[owner], key = keyOf({ family: face.family, catalog: id }); let n = numbers.get(key)
      if (n === undefined) { numbers.set(key, n = about.names.length); about.names.push(key); about.level.push(0); about.popular.push(false) }
      about.level[n] = Math.max(about.level[n], face.level ?? 0); about.popular[n] ||= face.level >= 2 || id === 'google-fonts'; ids.set(face.familyId, n)
      const met = (Array.isArray(face.scripts) ? face.scripts.toSorted() : ['*']).join()
      if (!scripts.has(met)) { scripts.set(met, scripts.size); about.scripts.push(met) }
      about.family.push(n); about.script.push(scripts.get(met)); about.learned.push(row >= drawnRows ? 1 : 0); about.trains.push(trains(ledger.get(face.sourceId ?? id)) ? 1 : 0)
    })
    chunks.push(Buffer.from(catalog.vectors.buffer, catalog.vectors.byteOffset, catalog.vectors.byteLength))
  }
  for (const [id, set] of await twinSets()) { const n = ids.get(id), others = [...set].map(twin => ids.get(twin)).filter(t => t !== undefined && t !== n); if (n !== undefined && others.length) about.twins[n] = [...new Set([...(about.twins[n] ?? []), ...others])] }
  return { about, vectors: Buffer.concat(chunks) }
}

if (import.meta.main) {
  await mkdir(OUT, { recursive: true })
  const { out, choose } = await pictures(), { about, vectors } = await rows()
  await writeFile(`${OUT}/pictures.jsonl`, out.map(r => JSON.stringify(r)).join('\n') + '\n'); await writeFile(`${OUT}/choose.json`, JSON.stringify(choose) + '\n')
  await writeFile(`${OUT}/rows.json`, JSON.stringify(about) + '\n'); await writeFile(`${OUT}/rows.f32`, vectors)
  console.log(Object.entries(Object.groupBy(out, r => `${r.set} ${r.role}`)).map(([k, l]) => `${k} ${l.length}`).join(', '), `; ${about.names.length} families, ${about.family.length} rows`)
}
