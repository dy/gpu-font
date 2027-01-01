// Fonts learned from their use. A reference row is a font's letters drawn clean and black on white; on a page the same font is
// fourteen pixels tall, grey on blue, hinted and compressed. The development sites' crops (scripts/web_screens.mjs), each labelled
// by the font the browser drew, show it as people meet it: the centres of a font's crops, one for every two, join its catalog
// rows, under the face nearest their weight, and no model is trained. A font no catalog holds is learned the same way from three
// sites or more, and makes the `in-use` catalog: its name, weight and centres, nothing of its files. Held-out sites stay the read
// (scripts/popular.mjs).
//
//   node scripts/learned.mjs     needs scripts/embeddings.mjs screens -> .data/catalogs/learned.json and files/in-use.json, and Google's own rows
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { unit } from '../src/catalog.mjs'
import { packVectors, withLearned } from '../src/references.mjs'
import { catalogs } from '../src/match.mjs'
import { normalize } from './photos.mjs'
import { familyOf, published, siteRole, unnamed, webRecords } from './screens.mjs'

const MODEL = 'models/encoder/encoder.json', GOOGLE = 'google-fonts', IN_USE = 'in-use', LEAST = 3, PER = 2, MOST = 300
const read = async path => JSON.parse(await readFile(path, 'utf8'))
const jsonl = async file => (await readFile(file, 'utf8')).trim().split('\n').map(line => JSON.parse(line))
// Names a browser gives that name no font: a file stripped of its own, icons, a system's fallback.
const NAMELESS = /^\.|derived font|subset|copyright|web use|icons?\b|symbols?\b|emoji|untitled|^fonts?$|awesome|glyph|placeholder|fallback|^[a-z]{20,}$/i
const dot = (a, b) => { let sum = 0; for (let i = 0; i < a.length; i++) sum += a[i] * b[i]; return sum }
const mean = list => unit(list.reduce((sum, v) => sum.map((x, i) => x + v[i]), new Float32Array(list[0].length)))

/** The centres of unit vectors, one for every `per`, `most` at most: k-means on the sphere, started from the vector nearest the
 * mean and then whichever is farthest from those chosen, so no seed enters. Returns each centre with its members' indices. */
export function centres(vectors, per = PER, most = MOST) {
  const count = Math.min(most, Math.max(1, Math.round(vectors.length / per))), middle = mean(vectors), nearest = vectors.map(v => dot(v, middle))
  let chosen = [vectors[nearest.indexOf(Math.max(...nearest))]], groups = [], closest = vectors.map(v => dot(v, chosen[0]))
  while (chosen.length < count) { const far = vectors[closest.indexOf(Math.min(...closest))]; chosen.push(far); closest = closest.map((near, i) => Math.max(near, dot(vectors[i], far))) }
  for (let round = 0; round < 12; round++) {
    groups = chosen.map(() => [])
    vectors.forEach((v, i) => { const near = chosen.map(c => dot(v, c)); groups[near.indexOf(Math.max(...near))].push(i) })
    chosen = chosen.map((c, k) => groups[k].length ? mean(groups[k].map(i => vectors[i])) : c)
  }
  return chosen.flatMap((vector, k) => groups[k].length ? [{ vector, members: groups[k] }] : [])
}

/** The scripts a font is met in, those of a twentieth of its crops or more; the kana and the kanji of Japanese come together. */
export function metIn(scripts) {
  const met = [...Map.groupBy(scripts.filter(Boolean), s => s)].filter(([, l]) => l.length * 20 >= scripts.length).map(([s]) => s)
  return [...new Set(met.some(s => s === 'Hira' || s === 'Kana') ? [...met, 'Hani', 'Hira', 'Kana'] : met)].sort()
}

/** Of a family's faces, the one nearest a weight, of the same slope where it has one; a face of unknown weight takes any. */
export const nearestFace = (faces, weight, italic) => faces.toSorted((a, b) => ((a.style === 'italic') !== italic) - ((b.style === 'italic') !== italic) || Math.abs((a.weight ?? weight) - weight) - Math.abs((b.weight ?? weight) - weight))[0]
const median = values => values.toSorted((a, b) => a - b)[values.length >> 1]

async function main() {
  const { pages } = await read('bench/drawn-names.json'), encoderSha256 = createHash('sha256').update(await readFile(MODEL)).digest('hex')
  const records = new Map((await webRecords()).filter(r => siteRole(r.origin) === 'development').map(r => [r.image, r]))
  const crops = (await jsonl(`.data/reads/${encoderSha256.slice(0, 8)}/screens.jsonl`)).filter(r => r.e && records.has(r.id)).map(r => ({ ...r, name: records.get(r.id).font.family, origin: records.get(r.id).origin }))
  if (crops.some(r => siteRole(r.origin) !== 'development')) throw new Error('A held-out site among the crops to learn from')
  // Each family's home: the catalog holding most of its faces, which knows its weights.
  const held = {}, homes = new Map()
  for (const [id, url] of Object.entries(catalogs)) if (id !== IN_USE) {
    held[id] = await read(url)
    for (const [key, faces] of Map.groupBy(held[id].faces, f => normalize(f.family))) if (key && faces.length > (homes.get(key)?.faces.length ?? 0)) homes.set(key, { catalog: id, faces, family: faces[0].family })
  }
  for (const home of [...homes.values()]) { const fixed = normalize(home.family.replace(/ Variable$/, '')); if (fixed && !homes.has(fixed)) homes.set(fixed, home) }
  const fonts = Map.groupBy(crops, r => { const home = familyOf(r.name, homes); return home ? normalize(home.family) : unnamed(r.name) || NAMELESS.test(r.name) ? null : `?${normalize(published(r.name))}` })
  const learned = {}, faces = [], rows = [], owners = []; let pictures = 0
  for (const [key, list] of [...fonts].sort(([a], [b]) => a < b ? -1 : 1)) {
    const home = homes.get(key), sites = new Set(list.map(r => r.origin)).size
    if (key === null || key === '?' || (home ? list.length : sites) < LEAST) continue
    pictures += list.length
    const vectors = list.map(r => new Float32Array(Uint8Array.from(Buffer.from(r.e[r.at], 'base64')).buffer)), css = list.map(r => records.get(r.id).css)
    const found = centres(vectors).map(({ vector, members }) => ({ vector, weight: median(members.map(i => Number(css[i].fontWeight) || 400)), italic: members.filter(i => css[i].fontStyle !== 'normal').length * 2 > members.length }))
    const scripts = metIn(list.map(r => r.script))  // Google's catalog declares every script of its files; the others what their pictures or subsets show
    if (home) { for (const { vector, weight, italic } of found) (learned[home.catalog] ??= []).push({ face: nearestFace(home.faces, weight, italic).id, ...(home.catalog !== GOOGLE && { scripts }), vector: [...vector].map(v => Number(v.toFixed(5))) }); continue }
    const counts = new Map(); for (const r of list) { const name = published(r.name); counts.set(name, (counts.get(name) ?? 0) + 1) }
    const family = [...counts].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))[0][0], familyId = `${IN_USE}-${key.slice(1)}`
    for (const [id, same] of Map.groupBy(found, f => `${Math.round(f.weight / 100) * 100}${f.italic ? '-italic' : ''}`)) {
      const weight = parseInt(id); same.forEach(f => { rows.push(f.vector); owners.push(faces.length) })
      faces.push({ id: `${familyId}/${id}`, familyId, family, weight, style: id.endsWith('italic') ? 'italic' : 'normal', scripts, ...(pages[family] && { sourceUrl: pages[family] }) })
    }
  }
  await mkdir('.data/catalogs/files', { recursive: true })
  learned[IN_USE] = rows.map((vector, i) => ({ face: faces[owners[i]].id, vector: [...vector].map(v => Number(v.toFixed(5))) }))
  await writeFile('.data/catalogs/learned.json', JSON.stringify({ encoderSha256, catalogs: learned }) + '\n')
  const { preparationSha256, dimensions } = held[GOOGLE]
  await writeFile(`.data/catalogs/files/${IN_USE}.json`, JSON.stringify({ version: 3, kind: 'font-catalog', encoderSha256, preparationSha256, dimensions, source: IN_USE, referenceMethod: `centres-of-crops-1-in-${PER}`, name: 'Seen on websites', faces, vectors: { ...packVectors(rows), owners, learned: rows.length } }) + '\n')
  const google = JSON.stringify(withLearned(held[GOOGLE], learned[GOOGLE] ?? [])) + '\n'
  if (google !== await readFile(catalogs[GOOGLE], 'utf8')) await writeFile(catalogs[GOOGLE], google)
  console.log(`${pictures} crops: ${Object.entries(learned).map(([id, l]) => `${id} ${l.length} rows for ${new Set(l.map(r => r.face.split('/')[0])).size} families`).join(', ')}; in use alone ${new Set(faces.map(f => f.familyId)).size} families, ${rows.length} rows`)
}

if (import.meta.url === `file://${process.argv[1]}`) await main()
