// Fonts learned from their use. A reference row is a font's letters drawn clean and black on white; on a page the same font is
// fourteen pixels tall, grey on blue, hinted and compressed, and on a poster bent, outlined and photographed. Three kinds of pictures
// teach it: the development sites' crops (scripts/web_screens.mjs), each labelled by the font the browser drew,
// the development threads of the DaFont forum, each labelled by the answer the asker accepted, and the specimens of Wikipedia's
// articles on typefaces (scripts/wikipedia_specimens.py), which hold the classics nobody asks about. The centres of a font's
// pictures join its catalog rows, a website's under the face nearest their weight, a thread's, whose weight nobody wrote down,
// under the face that looks nearest; no model is trained. A thread's line was cut by a machine, so a picture far from its own font,
// from every drawn row of it or, of a font none holds, from every other picture, is left. A thread teaches the font its answer links to: DaFont's own of that name
// only where the link leads there, for its Bauhaus is not ITC's. A font no catalog holds is learned the same way from two sites
// or threads and more, or one specimen, and makes the `in-use` catalog: its name, its page where an answer linked one, weight and centres, nothing of
// its files. Held-out sites and threads stay the read (scripts/popular.mjs, scripts/forum.mjs), and the 151 requests of
// scripts/dafont.mjs too.
//
//   node scripts/learned.mjs     needs scripts/embeddings.mjs screens retina forum specimens -> .data/catalogs/learned.json and files/in-use.json, and Google's own rows
//   node scripts/learned.mjs --namesakes     the names websites draw that DaFont holds for another design -> `namesakes` of bench/drawn-names.json
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { preparationHash, readCatalog, unit } from '../src/catalog.mjs'
import { packVectors, withLearned } from '../src/references.mjs'
import { catalogs } from '../src/match.mjs'
import { normalize } from './photos.mjs'
import { threadRole } from './forum.mjs'
import { encoderHash, savedReads } from './ranked.mjs'
import { familyOf, onDafont, published, siteRole, unhoused, unlinked, unnamed, WEB, webRecords } from './screens.mjs'

const MODEL = 'models/encoder/encoder.json', GOOGLE = 'google-fonts', DAFONT = 'dafont', IN_USE = 'in-use', LEAST = 3, SOURCES = 2, PER = 2, PER_THREAD = 2, NEAR = .55, MOST = 300
// A font once in the catalog stays there, whatever the next model makes of its pictures: one of its threads counts from this
// likeness, its two most alike where none does, and one source is enough. The cut is the model's own, and by it alone Mabry left when the model changed (.63, then .52).
const STAYS = .45
const read = async path => JSON.parse(await readFile(path, 'utf8'))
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

/** A font's page as an answer linked it, without the words the answerer typed there. */
export const page = url => { try { const { protocol, origin, pathname, searchParams } = new URL(url), name = searchParams.get('name'); return /^https?:$/.test(protocol) && pathname.length > 1 ? `${origin}${pathname}${name ? `?name=${encodeURIComponent(name)}` : ''}` : null } catch { return null } }
const common = list => [...Map.groupBy(list, x => x)].sort((a, b) => b[1].length - a[1].length || (a[0] < b[0] ? -1 : 1))[0]?.[0]

/** The pictures to learn from, those of websites, threads and articles: { name, from, e, script }, and a website's weight and slant. */
export async function pictures() {
  const vector = r => new Float32Array(Uint8Array.from(Buffer.from(r.e[r.at], 'base64')).buffer), asked = new Set((await read('.data/dafont/tasks.json')).map(task => String(task.task_id))), web = []
  for (const set of Object.keys(WEB)) {
    const sites = new Map((await webRecords(set)).filter(r => siteRole(r.origin) === 'development').map(r => [r.image, r]))
    web.push(...[...(await savedReads(set)).values()].filter(r => r.e && sites.has(r.id)).map(r => { const { font, origin, css } = sites.get(r.id); return { name: font.family, from: origin, e: vector(r), script: r.script, weight: Number(css.fontWeight) || 400, italic: css.fontStyle !== 'normal' } }))
  }
  const forum = [...(await savedReads('forum')).values()].filter(r => r.e && threadRole(Number(r.id)) === 'development' && !asked.has(r.id)).map(r => ({ name: r.name, from: `thread ${r.id}`, url: page(r.url), linked: onDafont(r.url), e: vector(r), script: r.script }))
  const articles = [...(await savedReads('specimens')).values()].filter(r => r.e).map(r => ({ name: r.name, title: r.title, from: `article ${r.article}`, url: `https://en.wikipedia.org/wiki/${encodeURIComponent(r.article.replaceAll(' ', '_'))}`, e: vector(r), script: r.script }))
  return [...web, ...forum, ...articles]
}

/** Each family's home, by name: Google's own, whose faces have most rows, else the catalog holding most of its faces, which
 * knows its weights; DaFont's families apart. */
export function homesOf(held) {
  const homes = new Map(), dafont = new Map()
  for (const [id, { faces }] of Object.entries(held)) {
    const into = id === DAFONT ? dafont : homes
    for (const [key, own] of Map.groupBy(faces, f => normalize(f.family))) if (key && into.get(key)?.catalog !== GOOGLE && (id === GOOGLE || own.length > (into.get(key)?.faces.length ?? 0))) into.set(key, { catalog: id, faces: own, family: own[0].family })
  }
  for (const home of [...homes.values()]) { const fixed = normalize(home.family.replace(/ Variable$/, '')); if (fixed && !homes.has(fixed)) homes.set(fixed, home) }
  return { homes, dafont }
}
/** The home of the font a picture shows; null for one no catalog holds. A font a website drew may be DaFont's own, which a maker's
 * or an article's is not. */
export const homeOf = ({ name, title = name, linked, weight }, { homes, dafont }) => linked ? familyOf(name, dafont) ?? familyOf(name, homes) : familyOf(name, homes) ?? familyOf(title, homes) ?? (weight ? unlinked(name, dafont) : null)

/** The fonts of DaFont's that share a name with one websites draw and are another design, where pictures enough to learn from show
 * it: on the middle site, no row of DaFont's is as near the website's pictures as `like`. Alike and not fall far apart: of a
 * hundred such names few lie between .4 and .5. */
export function namesakes(pictures, { dafont }, rowsOf, like = .42) {
  const met = Map.groupBy(pictures.filter(r => r.weight && r.shared), r => normalize(familyOf(r.name, dafont).family))
  return [...met].filter(([key, list]) => {
    if (list.length < LEAST) return false
    const rows = dafont.get(key).faces.flatMap(face => rowsOf(face.id)), near = r => Math.max(...rows.map(row => dot(r.e, row)))
    return median([...Map.groupBy(list, r => r.from).values()].map(site => median(site.map(near)))) < like
  }).map(([key]) => key).sort()
}

/** What the pictures teach: the rows of each held catalog's faces, { catalog: [{ face, scripts, vector }] }, and the faces and
 * rows of the fonts none holds. */
export function learn(pictures, held, binding, { pages = {}, kept = new Set(), per = PER, perThread = PER_THREAD, near = NEAR } = {}) {
  const at = homesOf(held), homes = new Map(), fonts = Map.groupBy(pictures, r => {
    const home = homeOf(r, at), key = home ? `${home.catalog} ${normalize(home.family)}` : unnamed(r.name) || NAMELESS.test(r.name) ? null : normalize(unhoused(published(r.name)))
    if (home) homes.set(key, home); return key || null
  })
  // A face's own drawn rows, to tell which face a picture of unknown weight shows.
  const own = {}, drawnRows = catalog => own[catalog] ??= (() => { const { vectors, owners, faces, dimensions: d } = readCatalog(withLearned(held[catalog], []), binding), rows = new Map(); owners.forEach((o, r) => (rows.get(faces[o].id) ?? rows.set(faces[o].id, []).get(faces[o].id)).push(vectors.subarray(r * d, (r + 1) * d))); return rows })()
  const lookalike = (v, faces, rows) => faces.length === 1 ? faces[0] : faces.map(face => [face, Math.max(...(rows.get(face.id) ?? []).map(row => dot(v, row)))]).sort((a, b) => b[1] - a[1])[0][0]
  const weights = (list, members) => ({ weight: median(members.map(i => list[i].weight)), italic: members.filter(i => list[i].italic).length * 2 > members.length })
  const learned = {}, faces = [], rows = [], owners = []; let count = 0
  for (const [key, list] of [...fonts].filter(([key]) => key).sort(([a], [b]) => a < b ? -1 : 1)) {
    const home = homes.get(key), stays = !home && kept.has(key), web = list.filter(r => r.weight), asked = list.filter(r => !r.weight), ofArticle = r => r.from.startsWith('article ')
    if (home?.catalog === GOOGLE) asked.splice(0, Infinity, ...asked.filter(r => !ofArticle(r)))  // drawn from its own files, a font needs no specimen
    const drawnOf = asked.length && home ? home.faces.flatMap(face => drawnRows(home.catalog).get(face.id) ?? []) : null
    const alike = new Map(asked.map(r => [r, Math.max(-1, ...(drawnOf ?? list.filter(other => other !== r).map(other => other.e)).map(v => dot(r.e, v)))])), close = asked.filter(r => alike.get(r) >= (stays ? STAYS : near))
    const threads = close.length || web.length || !stays ? close : asked.toSorted((a, b) => alike.get(b) - alike.get(a)).slice(0, 2)
    if (!home && !stays && !threads.some(ofArticle) && new Set([...web, ...threads].map(r => r.from)).size < SOURCES) continue
    const drawn = web.length >= (home ? LEAST : 1) ? centres(web.map(r => r.e), per).map(({ vector, members }) => ({ vector, ...weights(web, members) })) : [], shown = [...(threads.some(r => !ofArticle(r)) ? centres(threads.filter(r => !ofArticle(r)).map(r => r.e), perThread) : []), ...threads.filter(ofArticle).map(r => ({ vector: r.e }))]
    if (!drawn.length && !shown.length) continue
    count += (drawn.length && web.length) + threads.length
    const scripts = metIn([...web, ...threads].map(r => r.script))  // Google's catalog declares every script of its files; the others what their pictures or subsets show
    if (home) {
      const add = (face, vector) => (learned[home.catalog] ??= []).push({ face: face.id, ...(home.catalog !== GOOGLE && { scripts }), vector })
      for (const { vector, weight, italic } of drawn) add(nearestFace(home.faces, weight, italic), vector)
      for (const { vector } of shown) add(lookalike(vector, home.faces, home.faces.length > 1 ? drawnRows(home.catalog) : null), vector)
      continue
    }
    const called = [...web, ...threads].map(r => published(r.name)), family = common(called.filter(name => unhoused(name) !== name)) ?? common(called), familyId = `${IN_USE}-${key}`, linkOf = list => common(list.flatMap(r => r.url ?? [])), sourceUrl = pages[family] ?? linkOf(threads.filter(r => !ofArticle(r))) ?? linkOf(threads)
    const about = { familyId, family, scripts, ...(sourceUrl && { sourceUrl }) }, first = faces.length, mine = new Map()
    for (const [id, same] of Map.groupBy(drawn, f => `${Math.round(f.weight / 100) * 100}${f.italic ? '-italic' : ''}`)) {
      const face = { id: `${familyId}/${id}`, ...about, weight: parseInt(id), style: id.endsWith('italic') ? 'italic' : 'normal' }; mine.set(face.id, same.map(f => f.vector)); faces.push(face)
    }
    if (!drawn.length) faces.push({ id: `${familyId}/shown`, ...about, weight: null, style: null })
    const met = faces.slice(first)
    for (const { vector } of shown) { const face = lookalike(vector, met, mine); (mine.get(face.id) ?? mine.set(face.id, []).get(face.id)).push(vector) }
    met.forEach((face, i) => mine.get(face.id).forEach(vector => { rows.push(vector); owners.push(first + i) }))
  }
  return { learned, faces, rows, owners, count }
}

async function main() {
  const { pages } = await read('bench/drawn-names.json'), encoderSha256 = await encoderHash(), binding = { encoderSha256, preparationSha256: await preparationHash((await read(MODEL)).preparation) }, held = {}
  for (const [id, url] of Object.entries(catalogs)) if (id !== IN_USE) held[id] = await read(url)
  if (process.argv.includes('--namesakes')) {
    const at = homesOf(held), { vectors, owners, faces, dimensions: d } = readCatalog(withLearned(held[DAFONT], []), binding), rows = Map.groupBy(owners.keys(), r => faces[owners[r]].id), path = 'bench/drawn-names.json'
    const shared = (await pictures()).filter(r => r.weight).map(r => ({ ...r, shared: !familyOf(r.name, at.homes) && !!familyOf(r.name, at.dafont) }))
    const found = namesakes(shared, at, id => rows.get(id).map(r => vectors.subarray(r * d, (r + 1) * d)))
    await writeFile(path, JSON.stringify({ ...await read(path), namesakes: found }, null, 1) + '\n'); return console.log(`${found.length} of DaFont's fonts are not the ones websites draw by their names: ${found.join(', ')}`)
  }
  const kept = new Set((await read(catalogs[IN_USE])).faces.map(f => f.familyId.slice(IN_USE.length + 1)))  // as last shipped, by whichever model
  const { learned, faces, rows, owners, count } = learn(await pictures(), held, binding, { pages, kept })
  learned[IN_USE] = rows.map((vector, i) => ({ face: faces[owners[i]].id, vector }))
  const short = list => list.map(row => ({ ...row, vector: [...row.vector].map(v => Number(v.toFixed(5))) })), { preparationSha256, dimensions } = held[GOOGLE]
  for (const id in learned) learned[id] = short(learned[id])
  await mkdir('.data/catalogs/files', { recursive: true })
  await writeFile('.data/catalogs/learned.json', JSON.stringify({ encoderSha256, catalogs: learned }) + '\n')
  await writeFile(`.data/catalogs/files/${IN_USE}.json`, JSON.stringify({ version: 3, kind: 'font-catalog', encoderSha256, preparationSha256, dimensions, source: IN_USE, referenceMethod: `centres-of-crops-1-in-${PER}-and-of-threads-1-in-${PER_THREAD}`, name: 'Seen in use', faces, vectors: { ...packVectors(rows), owners, learned: rows.length } }) + '\n')
  const google = JSON.stringify(withLearned(held[GOOGLE], learned[GOOGLE] ?? [])) + '\n'
  if (google !== await readFile(catalogs[GOOGLE], 'utf8')) await writeFile(catalogs[GOOGLE], google)
  console.log(`${count} pictures: ${Object.entries(learned).map(([id, l]) => `${id} ${l.length} rows for ${new Set(l.map(r => r.face.split('/')[0])).size} families`).join(', ')}; in use alone ${new Set(faces.map(f => f.familyId)).size} families, ${rows.length} rows`)
}

if (import.meta.url === `file://${process.argv[1]}`) await main()
