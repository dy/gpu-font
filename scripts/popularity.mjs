// How much each family is used: what a person asking about a picture most likely met. Two counts, each a share of its own
// total, averaged: the sites whose text a font drew (scripts/web_screens.mjs, the Chrome UX Report's top origins) and the
// answers the DaFont forum gave (scripts/dafont_forum.py). Only what may train a model is counted, the development sites and
// threads; the held-out tenth of each, the newest requests and the requests of scripts/dafont.mjs stay the reads. A name counts for the catalog family it
// folds to. Anyone may name a font Gotham or Hobo on DaFont, so a font there whose namesake elsewhere looks otherwise counts only
// the answers that link to it, and the namesake the rest. The collector ran on a Mac: where a Mac draws San Francisco, Times or Courier,
// Windows draws Segoe UI, Times New Roman or Courier New, so each such site counts for both. Neither count meets what hangs on a
// poster or stands in a book, so the classics and today's typefaces of bench/classics.json, what the feeds of scripts/watch.mjs showed
// and the foundries in `SHOWN` have a level of LEAST at least, the one Popular starts at.
//
//   node scripts/popularity.mjs     -> bench/popularity.json, `levels` by family and `dafont`, those of its namesakes, and each face's level in the shipped catalogs
import { readFile, writeFile, readdir } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { catalogNames, normalize } from './photos.mjs'
import { familyOf, onDafont, plain, shownIn, siteRole } from './screens.mjs'
import { cutOf } from './watch.mjs'
import { preparationHash, readCatalog } from '../src/catalog.mjs'
import { withLearned } from '../src/references.mjs'
import { catalogs } from '../src/match.mjs'
import { threadRole } from './forum.mjs'

const WINDOWS = { sfpro: 'segoeui', times: 'timesnewroman', courier: 'couriernew' }
const jsonl = async file => (await readFile(file, 'utf8')).trim().split('\n').map(line => JSON.parse(line))

/** Distinct `by` a family, as a share of all pairs: Map of normalized family → share. */
export function shares(pairs) {
  const seen = new Map()
  for (const [family, by] of pairs) (seen.get(family) ?? seen.set(family, new Set()).get(family)).add(by)
  const total = [...seen.values()].reduce((n, s) => n + s.size, 0)
  return new Map([...seen].map(([family, s]) => [family, s.size / total]))
}

/** The level of a mean share: whole doublings above one in `FLOOR`, 0 for what is hardly ever met. */
export const FLOOR = 1e5
export const level = share => Math.max(0, Math.round(Math.log2(1 + share * FLOOR)))

// The level Popular starts at, and the foundries designers' showcases are full of, whose every typeface has it.
export const LEAST = 2
const SHOWN = /^(klim|grilli|swiss-typefaces|production-type|displaay|pangram-pangram)[:-]/
/** Each face with its family's level, by the family's name or that name without its style words, a DaFont namesake's its own;
 * none when hardly met. */
export const leveled = (faces, { levels, dafont = {} }) => faces.map(({ level: _, ...face }) => {
  const key = normalize(face.family), own = face.id.startsWith('dafont:') ? dafont[key] : undefined, met = own ?? levels[key] ?? levels[normalize(plain(face.family))], level = SHOWN.test(face.id) ? Math.max(met ?? 0, LEAST) : met
  return level ? { ...face, level } : face
})

/** Levels with the typefaces `named` raised to LEAST: each family of a catalog other than DaFont, whose namesake may be anyone's. */
export function raised(levels, named, names) {
  const out = new Map(levels)
  for (const name of named) { const held = familyOf(name, names) ?? cutOf(name, names), key = held && normalize(held.family); if (held && held.catalog !== 'dafont' && (out.get(key) ?? 0) < LEAST) out.set(key, LEAST) }
  return out
}

/** The shares of use told apart: `all` by family, `linked` the part whose answers link to DaFont. A family DaFont holds beside
 * another catalog, and that looks otherwise there (`apart`), keeps the linked part and leaves the rest to its namesake. */
export function split(all, linked, apart) {
  const own = new Map([...apart].map(f => [f, linked.get(f) ?? 0]))
  return { levels: new Map([...all].map(([f, share]) => [f, share - (own.get(f) ?? 0)])), dafont: own }
}

// Two fonts of one name are one font when a line of each comes this near. The makers' names bear it out among the 237 names of
// level 3 and over: 61 pairs stay under .45; of the nine from there to the cut two are one font (Nexa, Uniwars), and of the 22
// from the cut to .75 at least four are not (Story Book, Samantha, Medusa, Chalk Board).
const SAME = .6
/** The families DaFont and another catalog both hold, of those in use, that look otherwise on DaFont. */
async function namesakes(used) {
  const bytes = await readFile('models/encoder/encoder.json'), { preparation } = JSON.parse(bytes), rows = { dafont: new Map(), other: new Map() }
  const binding = { encoderSha256: createHash('sha256').update(bytes).digest('hex'), preparationSha256: await preparationHash(preparation) }
  for (const [id, url] of Object.entries(catalogs)) {
    const stored = JSON.parse(await readFile(url, 'utf8')), { faces, vectors, owners, dimensions: d } = readCatalog(id === 'in-use' ? stored : withLearned(stored, []), binding), into = rows[id === 'dafont' ? id : 'other']
    owners.forEach((owner, r) => { const key = normalize(faces[owner].family); if (used.has(key)) (into.get(key) ?? into.set(key, []).get(key)).push(vectors.subarray(r * d, (r + 1) * d)) })
  }
  const dot = (a, b) => { let sum = 0; for (let i = 0; i < a.length; i++) sum += a[i] * b[i]; return sum }
  return new Set([...rows.dafont].filter(([key, own]) => rows.other.has(key) && !own.some(a => rows.other.get(key).some(b => dot(a, b) >= SAME))).map(([key]) => key))
}

async function main() {
  const names = await catalogNames(), known = shown => { const hit = shownIn(shown, names); return [hit ? normalize(hit.family) : null] }
  const sites = (await jsonl('.data/screens/records.jsonl')).filter(r => siteRole(r.origin) === 'development')
  const read = new Set(JSON.parse(await readFile('.data/dafont/tasks.json', 'utf8')).map(t => String(t.task_id)))
  const threads = (await jsonl('.data/forum/dafont/requests.jsonl')).filter(r => r.identified?.length && threadRole(r.id) === 'development' && !read.has(String(r.id)))
  const web = shares(sites.flatMap(r => known({ name: r.font?.family }).flatMap(f => WINDOWS[f] ? [f, WINDOWS[f]] : [f]).filter(Boolean).map(f => [f, r.origin])))
  const answers = threads.flatMap(r => known(r.identified[0]).filter(Boolean).map(f => [f, r.id, onDafont(r.identified[0].url)])), forum = shares(answers)
  const all = new Map([...new Set([...web.keys(), ...forum.keys()])].map(f => [f, ((web.get(f) ?? 0) + (forum.get(f) ?? 0)) / 2])), linked = new Map()
  for (const [f, , on] of answers) if (on) linked.set(f, (linked.get(f) ?? 0) + 1 / answers.length / 2)
  const told = split(all, linked, await namesakes(all)), ranked = map => [...map].map(([f, share]) => [f, level(share)]).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
  const shown = (await jsonl('.data/watch/seen.jsonl').catch(() => [])).filter(s => !['Google Fonts', 'Fontshare'].includes(s.channel)).map(s => s.name), classics = Object.values(JSON.parse(await readFile('bench/classics.json', 'utf8')).typefaces).flat()
  const levels = [...raised(ranked(told.levels).filter(([, l]) => l), [...classics, ...shown], names)].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)), dafont = ranked(told.dafont), lines = list => list.map(([f, l]) => `  ${JSON.stringify(f)}: ${l}`).join(',\n'), popularity = { levels: Object.fromEntries(levels), dafont: Object.fromEntries(dafont) }
  await writeFile('bench/popularity.json', `{\n "method": "Whole doublings of a family's mean share of use above one in ${FLOOR.toLocaleString('en')}: the sites its text was drawn on and the forum answers that named it, held-out ones apart. Under dafont, the fonts DaFont holds under another font's name, by the answers that link there. The typefaces of bench/classics.json and those the feeds of scripts/watch.mjs showed have ${LEAST} at least.",\n "sites": ${new Set(sites.map(r => r.origin)).size}, "answers": ${threads.length},\n "levels": {\n${lines(levels)}\n },\n "dafont": {\n${lines(dafont)}\n }\n}\n`)
  for (const file of ['models/encoder/google-fonts.json', ...(await readdir('models/encoder/catalogs')).filter(f => f !== 'index.json').map(f => `models/encoder/catalogs/${f}`)]) {
    const stored = await readFile(file, 'utf8'), data = JSON.parse(stored), text = JSON.stringify({ ...data, faces: leveled(data.faces, popularity) }) + '\n'
    if (text !== stored) await writeFile(file, text)
  }
  console.log(`${levels.length} families with a level, ${dafont.length} namesakes of theirs on DaFont; highest: ${levels.slice(0, 25).map(([f, l]) => `${f} ${l}`).join(', ')}`)
  console.log('families by level', Object.entries(Object.groupBy(levels, ([, l]) => l)).map(([l, x]) => `${l}: ${x.length}`).join(', '))
}

if (import.meta.url === `file://${process.argv[1]}`) await main()
