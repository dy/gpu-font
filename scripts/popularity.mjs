// How much each family is used: what a person asking about a picture most likely met. Two counts, each a share of its own
// total, averaged: the sites whose text a font drew (scripts/web_screens.mjs, the Chrome UX Report's top origins) and the
// answers the DaFont forum gave (scripts/dafont_forum.py). Only what may train a model is counted, the development sites and
// threads; the held-out tenth of each, the newest requests and the requests of scripts/dafont.mjs stay the reads. A name counts for the catalog family it
// folds to. The collector ran on a Mac: where a Mac draws San Francisco, Times or Courier,
// Windows draws Segoe UI, Times New Roman or Courier New, so each such site counts for both.
//
//   node scripts/popularity.mjs     -> bench/popularity.json, { family: level }, and each face's level in the shipped catalogs
import { readFile, writeFile, readdir } from 'node:fs/promises'
import { catalogNames, normalize } from './photos.mjs'
import { familyOf, plain, siteRole } from './screens.mjs'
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

/** Each face with its family's level, by the family's name or that name without its style words; none when hardly met. */
export const leveled = (faces, levels) => faces.map(({ level: _, ...face }) => { const level = levels[normalize(face.family)] ?? levels[normalize(plain(face.family))]; return level ? { ...face, level } : face })

async function main() {
  const names = await catalogNames(), known = name => { const hit = familyOf(name, names); return [hit ? normalize(hit.family) : null] }
  const sites = (await jsonl('.data/screens/records.jsonl')).filter(r => siteRole(r.origin) === 'development')
  const read = new Set(JSON.parse(await readFile('.data/dafont/tasks.json', 'utf8')).map(t => String(t.task_id)))
  const threads = (await jsonl('.data/forum/dafont/requests.jsonl')).filter(r => r.identified?.length && threadRole(r.id) === 'development' && !read.has(String(r.id)))
  const web = shares(sites.flatMap(r => known(r.font?.family).flatMap(f => WINDOWS[f] ? [f, WINDOWS[f]] : [f]).filter(Boolean).map(f => [f, r.origin])))
  const forum = shares(threads.flatMap(r => known(r.identified[0].name).filter(Boolean).map(f => [f, r.id])))
  const levels = [...new Set([...web.keys(), ...forum.keys()])].map(f => [f, level(((web.get(f) ?? 0) + (forum.get(f) ?? 0)) / 2)]).filter(([, l]) => l).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
  await writeFile('bench/popularity.json', `{\n "method": "Whole doublings of a family's mean share of use above one in ${FLOOR.toLocaleString('en')}: the sites its text was drawn on and the forum answers that named it, held-out ones apart.",\n "sites": ${new Set(sites.map(r => r.origin)).size}, "answers": ${threads.length},\n "levels": {\n${levels.map(([f, l]) => `  ${JSON.stringify(f)}: ${l}`).join(',\n')}\n }\n}\n`)
  for (const file of ['models/encoder/google-fonts.json', ...(await readdir('models/encoder/catalogs')).filter(f => f !== 'index.json').map(f => `models/encoder/catalogs/${f}`)]) {
    const stored = await readFile(file, 'utf8'), data = JSON.parse(stored), text = JSON.stringify({ ...data, faces: leveled(data.faces, Object.fromEntries(levels)) }) + '\n'
    if (text !== stored) await writeFile(file, text)
  }
  console.log(`${levels.length} families with a level; highest: ${levels.slice(0, 25).map(([f, l]) => `${f} ${l}`).join(', ')}`)
  console.log('families by level', Object.entries(Object.groupBy(levels, ([, l]) => l)).map(([l, x]) => `${l}: ${x.length}`).join(', '))
}

if (import.meta.url === `file://${process.argv[1]}`) await main()
