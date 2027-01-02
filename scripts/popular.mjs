// The fonts people meet, found: real pictures with a known font, ranked as the page ranks them, in Popular, which it opens
// with, and in All. Web text from sites never counted or learned from, each crop as often as its font is drawn there, and the
// DaFont forum's requests from threads held out the same way. The embeddings are the shipped encoder's (scripts/embeddings.mjs);
// everything after them is the page's own code, so a change of the ranking or of a catalog is measured in minutes.
//
//   node scripts/popular.mjs [--sample 1200] [--dry]     needs scripts/embeddings.mjs and scripts/web_screens.mjs's records -> bench/popular.json
//   node scripts/popular.mjs --next [--sample 1200]      the 1,200 after those, to choose by: what is reported is never chosen on
import { readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { catalogNames, normalize, rankOf, twinSets } from './photos.mjs'
import { shownIn, siteRole, unnamed, webRecords } from './screens.mjs'
import { encoderHash, rankReads, savedReads } from './ranked.mjs'

const order = text => createHash('sha1').update(text).digest('hex')
export const REPORTED = 1200
/** `n` items in an order fixed by their ids, so two runs read the same ones; after the first `from`. */
export const drawn = (items, n, from = 0) => items.toSorted((a, b) => order(a.id) < order(b.id) ? -1 : 1).slice(from, from + n)
/** The families of bench/popularity.json cut by how much they are used: those of level 7 and up, of 4 to 6, and the rest. */
const USED = [7, 4, 0]
export const usedBy = (levels, family) => USED.find(least => (levels[normalize(family ?? '')] ?? 0) >= least)
/** Pictures in the shares the web draws their fonts: one for each font on each held-out site, the site's own crop when it was
 * read, else another read crop of that font, in turn. `reads` is a Map of image to what was read of it. */
export function asMet(records, reads) {
  const held = records.filter(r => siteRole(r.origin) === 'held-out' && !unnamed(r.font?.family)), pairs = Map.groupBy(held, r => `${r.origin} ${r.font.family}`), read = Map.groupBy(held.filter(r => reads.has(r.image)), r => r.font.family), turn = new Map()
  return [...pairs].flatMap(([id, crops]) => {
    const family = crops[0].font.family, own = crops.find(r => reads.has(r.image)), others = read.get(family) ?? [], n = turn.get(family) ?? 0
    if (!own && !others.length) return []
    if (!own) turn.set(family, n + 1)
    return [{ ...reads.get((own ?? others[n % others.length]).image), id, name: family }]
  })
}

async function main() {
  const at = process.argv.indexOf('--sample'), sample = at < 0 ? REPORTED : Number(process.argv[at + 1]), next = process.argv.includes('--next'), names = await catalogNames(), encoderSha256 = await encoderHash(), twins = await twinSets(), { levels } = JSON.parse(await readFile('bench/popularity.json', 'utf8'))
  const screens = await savedReads('screens'), retina = await savedReads('retina'), forum = await savedReads('forum')
  const sets = { web: asMet(await webRecords(), screens), retina: asMet(await webRecords('retina'), retina), forum: [...forum.values()].filter(r => r.role === 'held-out') }, items = []
  for (const [set, list] of Object.entries(sets)) {
    const reported = Math.min(REPORTED, list.length >> 1)  // of a small set, half
    for (const r of next ? drawn(list, sample, reported) : drawn(list, Math.min(sample, reported))) items.push({ set, name: r.name, truth: shownIn(r, names), e: r.e, at: r.at, lines: r.lines })
  }
  const known = items.filter(i => i.truth && i.e), ranked = await rankReads(known, ['popular', 'all', 'alone'])
  known.forEach((item, i) => { for (const [name, rows] of Object.entries(ranked[i])) item[name] = rankOf(rows, item.truth.family, twins.get(item.truth.familyId)) })
  const read = (list, key) => Object.fromEntries([1, 5, 20].map(n => [`top${n}`, list.filter(i => i[key] && i[key] <= n).length / list.length]))
  const report = { date: new Date().toISOString().slice(0, 10), encoderSha256, method: 'Real pictures whose font is known, from sites and threads never counted or learned from, ranked as the page ranks them: in Popular, which it opens with, and in All; `alone` is All by likeness without use. Shares are of every picture, so a font no catalog holds is a miss; `indexed` counts the pictures whose font one holds.', sets: {} }
  for (const set of Object.keys(sets)) {
    const list = items.filter(i => i.set === set), indexed = list.filter(i => i.truth && i.e), fonts = Object.entries(Object.groupBy(indexed, i => i.truth.family)).sort((a, b) => b[1].length - a[1].length || (a[0] < b[0] ? -1 : 1))
    report.sets[set] = { pictures: list.length, indexed: indexed.length, popular: read(list, 'popular'), all: read(list, 'all'), alone: read(list, 'alone'),
      used: USED.map((level, i) => { const met = list.filter(p => usedBy(levels, p.truth?.family) === level); return { level, families: level ? Object.values(levels).filter(l => l >= level && !(l >= USED[i - 1])).length : null, pictures: met.length, ...read(met, 'popular') } }),
      fonts: Object.fromEntries(fonts.slice(0, 40).filter(([, l]) => l.length >= 5).map(([family, l]) => [family, { pictures: l.length, ...read(l, 'popular') }])),
      missing: Object.entries(Object.groupBy(list.filter(i => !i.truth), i => i.name)).map(([name, l]) => [name, l.length]).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, 25).filter(([, n]) => n > 1) }
    const pct = v => `${(100 * v).toFixed(1)}%`, { fonts: each, missing, used, ...rest } = report.sets[set]
    console.log(`${set}: ${list.length} pictures, ${indexed.length} indexed. First, top five, top twenty: ${['popular', 'all', 'alone'].map(key => `${key} ${Object.values(rest[key]).map(pct).join(' ')}`).join('; ')}`)
    console.log(used.map(u => `level ${u.level} and up${u.families ? `, ${u.families} families` : ', or in no catalog'}: ${u.pictures} pictures ${pct(u.top1)} ${pct(u.top5)} ${pct(u.top20)}`).join('; '))
    console.log(Object.entries(each).slice(0, 24).map(([f, r]) => `${f} ${r.pictures}: ${pct(r.top1)} ${pct(r.top5)}`).join('; ')); console.log('missing', missing.slice(0, 14).map(([n, c]) => `${n} ${c}`).join(', '))
  }
  if (!next && !process.argv.includes('--dry')) await writeFile('bench/popular.json', JSON.stringify(report, null, 1) + '\n')
}

if (import.meta.url === `file://${process.argv[1]}`) await main()
