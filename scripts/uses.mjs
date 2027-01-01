// Fonts In Use, read as a designer would show it: the pictures of its feed (scripts/uses.py), each line of letters ranked as the
// page ranks a crop, against the typefaces a person named for the use. Which line is set in which nobody wrote down, so a line is
// right when it finds any of them, and a use found when one of its lines, a dozen at most, is.
//
//   node scripts/uses.mjs [--dry]     needs scripts/uses.py and scripts/embeddings.mjs uses -> bench/uses.json
import { readFile, writeFile } from 'node:fs/promises'
import { catalogNames, rankOf, twinSets } from './photos.mjs'
import { shownIn } from './screens.mjs'
import { encoderHash, rankReads, savedReads } from './ranked.mjs'

const share = (list, test) => list.length ? Math.round(1e4 * list.filter(test).length / list.length) / 1e4 : null, within = n => rank => rank !== null && rank <= n
/** `uses`, each with its typefaces' names, and its lines' ranks by typeface, `found[use][line][name]`: what share of lines and of uses name one right. */
export function score(uses, ranks) {
  const best = lines => name => lines.reduce((least, line) => line[name] === null || line[name] === undefined ? least : Math.min(least ?? Infinity, line[name]), null), any = (line, test) => Object.values(line).some(test)
  const held = uses.map((use, i) => ({ use, lines: ranks[i], names: use.names.filter(name => use.held[name]) })).filter(u => u.names.length && u.lines.length), lines = held.flatMap(u => u.lines), faces = held.flatMap(u => u.names.map(best(u.lines)))
  const read = (list, test) => ({ count: list.length, top1: share(list, v => test(v, within(1))), top5: share(list, v => test(v, within(5))) })
  return { pictures: uses.length, typefaces: new Set(uses.flatMap(u => u.names)).size, held: new Set(held.flatMap(u => u.names)).size, uses: read(held, (u, test) => u.lines.some(line => any(line, test))), lines: read(lines, any), named: read(faces, (rank, test) => test(rank)) }
}

async function main() {
  const names = await catalogNames(), twins = await twinSets(), uses = (await readFile('.data/photos/uses/uses.jsonl', 'utf8')).trim().split('\n').map(line => JSON.parse(line)), reads = [...(await savedReads('uses')).values()].filter(r => r.e), ranked = await rankReads(reads, ['popular', 'all'])
  for (const use of uses) use.held = Object.fromEntries(use.names.map(name => [name, shownIn({ name }, names)]))
  const rows = searched => uses.map(use => reads.flatMap((r, i) => r.id.startsWith(use.file) ? [Object.fromEntries(use.names.flatMap(name => use.held[name] ? [[name, rankOf(ranked[i][searched], use.held[name].family, twins.get(use.held[name].familyId))]] : []))] : []))
  const all = rows('all'), report = { date: new Date().toISOString().slice(0, 10), encoderSha256: await encoderHash(), method: 'The pictures of Fonts In Use\'s feed, their lines of letters boxed by macOS Vision and ranked as the page ranks a crop. A line is right when it finds any typeface named for its use, a use when one of its lines, a dozen at most, does. Only uses with a typeface a catalog holds count.',
    popular: score(uses, rows('popular')), all: score(uses, all), list: uses.map((use, i) => ({ use: use.use, date: use.date, typefaces: Object.fromEntries(use.names.map(name => [name, use.held[name] ? Math.min(...all[i].map(line => line[name] ?? 99), 99) : null])) })) }
  for (const searched of ['popular', 'all']) { const { uses: u, lines, named, pictures, typefaces, held } = report[searched], pct = v => `${(100 * v).toFixed(1)}%`; console.log(`${searched}: ${pictures} pictures of ${typefaces} typefaces, ${held} held; uses ${u.count}: ${pct(u.top1)} ${pct(u.top5)}; lines ${lines.count}: ${pct(lines.top1)} ${pct(lines.top5)}; typefaces named ${named.count}: ${pct(named.top1)} ${pct(named.top5)}`) }
  if (!process.argv.includes('--dry')) await writeFile('bench/uses.json', JSON.stringify(report, null, 1) + '\n')
}

if (import.meta.url === `file://${process.argv[1]}`) await main()
