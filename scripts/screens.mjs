// Web pages as people screenshot them: the crops scripts/web_screens.mjs cut from the homepages of the Chrome UX Report's
// top sites, each labelled by the font file Chromium drew it with (CDP CSS.getPlatformFontsForNode), so the label is the
// browser's own and not a guess. gpu-font reads every crop whose font a shipped catalog holds. Sites are split by hash: the
// held-out tenth is never trained on and is the read; the rest is development, which train.style_screens packs as views.
//
//   node scripts/screens.mjs [--until 2026-09-27T12:00:00Z]     needs `npm run demo`
import { readFile, writeFile } from 'node:fs/promises'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { matchPhotos, rankOf, twinSets, catalogNames, normalize, accuracy } from './photos.mjs'

const ROOT = '.data/screens', GOOGLE = 'google-fonts', DAFONT = 'dafont', { names: PUBLISHED, namesakes } = JSON.parse(readFileSync(new URL('../bench/drawn-names.json', import.meta.url)))
// What a font file adds to its family's name: a weight, a width, a slant, an optical size ("Google Sans 18pt"), and the codes
// foundries and web font services write for them ("Proxima Nova Rg", "Helvetica Neue LT W01", "Futura PT Web"); in Persian fonts the
// digits and letters a cut holds ("Vazirmatn FD": Farsi digits, "NL": no Latin, "Shabnam FD-WOL": without Latin).
const WORDS = 'hairline thin extra\\s?light ultra\\s?light light regular normal book roman medium semi\\s?bold demi\\s?bold demi bold extra\\s?bold ultra\\s?bold black heavy italic oblique condensed narrow cond rg lt th bk md bd sembd semibd smbld smbd smbold sb medi medm med blk extd it fd nl rd wol fanum ' +
  'variable var vf gx web font std pro com lt mt cyr cyrl w1g w\\d\\d trial display text \\d+pt \\d{2,3}', LAST = new RegExp(`[\\s_-]+(${WORDS.replaceAll(' ', '|')})$`, 'i')
// Joined to the name ("RobotoMedium"), a style word is told by its capital.
const JOINED = /(?<=[a-z0-9])(Thin|ExtraLight|UltraLight|Light|Regular|Book|Medium|Semi[Bb]old|Demi[Bb]old|Demi|Bold|ExtraBold|Black|Heavy|Italic|Condensed|Display|Text|Web|Trial|Variable|VF|LT|LTStd|Std|Pro)$/

// Nothing, or bytes or a full stop where a name should be, a tool's word for none (`false`), what the browser calls a file without
// one (OTS, its sanitizer), or a notice set in the name's place: a web font stripped of its name. Emoji are pictures, in no typeface.
export const unnamed = name => !/\p{L}/u.test(name ?? '') || /[\x00-\x1f\x7f]/.test(name) || /^(false|null|undefined|my ?font|unlicensed font|.*\bemoji|OTS derived font|WebSubsetFont|copyright\b.*|.*\bweb use only\b.*)$/i.test(name.trim())
// macOS gives its Chinese typefaces by their Chinese names, and the cuts it sets its own windows in by hidden ones; Apple lists them by
// the Latin ones (support.apple.com/120414).
const SYSTEM = { '蘋方-簡': 'PingFang SC', '蘋方-繁': 'PingFang TC', '蘋方-港': 'PingFang HK', '.蘋方 UI-簡': 'PingFang SC', '.蘋方 UI-繁': 'PingFang TC', '.蘋方 UI-港': 'PingFang HK', '.ThonburiUI': 'Thonburi' }
const TRIED = /^Test[\s_-]+(?=\p{Lu})/u  // a foundry's file for trying a font before it is bought: Test Söhne
/** A drawn font's name and that name with its style words taken off the end, one more each time. */
export function shorter(name) {
  const names = [name = SYSTEM[name.trim()] ?? name.trim()]
  if (TRIED.test(name)) names.push(name = name.replace(TRIED, ''))
  for (let cut; (cut = name.replace(LAST, '') === name ? name.replace(JOINED, '') : name.replace(LAST, '')) !== name; ) names.push(name = cut)
  return names
}
/** The name bench/drawn-names.json gives a file's own: Circular Std is LL Circular. */
export const given = name => PUBLISHED[normalize(name)] ?? name
/** The name without its style words. */
export const plain = name => shorter(name).at(-1)
// macOS's own typeface under the hidden names it gives the browser.
const HIDDEN = { sfns: 'sfpro', systemfont: 'sfpro', sfnsmono: 'sfmono', sfnsrounded: 'sfprorounded' }
/** The name a drawn font is published under, when bench/drawn-names.json knows its file's; else its own without style words. */
export const published = name => shorter(name).map(shown => PUBLISHED[normalize(shown)]).find(Boolean) ?? plain(name)
// A weight, a slant or an optical size alone at the end, one at a time: what a static file of a Google family adds to its name
// ("DM Sans 9pt", "Open Sans SemiBold", "open_sansbold"). A copy of that file elsewhere is no family of its own.
const CUT = /(?:[\s_-]+(?:hairline|thin|extra\s?light|ultra\s?light|light|regular|normal|book|medium|semi\s?bold|demi\s?bold|demi|bold|extra\s?bold|ultra\s?bold|black|heavy|italic|oblique|variable|var|vf|trial|\d+pt)|(?<=[a-z0-9])(?:Thin|ExtraLight|Light|Regular|Medium|Semi[Bb]old|Bold|ExtraBold|Black|Italic|Variable|VF)|(?<=^open_sans)(?:light|regular|medium|semibold|bold))$/i
/** A name and that name with those taken off its end, one more each time. */
export const cuts = name => { const out = [name = name.trim()]; for (let next; (next = name.replace(CUT, '')) !== name && next;) out.push(name = next); return out }
// The house a typeface is sold by, which people leave out: Benguiat is ITC Benguiat, Comic Sans is Comic Sans MS, Lausanne is TWK
// Lausanne. The other way round FF Scala is also Scala, but ITC Garamond a design of its own.
const HOUSES = key => [...['itc', 'ff', 'adobe', 'linotype', 'monotype', 'abc', 'twk', 'gt'].map(house => house + key), ...['ms', 'mt', 'lt', 'bt', 'std', 'mn'].map(house => key + house)]
const HOUSE = /^(?:ITC(?!\s?Garamond)|FF|ABC|TWK|GT|LL|HAL|PP|FS|TT|MVB)(?=[\s_-]|[A-Z][a-z])[\s_-]*/
/** A name without the house before it. */
export const unhoused = name => name.replace(HOUSE, '') || name
/** The catalog family a drawn font belongs to: Google's when style words alone part them, its own name when indexed, else the
 * longest that is once style words come off its end, else that name with its house's, or without it, though Google's Ultra is not
 * GT Ultra nor DaFont's Brown LL Brown; null when none is or the name is empty or garbled (a subset web font named by bytes). */
export function familyOf(name, names) {
  if (unnamed(name)) return null
  const google = cuts(name).map(shown => names.get(normalize(shown))).find(hit => hit?.catalog === GOOGLE)
  if (google) return google
  const shown = shorter(name), keys = shown.map(normalize).filter(Boolean), own = key => names.get(HIDDEN[key] ?? key) ?? (PUBLISHED[key] && names.get(normalize(PUBLISHED[key])))
  for (const key of keys) { const hit = own(key); if (hit) return hit }
  for (const key of keys.filter(key => key.length > 3)) { const hit = HOUSES(key).map(housed => names.get(housed)).find(Boolean); if (hit) return hit }
  for (const key of shown.filter(name => unhoused(name) !== name).map(name => normalize(unhoused(name))).filter(key => key.length > 3)) { const hit = own(key); if (hit && ![GOOGLE, DAFONT].includes(hit.catalog)) return hit }
  return null
}
/** An answer that links to DaFont means the font DaFont holds under that name, whoever else has one: its Gotham, Hobo and
 * Bauhaus are not the typefaces known by those names. */
export const onDafont = url => { try { return /(^|\.)dafont\.com$/.test(new URL(url).host) } catch { return false } }
const NAMESAKES = new Set(namesakes)
/** DaFont's font of a name nobody linked there, unless it is known to be another design than the one websites draw under that
 * name (`namesakes` of bench/drawn-names.json, found by scripts/learned.mjs): TikTok Text is not DaFont's Tiktok. */
export const unlinked = (name, dafont) => { const hit = familyOf(name, dafont); return hit && !NAMESAKES.has(normalize(hit.family)) ? hit : null }
const views = new WeakMap()
/** The catalog family a known picture shows, by its font's name and, of an answer, its link: DaFont's own where the link leads
 * there, else another catalog's, and DaFont's only when no other holds the name. `names` is catalogNames(). */
export function shownIn({ name, url }, names) {
  if (!views.has(names)) {
    const view = { dafont: new Map(), others: new Map() }
    for (const [key, hit] of names) { const held = hit.catalogs ?? [hit.catalog], other = held.find(id => id !== DAFONT), as = id => ({ ...hit, catalog: id, familyId: hit.ids?.[id] ?? hit.familyId }); if (held.includes(DAFONT)) view.dafont.set(key, as(DAFONT)); if (other || !held.includes(DAFONT)) view.others.set(key, as(other)) }
    views.set(names, view)
  }
  const { dafont, others } = views.get(names)
  return onDafont(url) ? familyOf(name, dafont) ?? familyOf(name, others) : familyOf(name, others) ?? unlinked(name, dafont)
}

/** A site's role: one in ten by the hash of its origin is `held-out`, never trained on; the rest `development`, which
 * train.style_screens packs as training views. The same rule as train/style_fonts.py's for open families. */
export const siteRole = origin => parseInt(createHash('sha1').update(origin).digest('hex').slice(0, 8), 16) % 10 === 0 ? 'held-out' : 'development'

/** The records whose picture is theirs and whose site is what its role says. Two sites that lead to one host once wrote their
 * crops under the same names, so a picture is its last record's; and a held-out site that leads where a development site also
 * led was seen in training, so it is no read. */
export function sound(records, others = []) {
  const host = r => new URL(r.url).host, own = [...new Map(records.map(r => [r.image, r])).values()], seen = new Set([...records, ...others].filter(r => siteRole(r.origin) === 'development').map(host))
  return own.filter(r => siteRole(r.origin) === 'development' || !seen.has(host(r)))
}
/** The records whose picture shows their line: read back by scripts/web_seen.py, three in five of its letters and digits at least.
 * One it has not looked at, or in a script it cannot read, stays; five stars or a flag, no letter or digit in them, are no line of a font. */
export const SEEN = .6
export const shown = (records, looks) => { const seen = new Map(looks.map(l => [l.image, l.seen])); return records.filter(r => /[\p{L}\p{N}]/u.test(r.text ?? 'a') && (seen.get(r.image) ?? 1) >= SEEN) }
const rows = async (file, none) => (await readFile(file, 'utf8').catch(error => { if (none && error.code === 'ENOENT') return ''; throw error })).split('\n').filter(Boolean).map(line => JSON.parse(line))
/** Where scripts/web_screens.mjs keeps the websites' lines: at one pixel a point, at two as a Retina screen draws them (--scale 2), and those of the sites visited for a font seldom seen (--wanted). */
export const WEB = { screens: ROOT, retina: `${ROOT}-2x`, wanted: `${ROOT}-wanted` }
export async function webRecords(set = 'screens') {
  const first = set === 'screens', others = first ? [] : await rows(`${ROOT}/records.jsonl`, true)
  return shown(sound(await rows(`${WEB[set]}/records.jsonl`, !first), others), await rows(`${WEB[set]}/seen.jsonl`, true))
}

/** Records captured up to `until`, each with the catalog family of its font; the rest counted by why they were left. */
export function indexed(records, names, until = Infinity) {
  const kept = [], left = { later: 0, unnamed: 0, 'not indexed': 0 }
  for (const record of records) {
    if (Date.parse(record.capturedAt) > until) { left.later++; continue }
    if (unnamed(record.font?.family)) { left.unnamed++; continue }
    const truth = shownIn({ name: record.font.family }, names)
    if (truth) kept.push({ record, truth, role: siteRole(record.origin) }); else left['not indexed']++
  }
  return { kept, left }
}

/** Accuracy over crops and over families (scripts/photos.mjs), with the sites the crops came from. */
export const summary = list => { const { families, ...rest } = accuracy(list); return { crops: list.length, families, sites: new Set(list.map(s => s.record.origin)).size, ...rest } }

async function main() {
  const at = process.argv.indexOf('--until'), until = at < 0 ? Date.now() : Date.parse(process.argv[at + 1])
  if (!Number.isFinite(until)) throw new Error('--until takes a date, as 2026-09-27T12:00:00Z')
  const records = await webRecords()
  const { kept, left } = indexed(records, await catalogNames(), until), read = records.filter(r => Date.parse(r.capturedAt) <= until)
  const { browser, adapter, encoderSha256, results } = await matchPhotos(kept.map(({ record }) => ({ path: `${ROOT}/${record.image}`, box: [0, 0, 1e9, 1e9] })))
  const twins = await twinSets(), scored = kept.map((item, i) => ({ ...item, ...results[i], rank: rankOf(results[i].rows, item.truth.family, twins.get(item.truth.familyId)) }))
  const slices = key => Object.fromEntries([...new Set(scored.map(key))].sort().map(value => [value, summary(scored.filter(s => key(s) === value))]))
  const size = px => px < 14 ? 'under 14 px' : px < 20 ? '14–19 px' : px < 32 ? '20–31 px' : '32 px and over'
  const times = scored.map(s => s.ms).sort((a, b) => a - b), time = p => Math.round(times[Math.floor(p * (times.length - 1))])
  const report = {
    set: { name: 'Web screens', collector: 'scripts/web_screens.mjs', sites: 'homepages of the Chrome UX Report\'s top origins, where robots.txt allows',
      label: 'the font file Chromium drew the line with (CSS.getPlatformFontsForNode), one font a line',
      until: new Date(until).toISOString(), recordsSha256: createHash('sha256').update(read.map(r => JSON.stringify(r)).join('\n')).digest('hex'),
      crops: read.length, sites_visited: new Set(read.map(r => r.origin)).size, indexed: { crops: kept.length, families: new Set(kept.map(k => k.truth.family)).size }, left },
    rule: 'Right when the drawn font\'s family, or a family the page folds into that row, is among the first rows the page shows (5); any weight counts.',
    crop: 'The whole crop: one line of text as the collector cut it.',
    catalogs: 'All: every shipped catalog searched as one.', browser, adapter, encoderSha256, date: new Date().toISOString().slice(0, 10),
    timeMs: { median: time(0.5), p95: time(0.95), from: 'image bytes to ranked rows, warm' },
    unread: Object.fromEntries([...new Set(scored.map(s => s.status))].filter(s => s !== 'ok').map(s => [s, scored.filter(x => x.status === s).length])),
    results: { all: summary(scored), role: slices(s => s.role), catalog: slices(s => s.truth.catalog), font: slices(s => s.record.font.custom ? 'web font' : 'installed font'),
      size: slices(s => size(s.record.css.fontSize)), length: slices(s => s.record.text.length < 10 ? 'under 10 characters' : s.record.text.length < 20 ? '10–19 characters' : '20 characters and over') }
  }
  // One crop a line, so the report stays readable and diffs stay small; the site and the text stay out: they are the page's.
  const rows = scored.map(s => JSON.stringify({ family: s.truth.family, px: s.record.css.fontSize, ...(s.status !== 'ok' && { status: s.status }), rank: s.rank, first: s.rows[0]?.name ?? null,
    score: s.rows[0] ? Math.round(s.rows[0].score * 1e3) / 1e3 : null }))
  await writeFile('bench/screens.json', JSON.stringify(report, null, 1).slice(0, -2) + `,\n "crops": [\n  ${rows.join(',\n  ')}\n ]\n}\n`)
  const pct = v => v === null ? '–' : `${(100 * v).toFixed(1)}%`
  for (const [name, r] of [['all', report.results.all], ...Object.entries(report.results.role), ...Object.entries(report.results.font), ...Object.entries(report.results.size)])
    console.log(`${name}: ${r.crops} crops, ${r.families} families: top-1 ${pct(r.top1)}, top-5 ${pct(r.top5)}; by family top-1 ${pct(r.byFamily.top1)}, top-5 ${pct(r.byFamily.top5)}`)
  console.log(`median ${report.timeMs.median} ms, p95 ${report.timeMs.p95} ms on ${adapter}`)
}

if (import.meta.url === `file://${process.argv[1]}`) await main()
