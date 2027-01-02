// Websites that load a given font, asked of HTTP Archive (https://har.fyi), whose monthly crawl keeps the name inside every font file
// a page downloads. Wanted are the fonts in wide use the model has seldom seen: of level LEAST and up (bench/popularity.json), their
// text read on fewer than SITES development sites. Gives up to PER pages for each, the most visited first; scripts/web_screens.mjs then
// visits them (--wanted). A site's role stays its origin's hash, and the tests read none of these: a site chosen for its font is no fair sample.
//
//   node scripts/font_sites.mjs --dry     what the query would read, and nothing read
//   node scripts/font_sites.mjs [--month 2026-12-01]     -> .data/screens/wanted.json     needs `gcloud auth login --configuration=gpu-font`
import { readFile, writeFile } from 'node:fs/promises'
import { spawnSync } from 'node:child_process'
import { normalize } from './photos.mjs'

const LEAST = 2, TOP = 7, SITES = 30, PER = 60, CAP = 900e9 // bytes a query may read, under the free 1 TiB a month
/** What a file's name says of its weight and kind, at its end: a font is looked for without it too. */
const WEIGHT = String.raw`([\s_-]*(black|bold|book|demi|extra|heavy|italic|oblique|light|medium|regular|roman|semi|thin|ultra|variable|vf|web|\d00))+$`
const option = (name, fallback) => { const at = process.argv.indexOf(`--${name}`); return at < 0 ? fallback : process.argv[at + 1] }

/** The fonts to look for: in wide use, met on fewer than `sites` development sites. */
export function wanted(levels, pictures, { least = LEAST, top = TOP, sites = SITES } = {}) {
  const met = new Map()
  for (const { role, set, family, from } of pictures) if (role === 'development' && (set === 'screens' || set === 'retina')) (met.get(family) ?? met.set(family, new Set()).get(family)).add(from)
  return Object.entries(levels).filter(([family, level]) => level >= least && level < top && (met.get(family)?.size ?? 0) < sites).map(([family]) => family)
}

/** The query: each wanted family, by the name its files give, whole or with its weight left out, written as `normalize` writes it, and the pages that load it. */
export const query = (families, month, per = PER) => `
WITH named AS (
  SELECT page, rank, LOWER(COALESCE(JSON_VALUE(payload, '$._font_details.names[16]'), JSON_VALUE(payload, '$._font_details.names[1]'))) AS name
  FROM \`httparchive.crawl.requests\`
  WHERE date = '${month}' AND client = 'desktop' AND is_root_page AND type = 'font'),
fonts AS (
  SELECT page, rank, REGEXP_REPLACE(NORMALIZE(family, NFKD), r'[^a-z0-9]', '') AS family
  FROM named, UNNEST([name, REGEXP_REPLACE(name, r'${WEIGHT}', '')]) AS family)
SELECT family, page, rank FROM (SELECT family, page, MIN(rank) AS rank FROM fonts WHERE family IN (${families.map(f => `'${normalize(f)}'`).join(', ')}) GROUP BY family, page)
WHERE TRUE QUALIFY ROW_NUMBER() OVER (PARTITION BY family ORDER BY rank, FARM_FINGERPRINT(page)) <= ${per}`

/** The names a file's own may be wanted by, whole and with its weight left out, as the query matches them. */
export const calledFor = name => [...new Set([name, name.toLowerCase().replace(new RegExp(WEIGHT), '')].map(normalize))]

/** The sites in the order to visit them, each with the fonts it is wanted for: a font's own sites in turn, a font of level 6 three for every one of level 2. */
export function visits(found, levels) {
  const level = new Map(Object.entries(levels).map(([family, l]) => [normalize(family), l])), turn = new Map(), fonts = new Map()
  for (const [family, origins] of Object.entries(found)) origins.forEach((origin, i) => {
    turn.set(origin, Math.min(turn.get(origin) ?? Infinity, (i + 1) / (level.get(family) ?? LEAST))); fonts.set(origin, [...(fonts.get(origin) ?? []), family])
  })
  return [...turn].sort((a, b) => a[1] - b[1] || (a[0] < b[0] ? -1 : 1)).map(([origin]) => ({ origin, fonts: fonts.get(origin) }))
}

function ask(sql, flags) {
  const { status, stdout, stderr } = spawnSync('bq', ['query', '--quiet', '--use_legacy_sql=false', '--format=json', ...flags], { input: sql, encoding: 'utf8', maxBuffer: 1 << 30, env: { ...process.env, CLOUDSDK_ACTIVE_CONFIG_NAME: 'gpu-font' } })
  if (status) throw new Error((stderr + stdout).trim().slice(0, 1500))
  return stdout
}

async function main() {
  const { levels } = JSON.parse(await readFile('bench/popularity.json', 'utf8')), pictures = (await readFile('.data/use/pictures.jsonl', 'utf8')).trim().split('\n').map(line => JSON.parse(line))
  const families = wanted(levels, pictures), sql = query(families, option('month', '2026-12-01'))
  const told = ask(sql, ['--dry_run']), bytes = Number(told.match(/"totalBytesProcessed":\s*"(\d+)"/)?.[1] ?? told.match(/(\d+) bytes/)?.[1])
  console.log(`${families.length} fonts; the query reads ${(bytes / 1e9).toFixed(1)} GB at most`)
  if (process.argv.includes('--dry')) return
  const rows = JSON.parse(ask(sql, [`--maximum_bytes_billed=${CAP}`, '--max_rows=1000000'])), found = Object.groupBy(rows, r => normalize(r.family))
  await writeFile('.data/screens/wanted.json', JSON.stringify(Object.fromEntries(Object.entries(found).map(([family, list]) => [family, list.map(r => new URL(r.page).origin)])), null, 1) + '\n')
  console.log(`${Object.keys(found).length} fonts found on ${new Set(rows.map(r => new URL(r.page).origin)).size} sites`)
}

if (import.meta.url === `file://${process.argv[1]}`) await main()
