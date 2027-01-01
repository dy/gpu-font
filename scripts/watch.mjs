// The fonts designers show and foundries release, read from the feeds that announce them, against what the catalogs hold: what to
// add next. Each channel is one or two requests to an address its site publishes for readers of feeds; nothing is crawled.
// A name is a typeface's; `held` is the catalog family it is found under (scripts/screens.mjs shownIn) and `level` how much that
// family is used (scripts/popularity.mjs): from 2 up the page opens with it.
//
//   node scripts/watch.mjs [--days 90]     -> .data/watch/seen.jsonl, every name once a place, and the ones no catalog holds
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { catalogNames, normalize } from './photos.mjs'
import { shownIn } from './screens.mjs'

const AGENT = 'font-recognition-research/1.0', OUT = '.data/watch/seen.jsonl', DAY = 864e5
const decode = text => text.replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1').replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(n)).replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&[lr]squo;|&apos;/g, '’').replace(/&amp;/g, '&').trim()
/** A feed's items, { title, link, date, categories, text }, RSS or Atom alike. */
export function items(xml) {
  return [...xml.matchAll(/<(item|entry)[\s>][\s\S]*?<\/\1>/g)].map(([item]) => {
    const field = name => decode(item.match(new RegExp(`<${name}[^>]*>([\\s\\S]*?)</${name}>`))?.[1] ?? ''), date = new Date(field('pubDate') || field('published') || field('updated'))
    return { title: field('title'), link: field('link') || item.match(/<link[^>]*href="([^"]+)"/)?.[1], date: Number.isNaN(+date) ? null : date.toISOString().slice(0, 10), categories: [...item.matchAll(/<category[^>]*>([\s\S]*?)<\/category>/g)].map(m => decode(m[1])), subject: field('dc:subject'), text: field('description') }
  })
}
const fromSlug = slug => slug.split('-').map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(' ')

/** The typefaces a channel's answer names: { name, where, date, image }. */
export const channels = {
  'Fonts In Use': { urls: ['https://fontsinuse.com/main.rss', 'https://fontsinuse.com/staff-picks.rss'],
    read: xml => items(xml).flatMap(({ link, date, text }) => [...new Set([...text.matchAll(/\/typefaces\/\d+\/([a-z0-9-]+)/g)].map(m => m[1]))].filter(slug => slug !== 'unidentified-typeface')
      .map(slug => ({ name: fromSlug(slug), where: link, date, image: text.match(/<img src="([^"]*(?:use-media|use-images)[^"]*)"/)?.[1] }))) },
  Typewolf: { urls: ['https://www.typewolf.com/feed'],
    read: xml => items(xml).flatMap(({ link, subject, text }) => subject.split(/,\s*/).filter(Boolean).map(name => ({ name, where: link, date: text.match(/\/(\d{4}-\d\d-\d\d)\.\w+"/)?.[1] ?? null, image: text.match(/<img src="([^"]+)"/)?.[1] }))) },
  'I Love Typography': { urls: ['https://ilovetypography.com/feed/'], read: xml => items(xml).flatMap(({ title, link, date }) => title.match(/Font of the Month: (.+)$/)?.slice(1).map(name => ({ name, where: link, date })) ?? []) },
  Typographica: { urls: ['https://typographica.org/feed/'], read: xml => items(xml).filter(i => i.categories.includes('Type Reviews')).map(({ title, link, date }) => ({ name: title, where: link, date })) },
  'Google Fonts': { urls: ['https://fonts.google.com/metadata/fonts'], read: text => JSON.parse(text.slice(text.indexOf('{'))).familyMetadataList.map(f => ({ name: f.family, where: `https://fonts.google.com/specimen/${f.family.replaceAll(' ', '+')}`, date: f.dateAdded })) },
  Fontshare: { urls: ['https://api.fontshare.com/v2/fonts?limit=100', 'https://api.fontshare.com/v2/fonts?limit=100&offset=100'], read: text => JSON.parse(text).fonts.map(f => ({ name: f.name, where: `https://www.fontshare.com/fonts/${f.slug}`, date: f.inserted_at?.slice(0, 10) ?? null })) },
}

/** A typeface named as a whole that its maker sells by size, as its first cut: Tiempos is held as Tiempos Text. */
export const cutOf = (name, names) => ['text', 'display', 'headline', 'fine', 'deck', 'micro'].map(size => names.get(normalize(name) + size)).find(hit => hit && hit.catalog !== 'dafont') ?? null
/** What was seen, each name once with the places that showed it, those no catalog holds first and by places. */
export function sorted(seen, names, levels) {
  return [...Map.groupBy(seen, s => normalize(s.name))].filter(([key]) => key).map(([, list]) => {
    const held = shownIn({ name: list[0].name }, names) ?? cutOf(list[0].name, names)
    return { name: list[0].name, held: held?.family ?? null, catalog: held?.catalog ?? null, level: held ? levels[normalize(held.family)] ?? 0 : null, places: new Set(list.map(s => s.where)).size, channels: [...new Set(list.map(s => s.channel))], last: list.map(s => s.date ?? '').sort().at(-1) || null }
  }).sort((a, b) => !!a.held - !!b.held || b.places - a.places || (a.level ?? 0) - (b.level ?? 0) || (a.name < b.name ? -1 : 1))
}

async function main() {
  const at = process.argv.indexOf('--days'), days = at < 0 ? 90 : Number(process.argv[at + 1]), known = (await readFile(OUT, 'utf8').catch(() => '')).split('\n').filter(Boolean).map(line => JSON.parse(line)), id = s => `${s.channel} ${s.name} ${s.where}`, had = new Set(known.map(id)), added = []
  for (const [channel, { urls, read }] of Object.entries(channels)) for (const url of urls) {
    try {
      const response = await fetch(url, { headers: { 'user-agent': AGENT }, signal: AbortSignal.timeout(30000) })
      if (!response.ok) throw new Error(`answered ${response.status}`)
      for (const shown of read(await response.text())) { const row = { channel, ...shown }; if (!had.has(id(row))) { had.add(id(row)); added.push(row) } }
    } catch (error) { console.log(`${channel}: ${url} ${error.message}`) }
    await new Promise(done => setTimeout(done, 10000 * (new URL(url).host === 'fontsinuse.com')))  // its robots.txt asks for ten seconds
  }
  const seen = [...known, ...added]
  await mkdir('.data/watch', { recursive: true }); await writeFile(OUT, seen.map(s => JSON.stringify(s)).join('\n') + '\n')
  const since = new Date(Date.now() - days * DAY).toISOString().slice(0, 10), { levels } = JSON.parse(await readFile('bench/popularity.json', 'utf8')), rows = sorted(seen.filter(s => s.date === null || s.date >= since), await catalogNames(), levels)
  const missing = rows.filter(r => !r.held), hidden = rows.filter(r => r.held && r.catalog !== 'google-fonts' && r.level < 2)
  console.log(`${added.length} new of ${seen.length} seen; in the last ${days} days ${rows.length} typefaces, ${rows.length - missing.length} held, ${hidden.length} of them outside Popular`)
  console.log(`held by none: ${missing.map(r => `${r.name} (${r.channels.join(', ')}${r.places > 1 ? `, ${r.places} places` : ''})`).join('; ') || 'none'}`); console.log(`outside Popular: ${hidden.map(r => `${r.name} → ${r.held}, ${r.catalog}`).join('; ') || 'none'}`)
}

if (import.meta.url === `file://${process.argv[1]}`) await main()
