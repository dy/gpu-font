import test from 'node:test'
import assert from 'node:assert/strict'
import { channels, cutOf, items, sorted } from '../scripts/watch.mjs'
import { normalize } from '../scripts/photos.mjs'

const read = (channel, text) => channels[channel].read(text)
test('a feed\'s items are read, RSS or Atom', () => {
  assert.deepEqual(items('<rss><item><title><![CDATA[Söhne & co]]></title><link>https://a.test/1</link><pubDate>Wed, 09 Dec 2026 03:30:09 +0000</pubDate><category><![CDATA[Type Reviews]]></category></item></rss>')
    .map(({ title, link, date, categories }) => ({ title, link, date, categories })), [{ title: 'Söhne & co', link: 'https://a.test/1', date: '2026-12-09', categories: ['Type Reviews'] }])
  assert.deepEqual(items('<feed><entry><title>Add Inter &#8211; v4</title><link rel="alternate" href="https://b.test/2"/><updated>2026-10-28T00:00:00Z</updated></entry></feed>').map(i => [i.title, i.link, i.date]), [['Add Inter – v4', 'https://b.test/2', '2026-10-28']])
  assert.deepEqual(items('<rss></rss>'), []); assert.equal(items('<item><title>No date</title></item>')[0].date, null)
})

test('each channel names its typefaces, where and when they were shown', () => {
  const use = '<item><title>Poster</title><link>https://fontsinuse.com/uses/1/poster</link><description><![CDATA[<img src="https://assets.fontsinuse.com/static/use-media-items/1/2/upto-700xauto/a/b.jpeg"/><a href="https://fontsinuse.com/typefaces/1140/antique-olive"><img src="x.png"/></a><a href="https://fontsinuse.com/typefaces/1140/antique-olive">again</a><a href="https://fontsinuse.com/typefaces/7251/unidentified-typeface">?</a>]]></description><pubDate>Thu, 31 Dec 2026 10:00:00 +0000</pubDate></item>'
  assert.deepEqual(read('Fonts In Use', use), [{ name: 'Antique Olive', where: 'https://fontsinuse.com/uses/1/poster', date: '2026-12-31', image: 'https://assets.fontsinuse.com/static/use-media-items/1/2/upto-700xauto/a/b.jpeg' }])
  assert.deepEqual(read('Typewolf', '<item><title>Daylight</title><link>https://t.test/d</link><description><![CDATA[<img src="https://t.test/sotd/2026-12-14.png"/>]]></description><dc:subject><![CDATA[Grenette, Styrene]]></dc:subject></item>').map(s => [s.name, s.date]), [['Grenette', '2026-12-14'], ['Styrene', '2026-12-14']])
  assert.deepEqual(read('I Love Typography', '<item><title>Steven Heller’s Font of the Month: Thorn Serif</title></item><item><title>Structure in Type Design</title></item>').map(s => s.name), ['Thorn Serif'])
  assert.deepEqual(read('Typographica', '<item><title>Elfreth</title><category>Type Reviews</category></item><item><title>An obituary</title><category>News</category></item>').map(s => s.name), ['Elfreth'])
  assert.deepEqual(read('Google Fonts', ')]}\'\n{"familyMetadataList":[{"family":"Tiny5 Duo","dateAdded":"2026-10-28"}]}'), [{ name: 'Tiny5 Duo', where: 'https://fonts.google.com/specimen/Tiny5+Duo', date: '2026-10-28' }])
  assert.deepEqual(read('Fontshare', '{"fonts":[{"name":"Kihim","slug":"kihim","inserted_at":"2026-01-02T00:00:00Z"}]}'), [{ name: 'Kihim', where: 'https://www.fontshare.com/fonts/kihim', date: '2026-01-02' }])
})

test('what no catalog holds comes first, the most shown first, whatever spelling named it', () => {
  const held = new Map([['GT Sectra', 'in-use'], ['Inter', 'google-fonts']].map(([family, catalog]) => [normalize(family), { family, catalog }]))
  const rows = sorted([['Inter', 'a'], ['Sectra', 'a'], ['Gaya', 'a'], ['Aperçu', 'a'], ['Apercu', 'b'], ['Inter', 'b']].map(([name, where]) => ({ channel: 'Typewolf', name, where, date: null })), held, { gtsectra: 3, inter: 10 })
  assert.deepEqual(rows.map(r => [r.name, r.held, r.level, r.places]), [['Aperçu', null, null, 2], ['Gaya', null, null, 1], ['Inter', 'Inter', 10, 2], ['Sectra', 'GT Sectra', 3, 1]])
})

test('a typeface sold by size is held when one of its sizes is', () => {
  const held = new Map([['Tiempos Text', 'other'], ['Ivory Display', 'dafont']].map(([family, catalog]) => [normalize(family), { family, catalog }]))
  assert.equal(cutOf('Tiempos', held).family, 'Tiempos Text'); assert.equal(cutOf('Ivory', held), null); assert.equal(cutOf('Gaya', held), null)
})
