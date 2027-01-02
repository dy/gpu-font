import test from 'node:test'
import assert from 'node:assert/strict'
import { calledFor, query, visits, wanted } from '../scripts/font_sites.mjs'

test('the fonts looked for are in wide use and seldom met on development sites', () => {
  const met = (family, n, more) => Array.from({ length: n }, (_, i) => ({ role: 'development', set: i % 2 ? 'retina' : 'screens', family, from: `https://${i}.test`, ...more }))
  const pictures = [...met('sohne', 3), ...met('lora', 30), ...met('gtamerica', 40, { role: 'held-out' }), ...met('futura', 40, { set: 'forum' }), ...met('calibre', 1), ...met('calibre', 1)]
  assert.deepEqual(wanted({ arial: 12, sohne: 4, lora: 5, gtamerica: 3, futura: 6, calibre: 2, rare: 1 }, pictures), ['sohne', 'gtamerica', 'futura', 'calibre'])
  assert.deepEqual(wanted({ calibre: 2 }, pictures, { sites: 1 }), [])  // two pictures of one site are one site
})
test('a name goes into the query as letters and digits alone', () => {
  const sql = query(["O'Söhne; DROP", 'GT America'], '2026-12-01', 5)
  assert.ok(sql.includes("IN ('osohnedrop', 'gtamerica')") && sql.includes("date = '2026-12-01'") && sql.includes('<= 5'))
})
test('a font is wanted by its name whole or without its weight', () => {
  assert.deepEqual(calledFor('GT America Medium Italic'), ['gtamericamediumitalic', 'gtamerica'])
  assert.deepEqual(calledFor('Archivo Black'), ['archivoblack', 'archivo'])
  assert.deepEqual(calledFor('Söhne'), ['sohne'])
  assert.ok(query(['a'], '2026-12-01').includes(String.raw`r'([\s_-]*(black|`))
})
test('each font has its sites visited in turn, the more used sooner, a site once for all its fonts', () => {
  const found = { graphik: ['a', 'b', 'c'], calibre: ['d', 'b'] }
  assert.deepEqual(visits(found, { Graphik: 6, Calibre: 2 }), [{ origin: 'a', fonts: ['graphik'] }, { origin: 'b', fonts: ['graphik', 'calibre'] }, { origin: 'c', fonts: ['graphik'] }, { origin: 'd', fonts: ['calibre'] }])
})
