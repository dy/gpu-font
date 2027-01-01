import test from 'node:test'
import assert from 'node:assert/strict'
import { asMet, drawn, usedBy } from '../scripts/popular.mjs'
import { LEAST, shares, split, level, leveled, raised } from '../scripts/popularity.mjs'
import { normalize } from '../scripts/photos.mjs'

test('held-out sites give one picture a font and site, an unread one standing in by another of its font', () => {
  const held = ['https://m.youtube.com', 'https://site13.test'], crop = (origin, family, image) => ({ origin, font: { family }, image })
  const records = [crop(held[0], 'Arial', 'a1'), crop(held[0], 'Arial', 'a2'), crop(held[1], 'Arial', 'a3'), crop(held[1], 'Inter', 'i1'), crop('https://www.chess.com', 'Arial', 'x'), crop(held[0], '', 'y')]
  const reads = new Map(['a2', 'x'].map(image => [image, { id: image, e: image, name: 'another record\'s' }]))
  assert.deepEqual(asMet(records, reads), [{ id: `${held[0]} Arial`, e: 'a2', name: 'Arial' }, { id: `${held[1]} Arial`, e: 'a2', name: 'Arial' }])  // Inter: nothing read; x: a development site
  const items = Array.from({ length: 20 }, (_, i) => ({ id: `n${i}` }))
  assert.deepEqual(drawn(items, 5), drawn(items.toReversed(), 5)); assert.equal(drawn(items, 99).length, 20)
})

test('a font is read among those used as much as it, one no catalog holds among the least used', () => {
  assert.deepEqual(['Open Sans', 'Lora', 'Gilroy', 'Nobody', undefined].map(family => usedBy({ opensans: 10, lora: 6, gilroy: 3 }, family)), [7, 4, 0, 0, 0])
})

test('use is counted once a site or thread, as doublings of a share, and written on faces by name', () => {
  const s = shares([['arial', 'x'], ['arial', 'x'], ['arial', 'y'], ['inter', 'x'], ['inter', 'z'], ['lora', 'z']])
  assert.deepEqual([...s], [['arial', .4], ['inter', .4], ['lora', .2]])
  assert.deepEqual([0, 1e-5, 3e-5, .01, .1].map(level), [0, 1, 2, 10, 13])
  const levels = { arial: 12, arialblack: 3, roboto: 11 }, face = (family, more) => ({ id: family, family, ...more })
  assert.deepEqual(leveled([face('Arial'), face('Arial Black'), face('Roboto Medium'), face('Nobody', { level: 5 })], { levels }), [face('Arial', { level: 12 }), face('Arial Black', { level: 3 }), face('Roboto Medium', { level: 11 }), face('Nobody')])
})

test('a font on DaFont that only shares a famous name has the use of the answers that link to it', () => {
  const { levels, dafont } = split(new Map([['gotham', .4], ['pacifico', .3], ['coolvetica', .2]]), new Map([['gotham', .1], ['pacifico', .2], ['coolvetica', .2]]), new Set(['gotham']))
  assert.deepEqual([...levels].map(([f, s]) => [f, Number(s.toFixed(6))]), [['gotham', .3], ['pacifico', .3], ['coolvetica', .2]]); assert.deepEqual([...dafont], [['gotham', .1]])
  const use = { levels: { gotham: 9, pacifico: 7 }, dafont: { gotham: 1, hobo: 0 } }, face = (id, family, level) => ({ id, family, ...(level && { level }) })
  assert.deepEqual(leveled([face('dafont:face:gotham', 'Gotham'), face('adobe-fonts:face:gotham', 'Gotham'), face('dafont:face:pacifico', 'Pacifico'), face('dafont:face:hobo', 'Hobo', 7)], use).map(f => f.level), [1, 9, 7, undefined])
})

test('a classic, a typeface the feeds showed and every one of the foundries they are full of are in Popular, however seldom met', () => {
  const held = (...list) => new Map(list.map(([family, catalog]) => [normalize(family), { family, catalog }]))
  const levels = raised([['arial', 12], ['dante', 1]], ['Arial', 'Dante', 'Syntax', 'Tiempos', 'Vivaldi', 'Gaya'], held(['Arial', 'apple-system'], ['Dante', 'adobe-fonts'], ['Syntax', 'in-use'], ['Tiempos Text', 'other'], ['Vivaldi', 'dafont']))
  assert.deepEqual([...levels], [['arial', 12], ['dante', LEAST], ['syntax', LEAST], ['tiempostext', LEAST]])
  assert.deepEqual(leveled([{ id: 'klim:face:epicene', family: 'Epicene' }, { id: 'grilli:face:gt-america', family: 'GT America' }, { id: 'cast:face:dic', family: 'Dic' }], { levels: { gtamerica: 4 } }).map(f => f.level), [LEAST, 4, undefined])
})
