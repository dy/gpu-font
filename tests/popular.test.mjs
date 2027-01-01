import test from 'node:test'
import assert from 'node:assert/strict'
import { asMet, drawn } from '../scripts/popular.mjs'
import { shares, level, leveled } from '../scripts/popularity.mjs'

test('held-out sites give one picture a font and site, an unread one standing in by another of its font', () => {
  const held = ['https://m.youtube.com', 'https://site13.test'], crop = (origin, family, image) => ({ origin, font: { family }, image })
  const records = [crop(held[0], 'Arial', 'a1'), crop(held[0], 'Arial', 'a2'), crop(held[1], 'Arial', 'a3'), crop(held[1], 'Inter', 'i1'), crop('https://www.chess.com', 'Arial', 'x'), crop(held[0], '', 'y')]
  const reads = new Map(['a2', 'x'].map(image => [image, { id: image, e: image, name: 'another record\'s' }]))
  assert.deepEqual(asMet(records, reads), [{ id: `${held[0]} Arial`, e: 'a2', name: 'Arial' }, { id: `${held[1]} Arial`, e: 'a2', name: 'Arial' }])  // Inter: nothing read; x: a development site
  const items = Array.from({ length: 20 }, (_, i) => ({ id: `n${i}` }))
  assert.deepEqual(drawn(items, 5), drawn(items.toReversed(), 5)); assert.equal(drawn(items, 99).length, 20)
})

test('use is counted once a site or thread, as doublings of a share, and written on faces by name', () => {
  const s = shares([['arial', 'x'], ['arial', 'x'], ['arial', 'y'], ['inter', 'x'], ['inter', 'z'], ['lora', 'z']])
  assert.deepEqual([...s], [['arial', .4], ['inter', .4], ['lora', .2]])
  assert.deepEqual([0, 1e-5, 3e-5, .01, .1].map(level), [0, 1, 2, 10, 13])
  const levels = { arial: 12, arialblack: 3, roboto: 11 }, face = (family, more) => ({ id: family, family, ...more })
  assert.deepEqual(leveled([face('Arial'), face('Arial Black'), face('Roboto Medium'), face('Nobody', { level: 5 })], levels), [face('Arial', { level: 12 }), face('Arial Black', { level: 3 }), face('Roboto Medium', { level: 11 }), face('Nobody')])
})
