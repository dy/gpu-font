import test from 'node:test'
import assert from 'node:assert/strict'
import { score } from '../scripts/uses.mjs'

test('a use is found by its best line, a line by any typeface named, a typeface by its best line', () => {
  const use = (names, held) => ({ names, held: Object.fromEntries(names.map(name => [name, held.includes(name) ? {} : null])) })
  const report = score([use(['Futura', 'Helvetica', 'Gaya'], ['Futura', 'Helvetica']), use(['Gaya'], []), use(['Optima'], ['Optima']), use(['Didot'], ['Didot'])], [[{ Futura: 1, Helvetica: null }, { Futura: null, Helvetica: 4 }, { Futura: null, Helvetica: null }], [{}], [{ Optima: 9 }], []])
  assert.deepEqual(report, { pictures: 4, typefaces: 5, held: 3, uses: { count: 2, top1: .5, top5: .5 }, lines: { count: 4, top1: .25, top5: .5 }, named: { count: 3, top1: .3333, top5: .6667 } })
  assert.deepEqual(score([], []).uses, { count: 0, top1: null, top5: null })
})
