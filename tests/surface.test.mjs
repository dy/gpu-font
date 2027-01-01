import { test } from 'node:test'
import assert from 'node:assert/strict'
import { surface } from '../src/surface.mjs'
import { readings } from '../src/clean.mjs'
import { prepareLine } from '../src/line.mjs'

const W = 160, H = 48, PAGE = [250, 250, 250], BLUE = [0, 90, 200], INK = [255, 255, 255]
const picture = (paint, w = W, h = H) => { const data = new Uint8ClampedArray(w * h * 4); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data.set([...paint(x, y), 255], 4 * (y * w + x)); return { width: w, height: h, data } }
/** A word of eight letters, stems with a bar hanging from every other one. */
const word = (x, y) => { const k = x - 32, letter = Math.floor(k / 12), at = k - letter * 12; return k >= 0 && letter < 8 && y >= 16 && y < 34 && (at < 4 || letter % 2 === 0 && at < 9 && y < 20) }
const windows = image => prepareLine(readings(image)[0].image, { deskew: true, sampler: 'windows' }).windows.map(w => [w.width, w.height, ...Array.from(w.pixels, p => Math.round(p * 20))])
const button = inside => picture((x, y) => word(x, y) ? INK : inside(x, y) ? BLUE : PAGE), plain = windows(button(() => true))

test('a button reads as its text on the button\'s colour: strips of the page along its edges, the page all round it, its round ends, a border, a card on a card', () => {
  const ends = (x, y) => { const r = 16, cx = Math.max(8 + r, Math.min(W - 9 - r, x)), cy = Math.max(8 + r, Math.min(H - 9 - r, y)); return (x - cx) ** 2 + (y - cy) ** 2 <= r * r }
  const shapes = {
    'a strip above': (x, y) => y >= 7, 'strips above and below': (x, y) => y >= 7 && y < 41, 'a strip at the right': x => x < 150,
    'the page all round': (x, y) => x >= 8 && x < 150 && y >= 7 && y < 41, 'round ends': ends,
  }
  for (const [name, inside] of Object.entries(shapes)) assert.deepEqual(windows(button(inside)), plain, name)
  const box = (x, y, m) => x >= m && x < W - m && y >= m && y < H - m
  const dark = image => windows(picture((x, y) => word(x, y) ? [20, 20, 20] : image(x, y))), onPage = dark(() => PAGE)
  assert.deepEqual(dark((x, y) => box(x, y, 3) && !box(x, y, 8) ? BLUE : PAGE), onPage, 'a border five pixels thick')
  assert.deepEqual(dark((x, y) => box(x, y, 10) ? PAGE : box(x, y, 4) ? BLUE : [30, 30, 30]), onPage, 'a card on a card')
  assert.deepEqual(dark((x, y) => y < 5 || x < 6 && y < 44 ? BLUE : PAGE), onPage, 'two strips that meet at a corner')
  assert.deepEqual(dark((x, y) => y >= 42 ? [(x * 37) % 200, (x * 91) % 160, y * 3] : PAGE), onPage, 'the edge of a picture below')
  assert.deepEqual(dark((x, y) => y < 3 ? [0, 0, 0] : y >= 40 ? [120, 190, 220] : PAGE), onPage, 'two bands of two colours')
})

test('a crop with nothing round its surface is the same object: words, tight or loose, hung from a line, heavy and joined, one letter, a dash, a photograph', () => {
  const same = (name, paint, w, h) => { const image = picture(paint, w, h); assert.equal(surface(image), image, name) }, on = (ink, back = PAGE) => ink ? [20, 20, 20] : back
  same('a word', (x, y) => on(word(x, y))); same('light on dark', (x, y) => word(x, y) ? INK : BLUE)
  same('a word its crop touches', (x, y) => on(word(x + 32, y + 16)), 93, 18)
  same('a word hung from a line, tight', (x, y) => on(y < 4 || word(x + 32, y + 16)), 93, 18)
  const ring = (x, y, cx) => { const d = Math.hypot(x - cx, y - 20); return d < 18 && d > 9 }
  same('O', (x, y) => on(ring(x, y, 20)), 40, 40); same('OO', (x, y) => on(ring(x, y, 20) || ring(x, y, 60)), 80, 40)
  same('B', (x, y) => on(x >= 8 && x < 32 && y >= 2 && y < 38 && !(x > 14 && x < 26 && (y > 8 && y < 17 || y > 22 && y < 31))), 40, 40)
  const heavy = (x, y) => { const k = x - 20, at = k % 15; return k >= 0 && k < 120 && y >= 10 + Math.floor(k / 15) % 3 * 3 && y < 38 && !(at > 5 && at < 9 && y > 18 && y < 30) }  // letters that touch, each with a counter
  same('a heavy word, its letters joined', (x, y) => on(heavy(x, y)))
  same('a dash', (x, y) => on(y > 16 && y < 24 && x > 4 && x < 36), 40, 40); same('one colour', () => PAGE)
  let seed = 3; const noise = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31
  same('a texture', (x, y) => word(x, y) ? INK : [60 + 120 * noise(), 90 * noise(), 60 * noise()])
})

test('two bands with a line of text in each are two surfaces: neither is painted out', () => {
  const two = picture((x, y) => y < 48 ? word(x, y) ? INK : [200, 20, 30] : word(x, y - 48) ? [20, 20, 20] : PAGE, W, 96)
  assert.equal(surface(two), two)
})
