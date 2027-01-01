import test from 'node:test'
import assert from 'node:assert/strict'
import { SITES, axesOf, bands, chooseLines, ownerOf, settingStyle, stated, styleIn, styleOf } from '../scripts/specimens.mjs'

test('a style is named by the page\'s own font name, less the family\'s', () => {
  const cases = [['Brinell ExtraLight Italic', 'brinell', 'ExtraLight Italic'], ['rosco-jr-light-italic', 'rosco-jr', 'Light Italic'], ['rosco-jr-regular-normal', 'rosco-jr', 'Regular'],
    ['Foundry Sterling BookIta', 'Foundry Sterling', 'Book Italic'], ['Foundry Sterling ExBold', 'Foundry Sterling', 'ExtraBold'], ['FoundrySterling___Demi', 'foundry-sterling', 'Demi'],
    ['ST Brel Regular', 'st-brel', 'Regular'], ['Dato Text Extra Bold', 'dato', 'Text ExtraBold'], ['Suiza', 'suiza', 'Regular'],
    ['Foundry Arkias Ult Lgt Rec', 'Foundry Arkias', 'UltraLight Reclined'], ['Foundry Monoline Ult', 'Foundry Monoline', 'UltraLight'], ['Foundry Monoline Ex Bd Ita', 'Foundry Monoline', 'ExtraBold Italic'], ['Foundry Arkias Semi', 'Foundry Arkias', 'SemiBold'], ['Catrina Family Thin', 'Catrina', 'Thin']]
  for (const [font, family, style] of cases) assert.equal(styleOf(font, family), style, font)
})

test('a variable font\'s style is the one its line names, a sentence naming none', () => {
  const read = text => styleIn(text, 'Reckham')
  assert.deepEqual(['Reckham №1 Demi Italic', '№3 Bold', 'Extra Bold', 'Medium Italic', '№74 Italic', 'Italic'].map(read), ['№1 Demi Italic', '№3 Bold', 'Extra Bold', 'Medium Italic', '№74 Italic', 'Italic'])
  assert.deepEqual(['Reckham', 'Light the fire', 'Bold & Bouncy', 'Reckham №4 Series'].map(read), [null, null, null, null])
  // A cut's width or size before its weight, and CoType's lightest.
  assert.deepEqual(['Reckham Display Thin Italic', 'Headline SemiBold', 'Air Italic', 'Display', 'Text'].map(read), ['Display Thin Italic', 'Headline SemiBold', 'Air Italic', null, null])
  assert.deepEqual([stated('Air Italic'), stated('Text Thin').weight], [{ weight: 100, slant: 'italic' }, 100])
})

test('a font set at weights is a face where the weight has a name, the page\'s own before the common one', () => {
  assert.deepEqual(axesOf('"MONO" 100, "slnt" -11, "wght" 600'), { MONO: 100, slnt: -11, wght: 600 }); assert.deepEqual(axesOf('normal'), {})
  const at = (style, weight, slant = 'normal', variation = 'normal', called) => settingStyle(style, { weight, style: slant, variation }, called)
  assert.equal(at('Regular', '400', 'normal', '"wght" 600'), 'SemiBold'); assert.equal(at('Regular', '400', 'italic', '"wght" 400'), 'Italic')
  assert.equal(at('Regular', '400', 'normal', '"MONO" 100, "slnt" -11, "wght" 300'), 'Mono Light Italic')
  assert.equal(at('Mono', '900'), 'Mono Black'); assert.equal(at('Mono', '400'), 'Mono'); assert.equal(at('Regular', '400'), 'Regular')
  assert.equal(at('Regular', '450', 'italic', 'normal', new Map([[450, 'Book']])), 'Book Italic')
  assert.equal(at('Regular', '994.75', 'normal', '"opsz" 18'), null); assert.equal(at('Regular', '400', 'normal', '"MONO" 60, "wght" 400'), null)
})

test('a page\'s own font is read by the foundry\'s way of naming it, its interface\'s by none', () => {
  const read = (id, css, slug) => SITES[id].font(css, slug)
  assert.equal(read('klim', 'k-soehne-vf'), 'soehne'); assert.equal(read('klim', 'SOEHNE'), null)
  assert.equal(styleOf(read('grilli', 'GT-Sectra-Latin-Cyrillic-Greek-Vietnamese-VF'), 'gt-sectra'), 'Regular'); assert.equal(read('grilli', 'GT-America-Arabic-VF'), null)
  assert.equal(read('swiss-typefaces', 'Suisse Int’l'), "Suisse Int'l"); assert.equal(read('swiss-typefaces', 'Suisse Intl'), null)
  assert.equal(styleOf(read('production-type', 'Cardinal Classic Short Medium Italic display'), 'cardinal'), 'Classic Short Medium Italic')
  assert.equal(read('displaay', 'font-e3049fbb', 'roobert'), 'roobert')
  assert.equal(read('cotype', 'aeonik-mono'), 'aeonik-mono'); assert.equal(read('cotype', 'aeonik-glyphs'), null)
  assert.equal(styleOf(read('designers-foundry', 'Wulkan Var Italic'), 'wulkan'), 'Italic'); assert.equal(read('newglyph', 'Baikal No Variable'), 'Baikal')
  assert.equal(read('socio-type', 'Gestura Mono'), 'Gestura Mono'); assert.equal(read('socio-type', 'Main Onsite'), null); assert.equal(read('djr', 'RoslindaleDispCnd-LightX'), null)
})

test('a style\'s name states its weight and slope', () => {
  const cases = [['ExtraBold Italic', 800, 'italic'], ['Text Bold', 700, 'upright'], ['Medium', 500, 'upright'], ['Regular', 400, 'upright'], ['Semilight', 350, 'upright'], ['Engschrift Extrathin', 50, 'upright'], ['UltraBlack', 900, 'upright'], ['Regular SuperSlanted', 400, 'oblique'], ['Thin Retalic', 100, 'oblique'], ['Hairline Reclined', 50, 'oblique'], ['№74 Italic', null, 'italic']]
  for (const [style, weight, slant] of cases) assert.deepEqual(stated(style), { weight, slant }, style)
})

test('a font belongs to the typeface with the longest name it starts with, and the page\'s own text face to none', () => {
  const slugs = ['andes', 'andes-neue', 'netto-and-icons', 'rosco-jr'], css = { 'netto-and-icons': 'netto' }
  assert.equal(ownerOf('Andes Neue Bold', slugs, css), 'andes-neue'); assert.equal(ownerOf('Andes Bold', slugs, css), 'andes')
  assert.equal(ownerOf('netto-regular-normal', slugs, css), 'netto-and-icons'); assert.equal(ownerOf('halvar-mittel', slugs, css), null)
})

test('a face keeps its most lettered distinct lines and its own name last, for the picture', () => {
  assert.deepEqual(chooseLines(['Brinell', ' Quirky  spud boys ', 'Quirky spud boys', 'Aa', 'Bold', 'Sphinx of black quartz', 'noon'], 'Brinell'), ['Sphinx of black quartz', 'Quirky spud boys', 'Bold', 'Brinell'])
  const kept = chooseLines(['Brinell', 'Bold', 'Quirky spud boys', 'Aa'], 'Brinell'); assert.deepEqual(kept, ['Quirky spud boys', 'Bold', 'Brinell'])
  assert.deepEqual(chooseLines(['Кіло', 'Kilo'], 'Brinell'), ['Kilo']); assert.deepEqual(chooseLines(['やさしい'], 'Brinell', false), ['やさしい'])
})

// A white picture with rows of black drawn as [top, bottom, left, right].
const picture = (width, height, blocks) => {
  const pixels = Buffer.alloc(width * height, 255)
  for (const [top, bottom, left, right] of blocks) for (let y = top; y < bottom; y++) pixels.fill(0, y * width + left, y * width + right)
  return { width, height, channels: 1, pixels }
}
const ink = { x: 10, y: 10, width: 580, height: 180 }

test('a picture of two lines is read as two, dots joined to their letters, a badge left out', () => {
  const lines = bands(picture(600, 200, [[10, 80, 10, 590], [110, 190, 10, 590]]), ink)
  assert.deepEqual(lines.map(l => [l.y, l.height]), [[10, 70], [110, 80]])
  const dotted = bands(picture(600, 200, [[10, 20, 100, 120], [24, 50, 10, 590], [54, 80, 10, 590], [110, 190, 10, 590]]), ink)
  assert.deepEqual(dotted.map(l => [l.y, l.height]), [[10, 70], [110, 80]])
  const badge = bands(picture(600, 200, [[10, 40, 10, 50], [60, 120, 10, 590], [135, 190, 10, 590]]), ink)
  assert.deepEqual(badge.map(l => [l.y, l.height]), [[60, 60], [135, 55]])
})

test('one line stays one, and two that touch are cut where the least ink runs', () => {
  assert.equal(bands(picture(600, 100, [[10, 90, 10, 590]]), { x: 10, y: 10, width: 580, height: 80 }).length, 1)
  const touching = bands(picture(600, 200, [[10, 95, 10, 590], [95, 105, 300, 310], [105, 190, 10, 590]]), ink)
  assert.equal(touching.length, 2); assert.ok(touching[0].y + touching[0].height <= 106 && touching[1].y >= 95)
})
