import test from 'node:test'
import assert from 'node:assert/strict'
import { familyOf, indexed, onDafont, plain, published, unhoused, shorter, SEEN, shown, shownIn, sound, unnamed, summary, siteRole } from '../scripts/screens.mjs'
import { normalize } from '../scripts/photos.mjs'

const names = new Map(['Roboto', 'Montserrat', 'Google Sans', 'Roboto Condensed', 'Inter'].map(family => [normalize(family), { family, catalog: 'google-fonts' }]))
const record = (family, capturedAt = '2026-09-25T10:00:00Z') => ({ capturedAt, origin: 'https://a.test', font: { family }, css: { fontSize: 16 }, text: 'Quiet rivers' })

test('a drawn font belongs to its own family before the family its style words leave', () => {
  assert.equal(familyOf('Roboto', names).family, 'Roboto')
  assert.equal(familyOf('Roboto Condensed', names).family, 'Roboto Condensed')  // indexed by that name: nothing is cut
  for (const [drawn, family] of [['Roboto Medium', 'Roboto'], ['Montserrat Thin', 'Montserrat'], ['Montserrat ExtraLight Italic', 'Montserrat'], ['Google Sans 18pt', 'Google Sans'], ['Inter Semi Bold', 'Inter'], ['Roboto 500', 'Roboto']])
    assert.equal(familyOf(drawn, names).family, family, drawn)
  assert.deepEqual(shorter('蘋方-簡'), ['PingFang SC']); assert.deepEqual(['蘋方-繁', '.蘋方 UI-繁', '.ThonburiUI'].map(published), ['PingFang TC', 'PingFang TC', 'Thonburi'])  // named in Chinese by macOS
  assert.equal(familyOf('Medium', names), null)       // style words alone name no family
  assert.equal(familyOf('Helvetica Neue', names), null)
  // Codes of foundries and web font services come off one at a time, so the longest indexed name wins.
  const more = new Map(['Proxima Nova', 'Helvetica Neue', 'Helvetica', 'Barlow', 'Barlow Semi Condensed', 'Source Sans 3', 'Futura PT', 'Gilroy', 'Roboto', 'SF Pro', 'Myriad Pro', 'Google Sans'].map(family => [normalize(family), { family }]))
  for (const [drawn, family] of [['Proxima Nova Rg', 'Proxima Nova'], ['Helvetica Neue LT Std', 'Helvetica Neue'], ['Helvetica Neue LT W01', 'Helvetica Neue'], ['Barlow Semi Condensed SemiBold', 'Barlow Semi Condensed'], ['Source Sans 3 VF', 'Source Sans 3'],
    ['Futura PT Web', 'Futura PT'], ['Gilroy-SemiBold', 'Gilroy'], ['RobotoMedium', 'Roboto'], ['.SF NS', 'SF Pro'], ['Myriad Pro', 'Myriad Pro'], ['Google Sans Text Medium', 'Google Sans'], ['Helvetica Neue LT W1G', 'Helvetica Neue'], ['Gilroy SmBld', 'Gilroy'], ['Gilroy Extd Medi', 'Gilroy'], ['Gilroy Medm', 'Gilroy'], ['Gilroy FD ExtraBold', 'Gilroy'], ['Gilroy Medium FD-WOL', 'Gilroy'], ['Gilroy-FaNum', 'Gilroy'], ['HelveticaNeueW23forSKY-Reg', 'Helvetica Neue'], ['Gilroy Regular Trial', 'Gilroy']])
    assert.equal(familyOf(drawn, more)?.family, family, drawn)
  assert.deepEqual(shorter('Neue Haas Grotesk Display Pro'), ['Neue Haas Grotesk Display Pro', 'Neue Haas Grotesk Display', 'Neue Haas Grotesk'])
  assert.equal(plain('Inter'), 'Inter')
  // A file's code is read as the published name: for a catalog that holds it, and to name a font none does.
  assert.equal(familyOf('HelveticaNeueCyr-Bold', more).family, 'Helvetica Neue'); assert.equal(published('Söhne Kräftig'), 'Söhne'); for (const file of ['CircularXX Book', 'Circular Std Bold', 'LLCircular Book', 'CircularXX TT Medium']) assert.equal(unhoused(published(file)), 'Circular', file); assert.equal(published('Test Söhne Buch'), 'Söhne'); assert.equal(published('Graphik Web'), 'Graphik')
})

test('a static file of a Google family is that family, whoever holds a copy; a classic is found under its house\'s name', () => {
  const held = new Map([['Open Sans', 'google-fonts'], ['DM Sans', 'google-fonts'], ['Roboto', 'google-fonts'], ['Roboto Condensed', 'google-fonts'], ['Open Sans SemiBold', 'github'], ['DM Sans 9pt', 'github'], ['RobotoBold', 'debian'],
    ['ITC Benguiat', 'adobe-fonts'], ['Comic Sans MS', 'adobe-fonts'], ['Helvetica Neue', 'adobe-fonts'], ['Helvetica', 'adobe-fonts'], ['FF DIN', 'in-use'], ['Diams', 'dafont'], ['ITC Dia', 'github']].map(([family, catalog]) => [normalize(family), { family, catalog }]))
  for (const [drawn, family] of [['Open Sans SemiBold', 'Open Sans'], ['DM Sans 9pt', 'DM Sans'], ['RobotoBold', 'Roboto'], ['Roboto Condensed Light', 'Roboto Condensed'], ['open_sansbold', 'Open Sans'],
    ['Benguiat Bold', 'ITC Benguiat'], ['Comic Sans', 'Comic Sans MS'], ['Neue Helvetica 75 Bold', 'Helvetica Neue'], ['DIN Bold', 'FF DIN'], ['Dia', undefined]])  // three letters are too few to guess a house
    assert.equal(familyOf(drawn, held)?.family, family, drawn)
})

test('a typeface is found with or without the house that sells it, though never another of its bare name on DaFont', () => {
  const held = new Map([['GT Sectra', 'in-use'], ['Favorit', 'in-use'], ['TWK Lausanne', 'in-use'], ['Apercu', 'in-use'], ['Söhne', 'in-use'], ['Norms', 'github'], ['Brown', 'dafont'], ['Ultra', 'google-fonts'], ['Garamond', 'github'], ['LL Akkurat', 'in-use'], ['Dia', 'github']].map(([family, catalog]) => [normalize(family), { family, catalog }]))
  for (const [drawn, family] of [['GTSectraDisplay-Bold', 'GT Sectra'], ['Sectra', 'GT Sectra'], ['ABC Favorit Medium', 'Favorit'], ['Lausanne 500', 'TWK Lausanne'], ['TWK Lausanne Pan 550', 'TWK Lausanne'], ['Aperçu', 'Apercu'], ['Test Sohne Halbfett', 'Söhne'],
    ['TTNorms-Bold', 'Norms'], ['LL Brown', undefined], ['Brown', 'Brown'], ['GT Ultra', undefined], ['ITC Garamond', undefined], ['Akkurat Pro', 'LL Akkurat'], ['LL Dia', undefined]])  // a name of three letters is too short to tell
    assert.equal(familyOf(drawn, held)?.family, family, drawn)
})

test('an answer on DaFont is told from one that links elsewhere', () => {
  for (const url of ['https://www.dafont.com/gotham.font', 'http://dafont.com/hobo.font?text=Hi']) assert.ok(onDafont(url), url)
  for (const url of ['https://www.typography.com/fonts/gotham', 'https://notdafont.com/x', 'https:// https://www.myfonts.com/', '', undefined]) assert.ok(!onDafont(url), String(url))
  // DaFont's Vivaldi is its own; the one sold elsewhere is Vivaldi MN, and a name only DaFont holds is DaFont's whoever links it.
  const held = new Map([['Vivaldi', ['dafont']], ['Vivaldi MN', ['adobe-fonts']], ['Gotham', ['dafont', 'adobe-fonts']], ['Coolvetica', ['dafont']], ['Bliss', ['dafont']]].map(([family, catalogs]) => [normalize(family), { family, catalog: catalogs[0], catalogs, familyId: `${catalogs[0]}/${family}`, ids: Object.fromEntries(catalogs.map(id => [id, `${id}/${family}`])) }]))
  const on = name => `https://www.dafont.com/${name}.font`, found = (name, url) => shownIn({ name, url }, held)?.familyId
  assert.deepEqual([found('Vivaldi'), found('Vivaldi', on('vivaldi')), found('Gotham Bold', 'https://www.typography.com/fonts/gotham'), found('Gotham', on('gotham')), found('Coolvetica'), found('Bliss', on('bliss')), found('Bliss'), found('Nobody')],
    ['adobe-fonts/Vivaldi MN', 'dafont/Vivaldi', 'adobe-fonts/Gotham', 'dafont/Gotham', 'dafont/Coolvetica', 'dafont/Bliss', undefined, undefined])  // the Bliss of websites is Jeremy Tankard's (bench/drawn-names.json)
})

test('empty and garbled names are left, never matched', () => {
  for (const name of ['', '.\x7f', '\x01\x02', '   ', undefined]) assert.equal(familyOf(name, names), null, JSON.stringify(name))
})

test('records are counted by why they were left, and a cut in time leaves the later ones', () => {
  const records = [record('Roboto'), record('Roboto Medium'), record(''), record('.\x7f'), record('Helvetica'), record('Inter', '2026-09-26T10:00:00Z')]
  const { kept, left } = indexed(records, names, Date.parse('2026-09-25T23:59:59Z'))
  assert.deepEqual(kept.map(k => k.truth.family), ['Roboto', 'Roboto'])
  assert.deepEqual(left, { later: 1, unnamed: 2, 'not indexed': 1 })
  assert.deepEqual(indexed([], names), { kept: [], left: { later: 0, unnamed: 0, 'not indexed': 0 } })
  assert.equal(indexed(records, names).kept.length, 3)  // no cut: every record is read
})

test('a picture two sites wrote is the later record\'s, and a held-out site leading where a development one did is left', () => {
  const crop = (origin, url, image, text) => ({ origin, url, image, text }), dev = ['https://www.chess.com', 'https://a.test'], held = ['https://m.youtube.com', 'https://site13.test']
  assert.deepEqual([...dev, ...held].map(siteRole), ['development', 'development', 'held-out', 'held-out'])
  const records = [crop(dev[0], 'https://same.test/', 'same-0', 'old'), crop(dev[1], 'https://same.test/b', 'same-0', 'new'), crop(held[0], 'https://same.test/c', 'same-9', 'seen'), crop(held[1], 'https://own.test/', 'own-0', 'unseen')]
  assert.deepEqual(sound(records).map(r => r.text), ['new', 'unseen'])
})

test('accuracy is given over crops and over families, each family once', () => {
  const crop = (family, rank) => ({ truth: { family }, record: { origin: 'https://a.test' }, rank })
  const s = summary([crop('Arial', 1), crop('Arial', 1), crop('Arial', 3), crop('Arial', 1), crop('Inter', null), crop('Inter', 7)])
  assert.deepEqual([s.crops, s.families, s.top1, s.top5, s.top20], [6, 2, 0.5, 0.6667, 0.8333])
  assert.deepEqual(s.byFamily, { top1: 0.375, top5: 0.5 })
  assert.deepEqual(summary([]), { crops: 0, families: 0, sites: 0, top1: null, top5: null, top20: null, byFamily: { top1: null, top5: null } })
})

test('a site is held out by the hash of its origin, one in ten, the same rule as train.style_screens', () => {
  assert.deepEqual(['https://www.chess.com', 'https://m.youtube.com', 'https://site3.test', 'https://site13.test'].map(siteRole), ['development', 'held-out', 'development', 'held-out'])
  const held = Array.from({ length: 2000 }, (_, i) => `https://site${i}.test`).filter(o => siteRole(o) === 'held-out').length
  assert.ok(held > 150 && held < 250, `${held} of 2000 held out`)
  assert.equal(indexed([record('Roboto')], names).kept[0].role, 'development')
})

test('a picture that does not show its line is left out, and stars or a flag for a line; one nobody looked at, or in a script nothing could read, stays', () => {
  const records = ['read.png', 'covered.png', 'unread.png', 'new.png'].map(image => ({ image }))
  assert.deepEqual(shown(records, [{ image: 'read.png', seen: .9 }, { image: 'covered.png', seen: SEEN - .01 }, { image: 'unread.png', seen: null }]).map(r => r.image), ['read.png', 'unread.png', 'new.png'])
  assert.deepEqual(shown(['★★★★★', '🇺🇸', '--:--', '12', 'ك', 'Home'].map((text, i) => ({ image: `${i}.png`, text })), []).map(r => r.text), ['12', 'ك', 'Home'])
})

test('a font whose file carries no name of its own is no label; a system font is', () => {
  for (const name of [null, '', ' ', '.', 'false', 'My Font', 'Unlicensed Font', 'Apple Color Emoji', '\u0001\u0002', 'OTS derived font', 'Copyright Klim Type Foundry', 'TN web use only', 'Web use ONLY | Copyright C Emtype Foundry | emtype.net']) assert.equal(unnamed(name), true, `${name}`)
  for (const name of ['.SF NS', 'Arial', '蘋方-繁', 'Copyrighter']) assert.equal(unnamed(name), false, name)
})
