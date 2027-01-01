// The surface a crop's text stands on. A crop of a button, a banner or a field shows more than the letters and what is
// behind them: a strip of the page along an edge, the page round a button's corners, a border. The preparation takes the
// background from the crop's edge (prepare.mjs), so there the button itself became the ink, one black bar with no letters
// in it. What lies round the surface is painted with the surface's colour here, the picture's size kept; a crop with
// nothing round its surface comes back as it is, the same object.

const NEAR = 32      // of 255 in any channel: two pixels this close are one colour
const SIDE = .9      // of a side of the crop, what a strip along it covers at least; letters have gaps
const THICK = .45    // of the crop, a strip's thickness at most; one of many colours, a picture's edge, over half as much
const PIXELS = 250000

/** The crop with its text's surroundings painted out, a step at a time: a button on a card on a page takes three. */
export function surface(image, matte = 255) {
  for (let pass = 0; pass < 3; pass++) { const next = entered(image, matte); if (!next) break; image = next }
  return image
}

function entered(image, matte) {
  const { width: W, height: H } = image, step = Math.max(1, Math.ceil(Math.sqrt(W * H / PIXELS))), w = Math.ceil(W / step), h = Math.ceil(H / step), n = w * h
  if (w < 8 || h < 8) return null
  const rgb = new Uint8Array(n * 3)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = 4 * (y * step * W + x * step), a = image.data[p + 3] / 255
    for (let c = 0; c < 3; c++) rgb[3 * (y * w + x) + c] = a * image.data[p + c] + (1 - a) * matte
  }
  const near = (i, colour) => Math.abs(rgb[3 * i] - colour[0]) <= NEAR && Math.abs(rgb[3 * i + 1] - colour[1]) <= NEAR && Math.abs(rgb[3 * i + 2] - colour[2]) <= NEAR
  const median = list => [0, 1, 2].map(c => Uint8Array.from(list, i => rgb[3 * i + c]).sort()[list.length >> 1])
  const ring = []
  for (let x = 0; x < w; x++) ring.push(x, (h - 1) * w + x)
  for (let y = 1; y < h - 1; y++) ring.push(y * w, y * w + w - 1)
  const back = median(ring), own = new Uint8Array(n)
  for (let i = 0; i < n; i++) own[i] = near(i, back) ? 1 : 0
  const found = pieces(w, h, i => !own[i]), out = new Uint8Array(n)
  const strips = [...found.filter(strip).map(piece => piece.pixels), ...peeled()]
  let colour = back
  if (strips.length) for (const pixels of strips) for (const i of pixels) out[i] = 1
  else {
    const inner = body()
    if (!inner) return null
    colour = inner.colour; out.set(inner.out)
  }
  // The blend between what is painted out and what stays, a pixel or two wide, goes with it.
  for (let pass = 0; pass < 2; pass++) for (const i of edgeOf(out)) if (!near(i, colour)) out[i] = 1
  const painted = { width: W, height: H, data: new Uint8ClampedArray(image.data) }
  for (let y = 0; y < H; y++) for (let x = 0, row = Math.floor(y / step) * w; x < W; x++) {
    if (!out[row + Math.floor(x / step)]) continue
    const p = 4 * (y * W + x); for (let c = 0; c < 3; c++) painted.data[p + c] = colour[c]; painted.data[p + 3] = 255
  }
  return painted

  /** A line of the crop, `k` from a side: top, bottom, left, right. */
  function lineAt(side, k) { return side < 2 ? Array.from({ length: w }, (_, x) => (side ? h - 1 - k : k) * w + x) : Array.from({ length: h }, (_, y) => y * w + (side === 3 ? w - 1 - k : k)) }
  function share(line, test) { let n = 0; for (const i of line) if (test(i)) n++; return n / line.length }
  function even(line) { const its = median(line); return share(line, i => near(i, its)) >= SIDE }

  /** Whether a piece lies along a side of the crop from end to end: a strip of the page, a border, a neighbouring band with no text in it. */
  function strip({ pixels, left, right, top, bottom, edges }) {
    return edges.some((count, side) => {
      const thick = side < 2 ? bottom - top + 1 : right - left + 1, span = side < 2 ? w : h, deep = side < 2 ? h : w
      if (count < span * SIDE || thick > deep * THICK || pixels.length < thick * span * SIDE) return false
      if (thick <= deep * THICK * .55) return true
      let plain = 0; for (let k = 0; k < thick; k++) if (even(lineAt(side, k))) plain++
      return plain >= thick * SIDE
    })
  }

  /** The same for strips that meet at a corner and make one piece: lines taken from a side while the strip fills them, with the surface right
   * after. Letters hung from a line that runs the crop's width, as Devanagari's are, leave their stems there. */
  function peeled() {
    return [0, 1, 2, 3].flatMap(side => {
      const deep = side < 2 ? h : w, taken = []
      let k = 0
      for (; k < deep * THICK; k++) { const line = lineAt(side, k); if (share(line, i => !own[i]) < SIDE || !even(line)) break; taken.push(line) }
      while (k < deep * THICK && k < taken.length + 2 && share(lineAt(side, k), i => !own[i]) > 1 - SIDE) k++  // the blend between the two
      return taken.length && k < deep && share(lineAt(side, k), i => !own[i]) <= 1 - SIDE ? taken : []
    })
  }

  /** The largest thing that differs from the crop's edge, when it is solid: a button or a card, or a border drawn round the text. Its colour, or the
   * colour inside the border, is the text's surface, when it has letters in it: several pieces, together wider than tall. */
  function body() {
    const all = found.reduce((s, piece) => s + piece.pixels.length, 0), largest = found.toSorted((a, b) => b.pixels.length - a.pixels.length)[0]
    if (!largest) return null
    const { pixels, left, right, top, bottom } = largest, wide = right - left + 1, tall = bottom - top + 1
    if (wide < w * .5 || tall < 8) return null
    const mine = new Uint8Array(n); for (const i of pixels) mine[i] = 1
    const outer = new Uint8Array(n), stack = ring.filter(i => own[i]); for (const i of stack) outer[i] = 1
    while (stack.length) { const i = stack.pop(), x = i % w; for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) if (j >= 0 && j < n && own[j] && !outer[j]) { outer[j] = 1; stack.push(j) } }
    // A plate is whole but for its corners; a word of heavy letters that touch is ragged along its top and foot as well.
    let held = 0, inside = 0, bare = 0, middle = 0
    for (let y = top; y <= bottom; y++) for (let x = left; x <= right; x++) {
      const i = y * w + x, core = x - left > tall / 2 && right - x > tall / 2
      if (core) middle++
      if (outer[i]) { if (core) bare++ } else { held++; if (!own[i]) inside++ }
    }
    if (held < wide * tall * .8 || bare > middle * .03) return null
    let plate = median(pixels), gone = outer
    if (pixels.filter(i => near(i, plate)).length < held * .4) {  // not a plate but a line drawn round one: what it closes in is the surface
      const holes = pieces(w, h, i => !outer[i] && !mine[i]).toSorted((a, b) => b.pixels.length - a.pixels.length)
      if (!holes.length || holes[0].pixels.length < held * .4) return null
      const hole = holes[0], within = pixels.filter(i => { const x = i % w, y = (i - x) / w; return x > hole.left && x < hole.right && y > hole.top && y < hole.bottom }).length
      if (within > pixels.length * .1) return null  // it runs through what it closes in: letters joined to their ground, not a border
      plate = median(holes[0].pixels); gone = outer.slice(); for (const i of pixels) gone[i] = 1
    }
    const rim = gone.slice(); for (let pass = 0; pass < 2; pass++) for (const i of edgeOf(rim)) rim[i] = 1
    const letters = pieces(w, h, i => !rim[i] && !near(i, plate)).filter(piece => piece.pixels.length > 2)
    // Ink outside that amounts to a third of the letters' is text of its own, and the crop shows two surfaces, not one on another.
    if (letters.length < 2 || (all - inside) * 3 > letters.reduce((s, piece) => s + piece.pixels.length, 0)) return null
    const width = Math.max(...letters.map(l => l.right)) - Math.min(...letters.map(l => l.left)) + 1, height = Math.max(...letters.map(l => l.bottom)) - Math.min(...letters.map(l => l.top)) + 1
    return width < height * 1.2 ? null : { colour: plate, out: gone }
  }

  function edgeOf(mask) {
    const edge = []
    for (let i = 0; i < n; i++) if (!mask[i]) { const x = i % w; if (x && mask[i - 1] || x < w - 1 && mask[i + 1] || i >= w && mask[i - w] || i < n - w && mask[i + w]) edge.push(i) }
    return edge
  }
}

/** The connected pieces of the pixels `takes` accepts: their pixels, their box, and how much of the top, bottom, left and right side they lie on. */
function pieces(w, h, takes) {
  const seen = new Uint8Array(w * h), found = []
  for (let from = 0; from < w * h; from++) {
    if (seen[from] || !takes(from)) continue
    const pixels = [from], piece = { pixels, left: w, right: -1, top: h, bottom: -1, edges: [0, 0, 0, 0] }; seen[from] = 1
    for (let k = 0; k < pixels.length; k++) {
      const x = pixels[k] % w, y = (pixels[k] - x) / w
      piece.left = Math.min(piece.left, x); piece.right = Math.max(piece.right, x); piece.top = Math.min(piece.top, y); piece.bottom = Math.max(piece.bottom, y)
      if (y === 0) piece.edges[0]++; if (y === h - 1) piece.edges[1]++; if (x === 0) piece.edges[2]++; if (x === w - 1) piece.edges[3]++
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy, j = yy * w + xx
        if (xx >= 0 && yy >= 0 && xx < w && yy < h && !seen[j] && takes(j)) { seen[j] = 1; pixels.push(j) }
      }
    }
    found.push(piece)
  }
  return found
}
