// The fonts on the visitor's own machine: a Mac's Helvetica, a PC's Verdana, a designer's Graphik. The page sets the crop's
// words in them where no host serves the face. `local()` answers by a font's full name alone and asks no permission; a CSS
// family name would not do, since Windows gives Arial for Helvetica. What it finds then draws by its family, the browser
// choosing the weight, whose names differ from maker to maker.
const system = /^(Mac|iP)/.test(globalThis.navigator?.platform ?? '') ? new Map([['SF Pro', 'system-ui']]) : new Map()  // Apple's own face has no name a page can ask for
const found = new Map()
/** The CSS family that draws a face from this machine, or null when it is not installed. */
export function installed({ family, styleName }) {
  const key = `${family}|${styleName ?? ''}`
  if (!found.has(key)) found.set(key, system.has(family) ? Promise.resolve(system.get(family))
    : new FontFace('installed', ['', ' Regular', ' Roman', ' Book', ' Medium', styleName && ` ${styleName}`].filter(s => s != null).map(s => `local(${JSON.stringify(family + s)})`).join(', ')).load().then(() => family, () => null))
  return found.get(key)
}
