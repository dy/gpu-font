"""The typefaces macOS installs, as single static files: Helvetica, Times, Futura, Gill Sans, San Francisco and the rest of
what pages fall back to and designers reach for, every weight of each.

A collection file is split into its faces, each cut to Latin, Greek and Cyrillic; a variable file becomes its named
instances and CSS weights (scripts/instances.py). Faces without the basic Latin letters, colour and symbol fonts are left.
The archive is the `macos` source of scripts/open_fonts.py, pinned there as any other, and is never shipped: a catalog
keeps names, links and style vectors.

    python scripts/system_fonts.py      .data/manual/macos.zip
"""
import io, re, sys, tempfile, zipfile
from multiprocessing import Pool
from pathlib import Path
from fontTools import subset
from fontTools.fontBuilder import FontBuilder
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
from fontTools.ttLib import TTCollection, TTFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.instances import WEIGHTS, instantiate, named_instances, slug

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.data/manual/macos.zip'
FOLDERS = ['/System/Library/Fonts', '/System/Library/Fonts/Supplemental']
LETTERS = [*range(0x20, 0x530), *range(0x1E00, 0x2000), *range(0x2010, 0x2045), 0x20AC, 0x2122]
MANY = 24
LATIN = {ord(c) for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'}
# The interface faces carry hidden names; these are the ones Apple publishes them under (developer.apple.com/fonts).
NAMES = {'.SF NS': 'SF Pro', '.SF NS Mono': 'SF Mono', '.SF NS Rounded': 'SF Pro Rounded', '.SF Compact': 'SF Compact', '.SF Compact Rounded': 'SF Compact Rounded', '.New York': 'New York',
         'System Font': 'SF Pro', '.ThonburiUI': None, '.Keyboard': None, '.LastResort': None}


def kept(font):
    """Whether the face draws text: every basic Latin letter, no colour and no symbol encoding."""
    if any(t in font for t in ('COLR', 'sbix', 'CBDT', 'SVG ')) or 'cmap' not in font: return False
    return LATIN <= set(font.getBestCmap() or {})


def family_of(font):
    name = font['name'].getBestFamilyName() or ''
    return NAMES.get(name, None if name.startswith('.') else name)


def instances_of(font):
    """The variable face's named instances; one that names more than MANY (San Francisco's 376 run over width and grade too)
    gives its CSS weights instead, at the smallest optical size, as text is set, and at the default."""
    found = named_instances(font)
    if len(found) <= MANY: return found
    axes = {a.axisTag: a for a in font['fvar'].axes}; sizes = sorted({axes['opsz'].minValue, axes['opsz'].defaultValue}) if 'opsz' in axes else [None]
    return [(f'{name} {size:g}pt' if size and len(sizes) > 1 else name, {**{t: a.defaultValue for t, a in axes.items()}, 'wght': float(weight), **({'opsz': size} if size else {})})
            for weight, name in WEIGHTS.items() if axes['wght'].minValue <= weight <= axes['wght'].maxValue for size in sizes]


def cut(font):
    """The face with the letters of LETTERS alone: a Chinese face's thirty thousand glyphs take minutes to write."""
    options = subset.Options(); options.name_IDs = ['*']; options.name_languages = ['*']; options.notdef_outline = True; options.layout_features = ['kern', 'mark', 'mkmk', 'ccmp', 'locl', 'liga', 'calt']; options.hinting = False; options.drop_tables += ['morx', 'kerx', 'trak', 'feat', 'prop', 'ankr', 'just', 'bsln', 'opbd', 'lcar', 'vhea', 'vmtx', 'VORG']; options.ignore_missing_unicodes = True
    cutter = subset.Subsetter(options); cutter.populate(unicodes=LETTERS); cutter.subset(font)
    return font


def browsable(font, style):
    """What browsers require and a few of Apple's oldest files lack (Courier, Big Caslon): a Windows character map and an OS/2 table."""
    if not any(t.platformID == 3 and t.platEncID in (1, 10) for t in font['cmap'].tables):
        table = CmapSubtable.newSubtable(4); table.platformID, table.platEncID, table.language = 3, 1, 0
        table.cmap = {code: glyph for code, glyph in font.getBestCmap().items() if code < 0x10000}; font['cmap'].tables = [table]
    if 'OS/2' not in font:
        bold, italic = 'bold' in style.lower(), bool(re.search('italic|oblique', style, re.I)); line = font['hhea']
        FontBuilder(font=font).setupOS2(version=4, usWeightClass=700 if bold else 400, fsSelection=0x20 * bold | 0x01 * italic or 0x40, sTypoAscender=line.ascent, sTypoDescender=line.descent,
                                        sTypoLineGap=line.lineGap, usWinAscent=max(line.ascent, 0), usWinDescent=max(-line.descent, 0))


def named(data, family, style):
    """The file under the family's published name and the instance's own style: both are what the inventory reads."""
    font = TTFont(io.BytesIO(data), recalcTimestamp=False); names = font['name']
    for record in [n for n in names.names if n.nameID in (1, 2, 4, 6, 16, 17, 21, 22, 25)]: names.removeNames(nameID=record.nameID)
    for id, text in {1: family, 2: style, 4: f'{family} {style}', 6: re.sub(r'[^A-Za-z0-9-]', '', f'{family}-{style}'), 16: family, 17: style}.items(): names.setName(text, id, 3, 1, 0x409)
    browsable(font, style)
    stream = io.BytesIO(); font.save(stream)
    return stream.getvalue()


def faces_of(path):
    """One file's faces: (path in the archive, bytes)."""
    records = []
    collection = path.suffix.lower() == '.ttc'
    for index in range(len(TTCollection(path, lazy=True).fonts) if collection else 1):
        try:
            font = TTFont(path, fontNumber=index if collection else -1, recalcTimestamp=False)
            family = family_of(font) if kept(font) else None
            if not family: continue
            style = font['name'].getBestSubFamilyName() or 'Regular'
            cut(font)
            if 'fvar' in font:
                with tempfile.NamedTemporaryFile(suffix='.ttf') as single:
                    font.save(single.name)
                    found = [(name, instantiate(single.name, at)) for name, at in instances_of(font)]
            else:
                stream = io.BytesIO(); font.save(stream); found = [(style, stream.getvalue())]
            records += [(f'{slug(family)}/{slug(name)}{"-italic" if "Italic" in path.stem and "italic" not in name.lower() else ""}.ttf', named(data, family, name)) for name, data in found]
        except Exception as error: print(f'{path.name} {index}: {type(error).__name__}: {error}', file=sys.stderr)
    return records


def main():
    if sys.platform != 'darwin': raise SystemExit('The fonts are macOS\'s own: run on a Mac')
    files = [p for folder in FOLDERS for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in ('.ttf', '.otf', '.ttc')]
    faces = {}
    with Pool(4, maxtasksperchild=8) as pool:
        for records in pool.imap(faces_of, files):
            for name, data in records: faces.setdefault(name, data)  # a second file of one style is the same face
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(faces.items()): archive.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data)  # no clock in the bytes
    print(f"{len(faces)} faces of {len({n.split('/')[0] for n in faces})} families from {len(files)} files, {OUT.stat().st_size >> 20} MB")


if __name__ == '__main__': main()
