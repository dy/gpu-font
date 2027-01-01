"""What Google Fonts lists and serves of the shipped Google catalog, and the labels its faces take from that.

The catalog is built from the google/fonts repository, which keeps families Google Fonts has since delisted: a font
stays in circulation long after its page is gone, so a delisted family stays searchable, marked `delisted` and linked
to its folder in the repository. Weight and slope come from each family's METADATA.pb, the values Google serves the
file under: older files state 250 for Thin and 275 for ExtraLight in their own OS/2 table, which the API refuses.

    python scripts/google_listing.py check                 ask Google; write bench/google-listing.json
    python scripts/google_listing.py label <catalog.json>  relabel a built Google catalog in place, its vectors untouched
"""
import datetime, json, re, sys, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.corpus import CACHE, COMMIT

LISTING, INVENTORY, CATALOG = ROOT / 'bench/google-listing.json', ROOT / 'bench/corpus.json', ROOT / 'models/encoder/google-fonts.json'
FAMILIES, CSS = 'https://fonts.google.com/metadata/fonts', 'https://fonts.googleapis.com/css2?family='
REPOSITORY = f'https://github.com/google/fonts/tree/{COMMIT}/'
WEIGHTS = {100: 'Thin', 200: 'ExtraLight', 300: 'Light', 400: 'Regular', 500: 'Medium', 600: 'SemiBold', 700: 'Bold', 800: 'ExtraBold', 900: 'Black'}
OLD_WEIGHTS = {250: 100, 275: 200}  # Google's own convention for static files before 2019, for a file METADATA.pb leaves out


def served_styles(text):
    """METADATA.pb's (weight, italic) of each font file."""
    field = lambda block, pattern: re.search(pattern, block).group(1)
    return {field(b, r'filename:\s*"([^"]+)"'): (int(field(b, r'weight:\s*(\d+)')), field(b, r'style:\s*"(\w+)"') == 'italic') for b in re.findall(r'^fonts\s*\{(.*?)^\}', text, re.M | re.S)}


def style_name(weight, italic):
    name = WEIGHTS[min(900, max(100, round(weight / 100) * 100))]
    return ('Italic' if name == 'Regular' else f'{name} Italic') if italic else name


def label(entries, families, styles, files, delisted):
    """Catalog faces with the weight, slope and style name Google serves each under, and delisted families marked and linked
    to their folder in the repository. `styles`: family id -> served_styles; `files`: face id -> (file name, whether its
    weight is a variable axis's, which is the weight served)."""
    out = []
    for entry in entries:
        if entry['familyId'] not in families: out.append(entry); continue  # joined after the pinned revision, labelled when indexed
        name, variable = files[entry['id']]
        weight, italic = entry['weight'], entry['style'] == 'italic'
        if not variable: weight, italic = styles[entry['familyId']].get(name, (OLD_WEIGHTS.get(weight, weight), italic))
        kept = {k: v for k, v in entry.items() if k not in ('delisted', 'sourceUrl')}
        out.append({**kept, 'styleName': style_name(weight, italic), 'weight': weight, 'style': 'italic' if italic else 'normal',
                    **({'delisted': True, 'sourceUrl': REPOSITORY + families[entry['familyId']]['folder']} if entry['familyId'] in delisted else {})})
    return out


def labelled(entries, delisted):
    """`label` with the pinned repository's metadata."""
    families = {f['id']: f for f in json.loads(INVENTORY.read_text())['families']}
    variable = {face['path']: 'wght' in face['axes'] for f in families.values() for face in f['faces']}
    files = {f['id']: (f['path'].split('/')[-1], variable[f['path']]) for f in json.loads((ROOT / '.data/style/faces.json').read_text())['faces'] if f['path'] in variable}
    styles = {i: served_styles((CACHE / families[i]['folder'] / 'METADATA.pb').read_text()) for i in {e['familyId'] for e in entries} & families.keys()}
    return label(entries, families, styles, files, delisted)


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30)


def query(face):
    """The face as the page asks for it (googleCss in app.mjs)."""
    axes = f":ital,wght@1,{face['weight']}" if face['style'] == 'italic' else '' if face['weight'] == 400 else f":wght@{face['weight']}"
    return CSS + urllib.parse.quote_plus(face['family']) + axes


def served(face):
    """Whether the API serves the face: it answers 400 for one it does not have. Anything else is no answer and raises."""
    for attempt in range(3):
        try:
            with get(query(face)): return True
        except urllib.error.HTTPError as error:
            if error.code == 400: return False
            if attempt == 2: raise
        except OSError:
            if attempt == 2: raise


def check():
    """Families gone from Google's list are delisted; the API still serves some of them, and lacks some faces of listed ones,
    so every face is asked for, under the weight Google serves it at."""
    with get(FAMILIES) as response: listed = {f['family'] for f in json.load(response)['familyMetadataList']}
    faces = labelled(json.loads(CATALOG.read_text())['faces'], ())
    if len(listed) < 1000: raise ValueError(f'Google listed only {len(listed)} families: not its catalog')
    with ThreadPoolExecutor(12) as pool: answers = list(pool.map(served, faces))
    result = {'checked': datetime.date.today().isoformat(), 'source': FAMILIES, 'listed': len(listed),
              'delisted': sorted({f['familyId'] for f in faces if f['family'] not in listed}), 'unserved': sorted(f['id'] for f, ok in zip(faces, answers) if not ok),
              'scope': 'Families of the shipped Google catalog that Google Fonts no longer lists, kept and marked; faces its CSS API refuses as the page asks for them, which show a stored picture.'}
    LISTING.write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
    print(f"{len(listed)} families listed; {len(result['delisted'])} of the catalog's delisted, {len(result['unserved'])} of {len(faces)} faces not served")


def relabel(path):
    catalog = json.loads(Path(path).read_text()); before = catalog['faces']; catalog['faces'] = labelled(before, set(json.loads(LISTING.read_text())['delisted']))
    Path(path).write_text(json.dumps(catalog, ensure_ascii=False, separators=(',', ':')) + '\n')
    changed = sum((a['weight'], a['style'], a['styleName']) != (b['weight'], b['style'], b['styleName']) for a, b in zip(before, catalog['faces']))
    print(f"{path}: {changed} faces restyled, {len({f['familyId'] for f in catalog['faces'] if f.get('delisted')})} families marked delisted")


if __name__ == '__main__':
    if sys.argv[1:] == ['check']: check()
    elif len(sys.argv) == 3 and sys.argv[1] == 'label': relabel(sys.argv[2])
    else: raise SystemExit(__doc__)
