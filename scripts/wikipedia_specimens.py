"""The specimens of Wikipedia's articles on typefaces: a line or a page of each classic, set in it, under a free licence.

An English article on a typeface carries an infobox naming the font and the picture that shows it ({{Infobox font}},
{{Infobox typeface}}). The pictures teach the matcher the classics no foundry's page or forum thread shows often
enough (scripts/learned.mjs): Walbaum, Syntax, Rotis, Johnston, DIN 1451, Transport. The API is read in batches of
fifty, one request at a time, five seconds apart; a refusal is waited out as long as it says.

    python scripts/wikipedia_specimens.py list      the articles, their fonts and pictures -> articles.jsonl
    python scripts/wikipedia_specimens.py images    the pictures, 1280 px wide or as they are -> images/, images.jsonl
    python scripts/wikipedia_specimens.py boxes     their text lines, by macOS Vision -> boxes.jsonl
"""
import hashlib, json, re, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'.data/photos/wikipedia'
API = 'https://en.wikipedia.org/w/api.php'
AGENT = 'font-recognition-research/1.0'
BOX = re.compile(r'\{\{\s*Infobox (?:typeface|font)\b', re.I)
FILE = re.compile(r'(?:File:|Image:)?\s*([^|\[\]{}<>\n=]+?\.(?:svg|png|gif|jpe?g|tiff?))', re.I)


def get(url, data=None, pause=1):
    """What a URL holds; a 429 waited out by its Retry-After, four times at most."""
    for _ in range(5):
        time.sleep(pause)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers={'User-Agent': AGENT}), timeout=120) as response: return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429: raise
            wait = int(error.headers.get('Retry-After') or 60); print(f'429: waiting {wait} s', flush=True); time.sleep(min(wait, 300)+5)
    raise SystemExit('Refused five times: stop and come back later')


def api(**query):
    """Every page of a query's results, following `continue`."""
    extra = {}
    while True:
        data = json.loads(get(API, urllib.parse.urlencode({**query, **extra, 'format': 'json', 'formatversion': 2, 'maxlag': 5}).encode(), pause=5))
        if 'error' in data: raise RuntimeError(data['error'])
        yield data['query']
        if 'continue' not in data: return
        extra = data['continue']


def infobox(text):
    """The article's typeface infobox, its nested templates included; None without one."""
    start = BOX.search(text)
    if not start: return None
    depth, at = 0, start.start()
    for brace in re.finditer(r'\{\{|\}\}', text[at:]):
        depth += 1 if brace[0] == '{{' else -1
        if not depth: return text[at:at+brace.end()]
    return None


def field(box, name):
    found = re.search(rf'\|\s*{name}\s*=(.*?)(?=\n\s*\||\n?\}}\}}\s*$)', box, re.S | re.I)
    return found[1].strip() if found else ''


def plain(wiki):
    """Wikitext as read: links by their label, no tags, templates, emphasis or comments."""
    return re.sub(r"<!--.*?-->|<ref.*?(?:/>|</ref>)|<[^>]+>|\{\{[^}]*\}\}|\[\[(?:[^|\]]*\|)?|\]\]|'{2,}", '', wiki, flags=re.S).strip()


def specimen(title, text):
    """An article's font and the files its infobox shows it by; None without an infobox."""
    box = infobox(text)
    if box is None: return None
    bare = re.sub(r' \([^)]*\)$', '', title)
    files = [name.strip() for key in ('image', 'sample') for name in FILE.findall(field(box, key))]
    return {'article': title, 'font': re.sub(r'\s*\([^)]*\)$', '', re.split(r'[\n|]', plain(field(box, 'name')))[0].strip()) or bare, 'title': bare, 'files': list(dict.fromkeys(files))}


def listing():
    ids = [page['pageid'] for query in api(action='query', list='embeddedin', eititle='Template:Infobox typeface', einamespace=0, eilimit=500) for page in query['embeddedin']]
    OUT.mkdir(parents=True, exist_ok=True); rows = []
    for at in range(0, len(ids), 50):
        for query in api(action='query', pageids='|'.join(map(str, ids[at:at+50])), prop='revisions', rvprop='content', rvslots='main'):
            rows += [row for page in query['pages'] if (row := specimen(page['title'], page['revisions'][0]['slots']['main']['content']))]
    (OUT/'articles.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
    print(f"{len(rows)} articles on typefaces, {sum(bool(row['files']) for row in rows)} with a specimen")


def images():
    rows = [json.loads(line) for line in (OUT/'articles.jsonl').read_text().splitlines()]; names = list(dict.fromkeys(name for row in rows for name in row['files']))
    known = OUT/'images.jsonl'; done = {json.loads(line)['file'] for line in known.read_text().splitlines()} if known.exists() else set(); (OUT/'images').mkdir(exist_ok=True)
    left = [name for name in names if name not in done]
    with known.open('a') as log:
        for at in range(0, len(left), 50):
            asked = {f'File:{name}'.replace('_', ' '): name for name in left[at:at+50]}
            for query in api(action='query', titles='|'.join(asked), prop='imageinfo', iiprop='url|size|mime|extmetadata', iiurlwidth=1280):
                renamed = {n['to']: n['from'] for n in query.get('normalized', [])}
                for page in query['pages']:
                    name = asked.get(page['title']) or asked.get(renamed.get(page['title'], '')); info = (page.get('imageinfo') or [None])[0]
                    if not name or not info: continue
                    small = info['width'] <= 1280 and info['mime'] in ('image/png', 'image/jpeg', 'image/gif'); url = info['url'] if small else info['thumburl']
                    try: data = get(url)
                    except urllib.error.HTTPError as error: print(name, error.code); continue
                    path = f"{hashlib.sha1(name.encode()).hexdigest()[:16]}{Path(urllib.parse.urlsplit(url).path).suffix.lower()}"; (OUT/'images'/path).write_bytes(data)
                    meta = info.get('extmetadata', {}); log.write(json.dumps({'file': name, 'path': path, 'page': info['descriptionurl'], 'licence': meta.get('LicenseShortName', {}).get('value'), 'sha256': hashlib.sha256(data).hexdigest()}, ensure_ascii=False)+'\n'); log.flush()
    print(f'{sum(1 for _ in known.open())} of {len(names)} pictures')


def flat(path):
    """A drawing's letters on white: a clear ground reads as black to Vision, and as nothing to the matcher."""
    from PIL import Image
    with Image.open(path) as image:
        if not ('A' in image.getbands() or 'transparency' in image.info): return
        drawn = image.convert('RGBA'); ground = Image.new('RGBA', drawn.size, 'white'); ground.alpha_composite(drawn)
    ground.convert('RGB').save(path, format='PNG')


def boxes():
    from scripts.text_boxes import lines_of
    rows = []
    for picture in map(json.loads, (OUT/'images.jsonl').read_text().splitlines()):
        path = OUT/'images'/picture['path']; flat(path); rows.append({'file': picture['file'], 'path': picture['path'], **(lines_of(path) or {'lines': None})})
    (OUT/'boxes.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
    print(f"{sum(bool(row['lines']) for row in rows)} of {len(rows)} pictures have text lines, {sum(len(row['lines'] or []) for row in rows)} in all")


if __name__ == '__main__': {'list': listing, 'images': images, 'boxes': boxes}[sys.argv[1]]()
