"""The pictures of Fonts In Use's own feed, as scripts/watch.mjs saw them, and their text lines by macOS Vision: posters,
covers and sites whose typefaces a person named. Only what the feed gives its readers is fetched, a picture a second.

    node scripts/watch.mjs && python -m scripts.uses     -> .data/photos/uses/uses.jsonl, images/, boxes.jsonl     macOS only
"""
import hashlib, json, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'.data/photos/uses'
AGENT = 'font-recognition-research/1.0'


def uses(rows):
    """One use a page: its picture, its date and every typeface named there, in the order seen."""
    found = {}
    for r in rows:
        if r['channel'] != 'Fonts In Use' or not r.get('image'): continue
        use = found.setdefault(r['where'], {'use': r['where'], 'image': r['image'], 'date': r['date'], 'names': []})
        if r['name'] not in use['names']: use['names'].append(r['name'])
    for use in found.values():
        use['file'] = hashlib.sha1(use['image'].encode()).hexdigest()[:16]+Path(use['image'].split('?')[0]).suffix.lower()
    return list(found.values())


def lines(path): return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def main():
    from scripts.text_boxes import lines_of
    (OUT/'images').mkdir(parents=True, exist_ok=True); boxed = {b['file'] for b in lines(OUT/'boxes.jsonl')}; kept = []
    with (OUT/'boxes.jsonl').open('a') as stream:
        for use in uses(lines(ROOT/'.data/watch/seen.jsonl')):
            path = OUT/'images'/use['file']
            try:
                if not path.exists():
                    time.sleep(1)
                    with urllib.request.urlopen(urllib.request.Request(use['image'], headers={'User-Agent': AGENT}), timeout=60) as response: path.write_bytes(response.read())
                if use['file'] not in boxed: stream.write(json.dumps({'file': use['file'], **lines_of(path)})+'\n'); boxed.add(use['file'])
            except Exception as error: print(f"{use['use']}: {error}", file=sys.stderr); continue
            kept.append(use)
    (OUT/'uses.jsonl').write_text(''.join(json.dumps(use, ensure_ascii=False)+'\n' for use in kept)); print(f'{len(kept)} uses')


if __name__ == '__main__': main()
