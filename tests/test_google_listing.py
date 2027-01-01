import json
import unittest

from scripts.google_listing import CATALOG, COMMIT, LISTING, label, query, served_styles, style_name

METADATA = """name: "Poppins"
fonts {
  name: "Poppins"
  style: "normal"
  weight: 200
  filename: "Poppins-ExtraLight.ttf"
}
fonts {
  name: "Poppins"
  style: "italic"
  weight: 100
  filename: "Poppins-ThinItalic.ttf"
}
"""


def face(face_id, weight, style='normal', family='poppins', **rest):
    return {'id': face_id, 'familyId': family, 'family': family.title(), 'styleName': 'x', 'weight': weight, 'style': style, **rest}


class Labels(unittest.TestCase):
    families = {'poppins': {'folder': 'ofl/poppins'}, 'gone': {'folder': 'ofl/gone'}}
    styles = {'poppins': served_styles(METADATA), 'gone': {}}

    def test_metadata_gives_each_file_its_served_weight_and_slope(self):
        self.assertEqual(self.styles['poppins'], {'Poppins-ExtraLight.ttf': (200, False), 'Poppins-ThinItalic.ttf': (100, True)})

    def test_a_static_file_takes_the_weight_google_serves_it_at_and_a_variable_one_keeps_its_axis(self):
        files = {'a': ('Poppins-ExtraLight.ttf', False), 'b': ('Poppins-ThinItalic.ttf', False), 'c': ('Poppins[wght].ttf', True), 'd': ('Poppins-Left-Out.ttf', False)}
        out = label([face('a', 275), face('b', 250), face('c', 300), face('d', 250, 'italic')], self.families, self.styles, files, set())
        self.assertEqual([(f['styleName'], f['weight'], f['style']) for f in out],
                         [('ExtraLight', 200, 'normal'), ('Thin Italic', 100, 'italic'), ('Light', 300, 'normal'), ('Thin Italic', 100, 'italic')])

    def test_a_delisted_family_stays_marked_and_linked_to_its_files_and_loses_the_mark_once_listed_again(self):
        entries, files = [face('g', 400, family='gone', twins=['poppins'])], {'g': ('Gone.ttf', False)}
        marked = label(entries, self.families, self.styles, files, {'gone'})
        self.assertEqual(marked[0]['sourceUrl'], f'https://github.com/google/fonts/tree/{COMMIT}/ofl/gone')
        self.assertTrue(marked[0]['delisted']); self.assertEqual(marked[0]['twins'], ['poppins'])
        self.assertEqual(label(marked, self.families, self.styles, files, set()), [{**entries[0], 'styleName': 'Regular'}])

    def test_a_family_newer_than_the_pinned_revision_keeps_the_label_it_was_indexed_with(self):
        new = face('google-fonts-xmind/x', 250, family='google-fonts-xmind', sourceUrl='https://fonts.google.com/specimen/Xmind')
        self.assertEqual(label([new], self.families, self.styles, {}, set()), [new])

    def test_the_face_is_asked_for_as_the_page_asks(self):
        self.assertTrue(query(face('a', 200)).endswith('=Poppins:wght@200'))
        self.assertTrue(query(face('a', 400, 'italic')).endswith('=Poppins:ital,wght@1,400'))
        self.assertTrue(query(face('a', 400)).endswith('=Poppins'))

    def test_style_names_name_the_slope(self):
        self.assertEqual([style_name(400, True), style_name(275, False), style_name(950, True)], ['Italic', 'Light', 'Black Italic'])


class ShippedCatalog(unittest.TestCase):
    """The listing is a dated reading (bench/google-listing.json), so the catalog is held to it, never to Google live."""
    @classmethod
    def setUpClass(cls): cls.faces = json.loads(CATALOG.read_text())['faces']; cls.listing = json.loads(LISTING.read_text())

    def test_every_delisted_family_is_still_searched_and_marked(self):
        self.assertEqual({f['familyId'] for f in self.faces if f.get('delisted')}, set(self.listing['delisted']))
        self.assertEqual([f['id'] for f in self.faces if f.get('delisted') and not f['sourceUrl'].startswith('https://github.com/google/fonts/tree/')], [])

    def test_no_face_carries_an_old_files_250_or_275(self):
        self.assertEqual([f['id'] for f in self.faces if f['weight'] % 100], [])

    def test_the_unserved_faces_are_the_catalogs(self):
        self.assertEqual(set(self.listing['unserved']) - {f['id'] for f in self.faces}, set())


if __name__ == '__main__': unittest.main()
