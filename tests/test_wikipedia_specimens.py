import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.wikipedia_specimens import flat, infobox, specimen


class WikipediaSpecimensTests(unittest.TestCase):
    def test_an_article_names_its_font_and_its_pictures(self):
        text = "'''Syntax''' is…\n{{Infobox font\n| name = Syntax\n| image = SyntaxAIB.svg\n| style = [[Sans-serif]]\n| date = {{start date|1969}}\n}}\nText [[File:Other.png]]"
        self.assertEqual(specimen('Syntax (typeface)', text), {'article': 'Syntax (typeface)', 'font': 'Syntax', 'title': 'Syntax', 'files': ['SyntaxAIB.svg']})
        self.assertTrue(infobox(text).endswith('}}\n}}'))  # the template inside is part of it

    def test_links_notes_and_disambiguation_come_off_the_name(self):
        text = "{{Infobox typeface\n|name=[[Berling (typeface)|Berling Antikva]]<ref>x</ref>\n|image=[[File:Berling sample.png|250px]]\n|sample=File:Berling sample.png}}"
        self.assertEqual(specimen('Berling (typeface)', text), {'article': 'Berling (typeface)', 'font': 'Berling Antikva', 'title': 'Berling', 'files': ['Berling sample.png']})
        self.assertEqual(specimen('Folio (typeface)', '{{Infobox font\n| image = FolioSP01.png\n}}')['font'], 'Folio')  # an unnamed box takes the article's
        self.assertEqual(specimen('Nirmala UI', '{{Infobox font|name = Nirmala UI|image = N.svg}}')['files'], ['N.svg'])

    def test_an_article_without_a_box_is_left_and_one_without_a_picture_kept(self):
        self.assertIsNone(specimen('Serif', 'No box here')); self.assertIsNone(specimen('Broken', '{{Infobox font| name = Never closed'))
        self.assertEqual(specimen('Glypha', '{{Infobox font\n| name = Glypha\n}}')['files'], [])

    def test_a_drawing_on_a_clear_ground_is_set_on_white(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'a.png'; image = Image.new('RGBA', (4, 2), (0, 0, 0, 0)); image.putpixel((1, 1), (0, 0, 0, 255)); image.save(path)
            flat(path)
            with Image.open(path) as shown: self.assertEqual((shown.mode, shown.getpixel((0, 0)), shown.getpixel((1, 1))), ('RGB', (255, 255, 255), (0, 0, 0)))


if __name__ == '__main__': unittest.main()
