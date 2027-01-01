import io
import tempfile
import unittest

from fontTools.ttLib import TTFont

from scripts.system_fonts import browsable, family_of, instances_of, kept, named
from tests.test_open_fonts import build


def old(folder):
    """A font as Apple's oldest files are: a Mac character map alone and no OS/2 table."""
    font = TTFont(build(folder, ['A', 'B'], family='Old')); del font['OS/2']
    font['cmap'].tables = [t for t in font['cmap'].tables if t.platformID != 3]
    return font


class SystemFonts(unittest.TestCase):
    def test_a_face_without_every_basic_latin_letter_is_left(self):
        with tempfile.TemporaryDirectory() as folder: self.assertFalse(kept(TTFont(build(folder, ['A', 'B']))))

    def test_hidden_interface_faces_go_by_their_published_names(self):
        with tempfile.TemporaryDirectory() as folder:
            names = {family: family_of(TTFont(build(folder, ['A', 'B'], family=family))) for family in ('.SF NS', 'System Font', '.LastResort', '.Aqua Kana', 'Helvetica')}
        self.assertEqual(names, {'.SF NS': 'SF Pro', 'System Font': 'SF Pro', '.LastResort': None, '.Aqua Kana': None, 'Helvetica': 'Helvetica'})

    def test_an_old_file_gains_what_browsers_require_and_keeps_its_letters(self):
        with tempfile.TemporaryDirectory() as folder:
            font = old(folder); letters = font.getBestCmap() or {65: 'A', 66: 'B'}
            read = TTFont(io.BytesIO(named(_bytes(font), 'Courier', 'Bold Oblique')))
        self.assertTrue(any(t.platformID == 3 and t.platEncID == 1 for t in read['cmap'].tables)); self.assertEqual(read.getBestCmap(), letters)
        self.assertEqual((read['OS/2'].usWeightClass, read['OS/2'].fsSelection & 0x21), (700, 0x21))
        self.assertEqual((read['name'].getBestFamilyName(), read['name'].getBestSubFamilyName()), ('Courier', 'Bold Oblique'))

    def test_a_whole_file_keeps_its_own_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            font = TTFont(build(folder, ['A', 'B'])); before = font['OS/2'].usWeightClass, len(font['cmap'].tables); browsable(font, 'Bold')
        self.assertEqual((font['OS/2'].usWeightClass, len(font['cmap'].tables)), before)


def _bytes(font):
    stream = io.BytesIO(); font.save(stream); return stream.getvalue()


if __name__ == '__main__': unittest.main()
