import json
from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables.ttProgram import Program
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import previews as P


def font_file(folder, draw, fpgm=None):
    """A TrueType font whose letters a-z, A-Z and 0-9 are the glyph `draw(pen)` makes; `fpgm` a hinting program for FreeType to run."""
    letters = [chr(c) for c in [*range(48, 58), *range(65, 91), *range(97, 123)]]
    builder = FontBuilder(1000, isTTF=True); builder.setupGlyphOrder(['.notdef', 'shape']); builder.setupCharacterMap({ord(c): 'shape' for c in letters})
    pen = TTGlyphPen(None); draw(pen); shape = pen.glyph(); empty = TTGlyphPen(None).glyph()
    builder.setupGlyf({'.notdef': empty, 'shape': shape}); builder.setupHorizontalMetrics({'.notdef': (500, 0), 'shape': (600, 0)})
    builder.setupHorizontalHeader(ascent=800, descent=-200); builder.setupNameTable({'familyName': 'Test', 'styleName': 'Regular'}); builder.setupOS2(); builder.setupPost()
    if fpgm is not None:
        builder.font['fpgm'] = newTable('fpgm'); builder.font['fpgm'].program = Program(); builder.font['fpgm'].program.fromBytecode(fpgm)
    path = Path(folder) / f'{len(list(Path(folder).iterdir()))}.ttf'; builder.save(str(path))
    return str(path)


def square(pen):
    pen.moveTo((100, 0)); pen.lineTo((100, 700)); pen.lineTo((500, 700)); pen.lineTo((500, 0)); pen.closePath()


def stroke(pen):  # out and back along one line: a contour that encloses no area, as a single-line font draws
    pen.moveTo((100, 0)); pen.lineTo((100, 700)); pen.lineTo((100, 0)); pen.closePath()


class PreviewTests(unittest.TestCase):
    def test_a_face_sets_its_family_name_in_capitals_or_its_own_letters_when_it_cannot(self):
        latin = {ord(c) for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'}
        self.assertEqual(P.wording(latin, 'Mr Eaves XL'), 'Mr Eaves XL')
        self.assertEqual(P.wording({ord(c) for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'}, 'Kayak'), 'KAYAK')  # capitals only
        self.assertEqual(P.wording(latin, '花園肉丸'), 'ABCDEFGHIJKLMNOP')  # a name in another script
        self.assertEqual(P.wording({ord(c) for c in 'Rose Knight'}, 'Rose & Knight'), 'KReghinost')  # a sign it lacks: its own letters
        self.assertEqual(P.wording(set(), 'Anything'), '')

    def test_a_captured_face_shows_its_name_line_from_whichever_archive_holds_it_else_a_word_line(self):
        with tempfile.TemporaryDirectory() as folder:
            snapshot, live = Path(folder) / 'snapshot', Path(folder) / 'live'
            line = lambda face, recipe: {'faceId': face, 'recipeId': recipe, 'image': {'path': f'images/{face}-{recipe}.png'}, 'region': {'x': 1, 'y': 2, 'width': 3, 'height': 4}}
            for archive, records in ((snapshot, [line('a', 'words-a-v1'), line('a', 'latin-lower-v1'), line('b', 'words-b-v1'), line('c', 'digits-v1')]), (live, [line('a', 'name-v1')])):
                archive.mkdir(); (archive / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
            found = P.captured([snapshot, live])
            self.assertEqual(found['a'], ('image', str(live / 'images/a-name-v1.png'), (1, 2, 4, 6)))
            self.assertEqual(found['b'][1], str(snapshot / 'images/b-words-b-v1.png'))
            self.assertEqual(found['c'][1], str(snapshot / 'images/c-digits-v1.png'))
            self.assertEqual(P.captured([]), {})

    def test_a_variable_file_with_static_instances_is_sourced_as_its_instances_and_a_file_without_them_as_itself(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root / 'bench').mkdir(); (root / 'store').mkdir()
            inventory = {'store': 'store', 'families': [{'id': 'pp-kyoto', 'family': 'PP Kyoto', 'faces': [{'path': 'pp/Kyoto-VF.ttf', 'weight': 100, 'italic': False}, {'path': 'pp/Kyoto-Extra.ttf', 'weight': 700, 'italic': True}]}]}
            manifest = {'faces': {'pp/Kyoto-VF.ttf': [{'id': 'pp-kyoto/Kyoto-VF@regular', 'path': 'instances/pp-kyoto/Kyoto-VF@regular.ttf', 'weight': 400, 'italic': False},
                                                      {'id': 'pp-kyoto/Kyoto-VF@bold-italic', 'path': 'instances/pp-kyoto/Kyoto-VF@bold-italic.ttf', 'weight': 700, 'italic': True}]}}
            (root / 'bench/open-fonts.json').write_text(json.dumps(inventory)); (root / 'store/instances.json').write_text(json.dumps(manifest))
            with unittest.mock.patch.object(P, 'ROOT', root), unittest.mock.patch.object(P, 'ADOBE', []), unittest.mock.patch.object(P, 'SPECIMENS', []):
                found = P.sources()
                self.assertEqual(found, {'pp-kyoto/Kyoto-VF@regular': ('font', str(root / 'store/instances/pp-kyoto/Kyoto-VF@regular.ttf'), 400, False, 'PP Kyoto'),
                                         'pp-kyoto/Kyoto-VF@bold-italic': ('font', str(root / 'store/instances/pp-kyoto/Kyoto-VF@bold-italic.ttf'), 700, True, 'PP Kyoto'),
                                         'pp-kyoto/Kyoto-Extra': ('font', str(root / 'store/pp/Kyoto-Extra.ttf'), 700, True, 'PP Kyoto')})
                (root / 'store/instances.json').unlink()
                self.assertEqual(sorted(P.sources()), ['pp-kyoto/Kyoto-Extra', 'pp-kyoto/Kyoto-VF'])  # without the manifest, every file is a face at its default

    def test_a_face_freetype_fails_on_is_drawn_by_chromium_and_one_chromium_draws_blank_keeps_both_reasons(self):
        with tempfile.TemporaryDirectory() as folder:
            P.OUT = Path(folder) / 'previews'
            drawn, empty = font_file(folder, square), font_file(folder, lambda pen: None)  # empty: outlines with nothing in them
            (_, size, reason), (_, _, blank) = P.drawn_by_chromium([('drawn', ('font', drawn, 400, False, 'Test'), 'OSError: raster overflow'),
                                                                    ('empty', ('font', empty, 400, False, 'Test'), 'ValueError: draws nothing')])
            self.assertIsNone(reason); self.assertGreater(size, 0); self.assertEqual(Image.open(P.path('drawn')).height, P.HEIGHT)
            self.assertEqual(blank, 'ValueError: draws nothing; Chromium draws nothing either')

    def test_black_ink_is_cut_at_the_middle_and_a_faint_face_keeps_every_mark_clearly_darker_than_white(self):
        black = Image.new('L', (8, 8), 255); black.putpixel((0, 0), 0); black.putpixel((1, 0), 140)
        self.assertEqual(P.cut(black, False), 128)
        grey = Image.new('L', (8, 8), 255); grey.putpixel((0, 0), 200)
        self.assertAlmostEqual(P.cut(grey, True), 200 + 55 * 5 / 6)

    def test_a_picture_keeps_smooth_edges_in_four_greys_and_its_darkest_ink_black_whether_black_or_grey(self):
        with tempfile.TemporaryDirectory() as folder:
            P.OUT = Path(folder)
            for fill in (0, 200):  # black ink, then grey
                image = Image.new('L', (400, 80), 255); ImageDraw.Draw(image).polygon([(20, 70), (200, 10), (380, 70)], fill=fill)  # slopes cross pixels
                source = Path(folder) / f'{fill}.png'; image.save(source)
                face_id, size, reason = P.picture((f'face-{fill}', ('image', str(source), None)))
                self.assertIsNone(reason, fill); picture = Image.open(P.path(face_id)).convert('L')
                self.assertEqual(picture.height, P.HEIGHT); self.assertEqual([v for v, n in enumerate(picture.histogram()) if n], [0, 85, 170, 255], 'four greys')
                self.assertEqual(picture.getpixel((picture.width // 2, P.HEIGHT * 2 // 3)), 0, 'the ink stays ink')

    def test_white_letters_on_a_coloured_band_are_read_as_black_on_white_and_black_ones_left_alone(self):
        band = Image.new('L', (40, 20), 95); band.paste(255, (10, 5, 20, 15)); read = P.on_white(band)
        self.assertEqual((read.getpixel((0, 0)), read.getpixel((12, 8))), (255, 0))
        plain = Image.new('L', (40, 20), 255); plain.paste(0, (10, 5, 20, 15)); self.assertIs(P.on_white(plain), plain)

    def test_a_face_that_encloses_no_area_says_so_and_a_filled_one_is_not_faint(self):
        with tempfile.TemporaryDirectory() as folder:
            canvas, faint = P.line(font_file(folder, square), 400, False, 'Test')
            self.assertFalse(faint); self.assertEqual(canvas.getextrema()[0], 0)
            with self.assertRaisesRegex(ValueError, 'enclose no area'): P.line(font_file(folder, stroke), 400, False, 'Test')

    def test_a_hinting_program_freetype_cannot_run_is_dropped_and_the_face_still_renders(self):
        with tempfile.TemporaryDirectory() as folder:
            broken = font_file(folder, square, fpgm=b'\x91')  # 0x91 is no TrueType instruction, as in Ume P Gothic S4
            with self.assertRaisesRegex(OSError, 'invalid opcode'): P.setting(broken, 'Quiet', 400, False, 96)
            canvas, faint = P.line(broken, 400, False, 'Test')
            self.assertFalse(faint); self.assertEqual(canvas.getextrema()[0], 0)
            self.assertNotIn('fpgm', TTFont(P.unhinted(broken)))


if __name__ == '__main__':
    unittest.main()
