import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_survey import prepare


def row(gesture, meaning='M', reference='SECRET-REFERENCE', score=0.5):
    return {'fiename': '90-1.mp4', 'gest_idx': gesture, 'gt_response': {'reasoning': reference},
            'metrics': {f'{f}_rouge1_f1': score for f in ('gesture_meaning', 'intent', 'reasoning')},
            'pred_response': {'gesture meaning': meaning, 'communicative intent': 'I', 'reasoning': 'R'}}


class PrepareTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        (self.base / 'in').mkdir()
        for name in ('90-1_2_EN.mp4', '90-1_11_HA.mp4'):
            (self.base / 'in' / name).write_bytes(name.encode())

    def run_prepare(self, rows, placeholder=False):
        clips = [{'filename': n, 'transcript': 'T ' + n, 'placeholder_context': placeholder} for n in ('90-1_11_HA.mp4', '90-1_2_EN.mp4')]
        (self.base / 'r.json').write_text(json.dumps(rows))
        (self.base / 't.json').write_text(json.dumps({'clips': clips}))
        return prepare(self.base / 'r.json', self.base / 't.json', self.base / 'in', self.base / 'site')

    def test_repeats_merge_and_references_stay_out(self):
        clips = self.run_prepare([row(11), row(2), row(2, reference='other')])
        self.assertEqual([c['filename'] for c in clips], ['90-1_2_EN.mp4', '90-1_11_HA.mp4'])
        self.assertEqual(clips[0]['transcript'], 'T 90-1_2_EN.mp4')
        self.assertNotIn('SECRET', (self.base / 'site/data/clips.json').read_text())
        self.assertTrue((self.base / 'site/videos/90-1_11_HA.mp4').is_file())

    def test_highest_mean_agreement_comes_first(self):
        # Gesture 2 has the single best score, but gesture 11 has the better average.
        clips = self.run_prepare([row(2, score=0.9), row(2, score=0.1), row(11, score=0.6), row(11, score=0.6)])
        self.assertEqual([(c['title'], c['gesture_index']) for c in clips], [('Clip 01', 11), ('Clip 02', 2)])
        self.assertNotIn('0.6', (self.base / 'site/data/clips.json').read_text())

    def test_id_changes_with_the_prediction(self):
        self.assertNotEqual(self.run_prepare([row(2)])[0]['id'], self.run_prepare([row(2, 'New')])[0]['id'])

    def test_movement_description_is_optional(self):
        self.assertNotIn('gesture_movement', self.run_prepare([row(2)])[0]['prediction'])
        moving = row(2)
        moving['pred_response']['gesture movement description'] = 'Flips one hand.'
        self.assertEqual(self.run_prepare([moving])[0]['prediction']['gesture_movement'], 'Flips one hand.')

    def test_problems_stop_before_writing(self):
        for rows, placeholder in (([row(2), row(2, 'Different')], False), ([row(3)], False), ([row(2, ' ')], False), ([row(2)], True), ([], False)):
            with self.assertRaises(ValueError):
                self.run_prepare(rows, placeholder)
        self.assertFalse((self.base / 'site').exists())


if __name__ == '__main__':
    unittest.main()
