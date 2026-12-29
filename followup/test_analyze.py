import unittest
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


class Followup(unittest.TestCase):
    def setUp(self):
        self.assertTrue((HERE / 'outcomes.csv').is_file(), 'missing paired outcomes')
        self.assertTrue((HERE / 'analyze.py').is_file(), 'missing analysis')
        self.analysis = runpy.run_path(str(HERE / 'analyze.py'))
        self.lines = (HERE / 'outcomes.csv').read_text().splitlines()

    def test_missing_duplicate_and_nonbinary(self):
        for lines in (self.lines[:-1], self.lines + self.lines[1:2],
                      self.lines[:-1] + [self.lines[-1][:-1] + '2']):
            with self.assertRaises(ValueError):
                self.analysis['load'](lines)

    def test_changed_control(self):
        row = self.lines.index(next(x for x in self.lines if ',old_online,' in x))
        self.lines[row] = self.lines[row][:-1] + str(1-int(self.lines[row][-1]))
        with self.assertRaisesRegex(ValueError, 'control'):
            self.analysis['load'](self.lines)

    def test_counts_and_paired_intervals(self):
        data = self.analysis['load'](self.lines)
        rows = {(m, g, key): values for m, g, key, *values in self.analysis['report'](data)}
        self.assertEqual(len(rows), 148)
        self.assertEqual(rows['lewm', 10, 'count_online_sfa'][:2], [768, 687])
        self.assertEqual(sum(v[-1] for (_, _, k), v in rows.items()
                             if k == 'online_minus_offline_sfa'), 94)
        for key, expected in [('online_minus_offline_sfa', (16.016, 11.589, 20.573)),
                              ('corrected_minus_old_interaction', (-19.401, -23.698, -15.625))]:
            self.assertEqual(tuple(round(float(v), 3) for v in rows['lewm', 10, key][2:5]), expected)
