import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from demo import PLATFORMS, exercise
from releases import Damaged, Registry


class RegistryTests(unittest.TestCase):
    def test_requires_complete_matrix_to_switch_active_revision(self):
        with TemporaryDirectory() as temp:
            self.assertEqual(exercise(Path(temp) / 'registry.db'), (('r2', b'amd64-v2'), ('r2', b'arm64-v2')))

    def test_corruption_is_detected_at_activation_and_read(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'registry.db'
            exercise(path)
            registry = Registry(path, PLATFORMS)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('UPDATE candidates SET data=? WHERE revision=? AND platform=?', (b'wrong', 'r2', PLATFORMS[1]))
            with self.assertRaises(Damaged):
                registry.fetch(PLATFORMS[1])
            with self.assertRaises(Damaged):
                registry.activate('r2')
            self.assertEqual(registry.fetch(PLATFORMS[0]).data, b'amd64-v2')
