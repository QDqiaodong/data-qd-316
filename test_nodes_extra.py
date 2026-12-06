"""Extra node-backed acceptance checks."""
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import test_nodes
from releases import Conflict, Damaged, Incomplete, NoSpace, Registry, checksum


class ExtraTests(unittest.TestCase):
    def test_activate_requires_a_verified_copy_of_every_identity(self):
        with TemporaryDirectory() as temp:
            world = test_nodes.World(temp)
            registry = Registry(Path(temp) / 'r.db', ('x',), nodes=world.spec)
            registry.stage('r2', 'x', b'AAAA', copies=('east', 'west'))
            world.driver('east').corrupt(b'AAAA', b'XXXX')
            world.driver('west').unplugged = True
            with self.assertRaises(Damaged):
                registry.activate('r2')
            with self.assertRaises(Incomplete):
                registry.fetch('x')  # nothing active yet

    def test_pending_write_from_a_lost_receipt_is_reconciled_on_reopen(self):
        with TemporaryDirectory() as temp:
            world = test_nodes.World(temp, {'east': 5, 'west': 9, 'north': 4,
                                            'south': 4, 'spare': 1})
            registry = Registry(Path(temp) / 'r.db', ('x', 'z'), nodes=world.spec)
            registry.stage('r2', 'x', b'AAAA', copies=('east', 'west'))
            registry.stage('r2', 'z', b'Z', copies=('east', 'west'))
            registry.activate('r2')
            registry.stage('old', 'x', b'BBBB', copies=('north', 'south'))
            world.driver('spare').lose_receipt_on_write = True
            with self.assertRaises(TimeoutError):
                registry.drain('east')
            fresh = world.reopen_spec(temp)
            reopened = Registry(Path(temp) / 'r.db', ('x', 'z'), nodes=fresh)
            # The retried drain treats spare's durable byte as real, not new.
            self.assertEqual(reopened.drain('east'), 'east')
            self.assertEqual(fresh['east'][1].occupancy(), 0)
            self.assertEqual(fresh['spare'][1].occupancy(), 1)
            self.assertEqual(reopened.fetch('x').data, b'AAAA')
            self.assertEqual(reopened.fetch('z').data, b'Z')

    def test_discard_during_drain_is_conflict(self):
        with TemporaryDirectory() as temp:
            world = test_nodes.World(temp)
            registry = Registry(Path(temp) / 'r.db', ('x',), nodes=world.spec)
            registry.stage('r2', 'x', b'AAAA', copies=('east', 'west'))
            registry.activate('r2')
            registry.stage('old', 'x', b'BBBB', copies=('north', 'south'))
            with closing(sqlite3.connect(registry.path)) as db, db:
                db.execute('INSERT INTO node_drains VALUES (?,0,0)', ('east',))
            with self.assertRaises(Conflict):
                registry.discard('old')
            with self.assertRaises(Conflict):
                registry.stage('r3', 'x', b'Q')

    def test_identity_cap_is_eight(self):
        with TemporaryDirectory() as temp:
            world = test_nodes.World(temp, {'east': 100, 'west': 100,
                                            'north': 100, 'south': 100,
                                            'spare': 100})
            registry = Registry(Path(temp) / 'r.db', ('x',), nodes=world.spec)
            for index in range(8):
                registry.stage('r%d' % index, 'x', b'v%d' % index)
            with self.assertRaises(ValueError):
                registry.stage('r8', 'x', b'v8')

    def test_replica_query_survives_one_unplugged_copy(self):
        with TemporaryDirectory() as temp:
            world = test_nodes.World(temp)
            registry = Registry(Path(temp) / 'r.db', ('x',), nodes=world.spec)
            registry.stage('r2', 'x', b'AAAA', copies=('east', 'west'))
            registry.activate('r2')
            world.driver('east').unplugged = True
            self.assertEqual(registry.replicas('r2', 'x'), ('east', 'west'))
            self.assertEqual(registry.fetch('x').data, b'AAAA')


if __name__ == '__main__':
    unittest.main()
