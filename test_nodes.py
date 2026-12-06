"""Node-backed replica scenarios: staging, reads, drain and discard."""
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from releases import (Conflict, Damaged, Incomplete, NoSpace, Registry,
                      checksum)


class DiskDriver:
    """A persistent object store in its own SQLite file."""

    def __init__(self, path):
        self.path = str(path)
        self.unplugged = False
        self.lose_receipt_on_write = False
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS objects (key TEXT PRIMARY KEY, data BLOB)')

    def _open(self):
        if self.unplugged:
            raise OSError('node unplugged')
        return closing(sqlite3.connect(self.path, timeout=3))

    def read(self, key):
        with self._open() as db:
            row = db.execute('SELECT data FROM objects WHERE key=?', (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return bytes(row[0])

    def put(self, key, data):
        with self._open() as db, db:
            db.execute('INSERT OR REPLACE INTO objects VALUES (?,?)', (key, data))
        if self.lose_receipt_on_write:
            self.lose_receipt_on_write = False
            raise TimeoutError('write receipt lost for %s' % key)

    def drop(self, key):
        if self.unplugged:
            raise OSError('node unplugged')
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('DELETE FROM objects WHERE key=?', (key,))

    def occupancy(self):
        with self._open() as db:
            rows = db.execute('SELECT LENGTH(data) FROM objects').fetchall()
        return sum(size for (size,) in rows)

    def stored(self):
        with self._open() as db:
            return {key: bytes(data) for key, data in
                    db.execute('SELECT key,data FROM objects').fetchall()}

    def corrupt(self, expected, replacement):
        with closing(sqlite3.connect(self.path)) as db, db:
            keys = [key for (key,) in db.execute(
                'SELECT key FROM objects WHERE data=?', (expected,))]
            for key in keys:
                db.execute('UPDATE objects SET data=? WHERE key=?', (replacement, key))


DEFAULT_CAPACITIES = {'east': 5, 'west': 9, 'north': 4, 'south': 4, 'spare': 1}


class World:
    def __init__(self, temp, capacities=None):
        capacities = dict(DEFAULT_CAPACITIES, **(capacities or {}))
        self.drivers = {name: DiskDriver(Path(temp) / ('node-%s.db' % name))
                        for name in capacities}
        self.spec = {name: (capacities[name], self.drivers[name])
                     for name in capacities}

    def driver(self, name):
        return self.drivers[name]

    def occupancy(self, name):
        return self.drivers[name].occupancy()

    def total(self):
        return sum(driver.occupancy() for driver in self.drivers.values())

    def reopen_spec(self, temp):
        return {name: (capacity, DiskDriver(Path(temp) / ('node-%s.db' % name)))
                for name, (capacity, _old) in self.spec.items()}


def scenario(temp, old_bytes=b'AAAA', capacities=None):
    world = World(temp, capacities)
    registry = Registry(Path(temp) / 'registry.db', ('x', 'z'), nodes=world.spec)
    registry.stage('r2', 'x', b'AAAA', copies=('east', 'west'))
    registry.stage('r2', 'z', b'Z', copies=('east', 'west'))
    registry.activate('r2')
    registry.stage('old', 'x', old_bytes, copies=('north', 'south'))
    return registry, world


def bare_scenario(temp, capacities=None):
    world = World(temp, capacities)
    registry = Registry(Path(temp) / 'registry.db', ('x', 'z'), nodes=world.spec)
    registry.stage('r2', 'x', b'AAAA', copies=('east', 'west'))
    registry.stage('r2', 'z', b'Z', copies=('east', 'west'))
    registry.activate('r2')
    return registry, world


class NodeStagingTests(unittest.TestCase):
    def test_stage_writes_two_verified_copies_and_reports_promises(self):
        with TemporaryDirectory() as temp:
            registry, world = scenario(temp)
            self.assertEqual(registry.replicas('r2', 'x'), ('east', 'west'))
            self.assertEqual(world.occupancy('east'), 5)
            self.assertEqual(world.occupancy('west'), 5)
            self.assertEqual(registry.fetch('x').data, b'AAAA')
            self.assertEqual(registry.stage('r2', 'x', b'AAAA'), checksum(b'AAAA'))
            with self.assertRaises(ValueError):
                registry.stage('r2', 'x', b'BBBB')
            with self.assertRaises(Incomplete):
                registry.replicas('r3', 'x')

    def test_identical_identities_share_a_nodes_bytes(self):
        with TemporaryDirectory() as temp:
            world = World(temp)
            registry = Registry(Path(temp) / 'registry.db', ('x',), nodes=world.spec)
            self.assertEqual(registry.stage('a', 'x', b'AAAA', copies=('east', 'west')),
                             checksum(b'AAAA'))
            self.assertEqual(registry.stage('b', 'x', b'AAAA', copies=('east', 'west')),
                             checksum(b'AAAA'))
            self.assertEqual(world.occupancy('east'), 4)
            self.assertEqual(world.occupancy('west'), 4)
            self.assertEqual(registry.replicas('a', 'x'), ('east', 'west'))
            self.assertEqual(registry.replicas('b', 'x'), ('east', 'west'))

    def test_explicit_copies_validate_inputs(self):
        with TemporaryDirectory() as temp:
            world = World(temp)
            registry = Registry(Path(temp) / 'registry.db', ('x',), nodes=world.spec)
            with self.assertRaises(ValueError):
                registry.stage('a', 'x', b'AA', copies=('east',))
            with self.assertRaises(ValueError):
                registry.stage('a', 'x', b'AA', copies=('east', 'east'))
            with self.assertRaises(ValueError):
                registry.stage('a', 'x', object())
            with self.assertRaises(ValueError):
                registry.stage('', 'x', b'AA')
            with self.assertRaises(ValueError):
                registry.stage('a', 'y', b'AA')

    def test_empty_artifact_stage_is_legal(self):
        with TemporaryDirectory() as temp:
            world = World(temp)
            registry = Registry(Path(temp) / 'registry.db', ('x',), nodes=world.spec)
            self.assertEqual(registry.stage('a', 'x', b''), checksum(b''))
            replicas = registry.replicas('a', 'x')
            self.assertEqual(len(replicas), 2)


class NodeReadTests(unittest.TestCase):
    def test_fetch_falls_back_to_the_other_replica(self):
        with TemporaryDirectory() as temp:
            registry, world = scenario(temp)
            world.driver('east').unplugged = True
            self.assertEqual(registry.fetch('x').data, b'AAAA')
            self.assertEqual(registry.fetch('z').data, b'Z')
            self.assertEqual(registry.fetch('x').digest, checksum(b'AAAA'))
            world.driver('east').unplugged = False
            world.driver('west').unplugged = True
            self.assertEqual(registry.fetch('x').data, b'AAAA')

    def test_two_damaged_copies_are_damaged_and_two_missing_incomplete(self):
        with TemporaryDirectory() as temp:
            registry, world = scenario(temp)
            world.driver('east').corrupt(b'AAAA', b'XXXX')
            world.driver('west').corrupt(b'AAAA', b'XXXX')
            with self.assertRaises(Damaged):
                registry.fetch('x')
            with closing(sqlite3.connect(registry.path)) as db, db:
                db.execute('DELETE FROM node_copies WHERE platform=?', ('x',))
            with self.assertRaises(Incomplete):
                registry.fetch('x')

    def test_discarded_identity_is_incomplete(self):
        with TemporaryDirectory() as temp:
            registry, world = scenario(temp)
            registry.discard('old')
            with self.assertRaises(Incomplete):
                registry.replicas('old', 'x')


class NodeDrainTests(unittest.TestCase):
    def _assert_volumes(self, world, expected):
        for name, size in expected.items():
            self.assertEqual(world.occupancy(name), size, name)

    def test_drain_east_frees_it_and_keeps_two_verified_copies(self):
        with TemporaryDirectory() as temp:
            registry, world = scenario(temp)
            self.assertEqual(registry.drain('east'), 'east')
            self.assertEqual(world.occupancy('east'), 0)
            self.assertEqual(registry.fetch('x').data, b'AAAA')
            self.assertEqual(registry.fetch('z').data, b'Z')
            for identity in [('r2', 'x'), ('r2', 'z'), ('old', 'x')]:
                replicas = registry.replicas(*identity)
                self.assertEqual(len(replicas), 2)
                self.assertEqual(len(set(replicas)), 2)
                self.assertNotIn('east', replicas)
            self.assertEqual(world.occupancy('west'), 5)
            self.assertEqual(world.occupancy('spare'), 1)
            self.assertEqual(registry.drain('east'), 'east')
            with self.assertRaises(Conflict):
                registry.stage('r3', 'x', b'QQ', copies=('east', 'west'))

    def test_drain_relocates_one_old_copy_so_r2_x_fits(self):
        with TemporaryDirectory() as temp:
            registry, world = scenario(temp, old_bytes=b'BBBB')
            self.assertEqual(registry.drain('east'), 'east')
            self.assertEqual(world.occupancy('east'), 0)
            self.assertEqual(len(registry.replicas('old', 'x')), 2)
            self.assertEqual(world.total(), 18)
            self.assertEqual(registry.fetch('x').data, b'AAAA')
            self.assertEqual(registry.fetch('z').data, b'Z')

    def test_no_solution_reports_nospace_and_preserves_state(self):
        with TemporaryDirectory() as temp:
            registry, world = scenario(temp, old_bytes=b'BBBB',
                                       capacities={'west': 8})
            before = {name: world.occupancy(name) for name in world.drivers}
            with self.assertRaises(NoSpace):
                registry.drain('east')
            self.assertEqual({name: world.occupancy(name) for name in world.drivers},
                             before)
            self.assertEqual(registry.replicas('r2', 'x'), ('east', 'west'))
            self.assertEqual(registry.replicas('old', 'x'), ('north', 'south'))
            self.assertEqual(registry.fetch('x').data, b'AAAA')

    def test_lost_spare_receipt_stays_readable_and_resumes(self):
        with TemporaryDirectory() as temp:
            registry, world = scenario(temp, old_bytes=b'BBBB')
            before = registry.fetch('x')
            world.driver('spare').lose_receipt_on_write = True
            with self.assertRaises(TimeoutError):
                registry.drain('east')
            self.assertGreater(world.occupancy('spare'), 0)
            self.assertEqual(registry.fetch('x'), before)
            self.assertEqual(registry.fetch('z').data, b'Z')
            world.driver('east').unplugged = True
            self.assertEqual(registry.fetch('x'), before)
            world.driver('east').unplugged = False
            fresh = world.reopen_spec(temp)
            reopened = Registry(Path(temp) / 'registry.db', ('x', 'z'), nodes=fresh)
            self.assertEqual(reopened.drain('east'), 'east')
            self.assertEqual(fresh['east'][1].occupancy(), 0)
            for identity in [('r2', 'x'), ('r2', 'z'), ('old', 'x')]:
                replicas = reopened.replicas(*identity)
                self.assertEqual(len(replicas), 2)
                self.assertNotIn('east', replicas)
            self.assertEqual(reopened.fetch('x'), before)
            self.assertEqual(reopened.fetch('z').data, b'Z')

    def test_unplugged_east_and_closed_west_still_serve_r2(self):
        with TemporaryDirectory() as temp:
            registry, world = bare_scenario(temp)
            registry.drain('east')
            world.driver('east').unplugged = True
            world.driver('west').unplugged = True
            self.assertEqual(registry.fetch('x').digest, checksum(b'AAAA'))
            self.assertEqual(registry.fetch('x').data, b'AAAA')
            self.assertEqual(registry.fetch('z').data, b'Z')
            reopened = Registry(Path(temp) / 'registry.db', ('x', 'z'), nodes=world.spec)
            self.assertEqual(reopened.fetch('x').data, b'AAAA')
            self.assertEqual(reopened.fetch('z').data, b'Z')

    def test_discard_releases_unreferenced_bytes(self):
        with TemporaryDirectory() as temp:
            registry, world = scenario(temp, old_bytes=b'BBBB')
            registry.drain('east')
            self.assertEqual(world.total(), 18)
            with self.assertRaises(Conflict):
                registry.discard('r2')
            registry.discard('old')
            self.assertEqual(world.total(), 10)
            with self.assertRaises(Incomplete):
                registry.replicas('old', 'x')
            self.assertEqual(registry.discard('old'), None)

    def test_drain_rejects_unknown_node(self):
        with TemporaryDirectory() as temp:
            registry, _world = scenario(temp)
            with self.assertRaises(ValueError):
                registry.drain('nowhere')

    def test_exited_node_rejects_new_explicit_stage(self):
        with TemporaryDirectory() as temp:
            registry, _world = scenario(temp)
            registry.drain('east')
            with self.assertRaises(Conflict):
                registry.stage('r3', 'x', b'QQ', copies=('east', 'west'))
            with self.assertRaises(Conflict):
                registry.stage('r3', 'x', b'QQ', copies=('east', 'north'))

    def test_reopened_registry_requires_same_nodes(self):
        with TemporaryDirectory() as temp:
            _registry, world = scenario(temp)
            fewer = {name: value for name, value in world.spec.items()
                     if name != 'spare'}
            with self.assertRaises(ValueError):
                Registry(Path(temp) / 'registry.db', ('x', 'z'), nodes=fewer)
            bigger = dict(world.spec)
            bigger['east'] = (6, bigger['east'][1])
            with self.assertRaises(ValueError):
                Registry(Path(temp) / 'registry.db', ('x', 'z'), nodes=bigger)


if __name__ == '__main__':
    unittest.main()
