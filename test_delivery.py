"""Online build delivery acceptance tests for the single-store registry."""
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from releases import (Conflict, Damaged, Incomplete, NoSpace, Receiver,
                      Registry, checksum)

PAGE = 4096


class StoreDriver:
    """One exclusive persistent object store, with fault injection."""

    def __init__(self, path):
        self.path = str(path)
        self.unplugged = False
        self.lose_next_write = False
        self.lose_next_drop = False
        self.before_op = None
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS objects (key TEXT PRIMARY KEY, data BLOB)')

    def _open(self):
        if self.unplugged:
            raise OSError('store unplugged')
        return closing(sqlite3.connect(self.path, timeout=3))

    def read(self, key):
        if callable(self.before_op):
            self.before_op(self, 'read', key)
        with self._open() as db:
            row = db.execute('SELECT data FROM objects WHERE key=?', (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return bytes(row[0])

    def put(self, key, data):
        if callable(self.before_op):
            self.before_op(self, 'put', key)
        with self._open() as db, db:
            db.execute('INSERT OR REPLACE INTO objects VALUES (?,?)', (key, data))
        if self.lose_next_write:
            self.lose_next_write = False
            raise TimeoutError('write receipt lost for %s' % key)

    def drop(self, key):
        if callable(self.before_op):
            self.before_op(self, 'drop', key)
        with self._open() as db, db:
            db.execute('DELETE FROM objects WHERE key=?', (key,))
        if self.lose_next_drop:
            self.lose_next_drop = False
            raise TimeoutError('drop receipt lost for %s' % key)

    def occupancy(self):
        with self._open() as db:
            rows = db.execute('SELECT LENGTH(data) FROM objects').fetchall()
        return sum(size for (size,) in rows)

    def keys(self):
        with self._open() as db:
            return {key for (key,) in db.execute('SELECT key FROM objects')}


def page(letter, index):
    # Distinct deterministic 4096-byte pages so content addressing never merges.
    return bytes(((index + 1) * 31 + ord(letter[0]),)) * PAGE


def multi(letter, count):
    return b''.join(page(letter, index) for index in range(count))


def build_world(temp, capacity=7 * PAGE):
    driver = StoreDriver(Path(temp) / 'store.db')
    registry = Registry(Path(temp) / 'registry.db', ('x', 'z'),
                        delivery_store=(capacity, driver))
    x = multi('A', 3)          # pages A, B, C
    z = b'Z'                   # one short page
    return registry, driver, x, z


class DeliveryAcceptanceTests(unittest.TestCase):
    def test_full_delivery_and_retirement_scenario(self):
        with TemporaryDirectory() as temp:
            registry, driver, x, z = build_world(temp)
            r1_bytes = 3 * PAGE + 1
            for platform, data in (('x', x), ('z', z)):
                registry.stage('r1', platform, data)
            registry.activate('r1')
            self.assertEqual(registry.fetch('x').data, x)
            self.assertEqual(driver.occupancy(), r1_bytes)

            manifest1 = registry.begin_delivery()
            manifest2 = registry.begin_delivery()
            self.assertEqual(json.loads(json.dumps(manifest1)), manifest1)
            self.assertEqual(manifest1['revision'], 'r1')
            self.assertEqual(manifest1['platforms']['x']['size'], 3 * PAGE)
            self.assertEqual(manifest1['platforms']['z']['size'], 1)
            self.assertEqual(len(manifest1['platforms']['x']['pages']), 3)
            self.assertEqual(manifest1['platforms']['z']['pages'], [checksum(b'Z')])
            self.assertEqual(manifest1['platforms']['x']['sha256'], checksum(x))

            recv1 = Receiver(Path(temp) / 'recv1.db', manifest1)
            recv2 = Receiver(Path(temp) / 'recv2.db', manifest2)

            # Out-of-order: both receivers take page C first.
            c_page = registry.read_page(manifest1['id'], 'x', 2)
            self.assertEqual(c_page, (manifest1['id'], 'x', 2, page('A', 2)))
            self.assertEqual(recv1.accept(c_page),
                             (manifest1['id'], 'x', 2, checksum(page('A', 2))))
            c2 = registry.read_page(manifest2['id'], 'x', 2)
            self.assertEqual(recv2.accept(c2),
                             (manifest2['id'], 'x', 2, checksum(page('A', 2))))

            # First builder acknowledges A; the second can still fetch A.
            a_page = registry.read_page(manifest1['id'], 'x', 0)
            recv1.accept(a_page)
            registry.ack_page((manifest1['id'], 'x', 0, checksum(page('A', 0))))
            still_a = registry.read_page(manifest2['id'], 'x', 0)
            self.assertEqual(still_a[3], page('A', 0))
            recv2.accept(still_a)

            # Both now only lack B.
            with self.assertRaises(Incomplete):
                recv1.fetch('x')
            with self.assertRaises(Incomplete):
                recv2.fetch('x')

            # Re-driving C never fills the missing B.
            self.assertEqual(recv1.accept(c_page),
                             (manifest1['id'], 'x', 2, checksum(page('A', 2))))
            with self.assertRaises(Incomplete):
                recv1.fetch('x')
            # A damaged B cannot make the receiver deliver.
            bad_b = b'X' * PAGE
            with self.assertRaises(Damaged):
                recv1.accept((manifest1['id'], 'x', 1, bad_b))
            with self.assertRaises(Incomplete):
                recv1.fetch('x')

            # Ack everything except B on both views so retirement keeps just B.
            for manifest, recv in ((manifest1, recv1), (manifest2, recv2)):
                for platform in ('x', 'z'):
                    for index in range(len(manifest['platforms'][platform]['pages'])):
                        if platform == 'x' and index == 1:
                            continue
                        try:
                            delivered = registry.read_page(manifest['id'], platform, index)
                        except Conflict:
                            continue  # already acknowledged earlier in this view
                        receipt = recv.accept(delivered)
                        registry.ack_page(receipt)

            # Activate r2: two full pages distinct from every r1 page.
            r2x = page('R', 0)
            r2z = page('R', 1)
            r2_bytes = 2 * PAGE
            for platform, data in (('x', r2x), ('z', r2z)):
                registry.stage('r2', platform, data)
            registry.activate('r2')
            # Acks only relax delivery reservations; the retained r1 identities
            # still pin every body byte, so nothing is reclaimed before retire.
            self.assertEqual(driver.occupancy(), r1_bytes + r2_bytes)

            # r3 is four pages total (two per platform); it cannot fit yet.
            r3x = multi('T', 2)
            r3z = multi('U', 2)
            r3_bytes = 4 * PAGE
            with self.assertRaises(NoSpace):
                registry.stage('r3', 'x', r3x)
            # NoSpace keeps existing bytes untouched.
            self.assertEqual(registry.fetch('x').revision, 'r2')
            self.assertEqual(driver.occupancy(), r1_bytes + r2_bytes)

            # Retiring the active revision is a Conflict.
            with self.assertRaises(Conflict):
                registry.retire('r2')

            # During retirement, after the first persistent drop but before
            # retire() returns, another connection already sees r2 active.
            observed = {}

            def hook(_driver, op, _key):
                if op == 'drop' and not observed:
                    observed['occupancy'] = _driver.occupancy()
                    other = Registry(Path(temp) / 'registry.db', ('x', 'z'),
                                     delivery_store=(7 * PAGE, _driver))
                    observed['active'] = other.fetch('x').revision

            driver.before_op = hook
            driver.lose_next_drop = True
            with self.assertRaises(TimeoutError):
                registry.retire('r1')
            driver.before_op = None
            self.assertEqual(observed['active'], 'r2')

            # Other modifications are rejected while a retirement is recorded
            # and an open view still references the revision.
            with self.assertRaises(Conflict):
                registry.stage('r1', 'x', x)
            with self.assertRaises(Conflict):
                registry.activate('r1')

            # Reopen and resume the same retirement.
            fresh_driver = StoreDriver(Path(temp) / 'store.db')
            reopened = Registry(Path(temp) / 'registry.db', ('x', 'z'),
                                delivery_store=(7 * PAGE, fresh_driver))
            reopened.retire('r1')  # idempotent continuation
            # Only the unacked B page of r1 remains, alongside r2's two pages.
            self.assertEqual(fresh_driver.occupancy(), PAGE + r2_bytes)

            # Now r3 (four pages) fits exactly and can be staged and activated.
            reopened.stage('r3', 'x', r3x)
            reopened.stage('r3', 'z', r3z)
            reopened.activate('r3')
            self.assertEqual(reopened.fetch('x').data, r3x)
            self.assertEqual(fresh_driver.occupancy(), PAGE + r2_bytes + r3_bytes)

            # Reopened builders each recover B and independently deliver r1.
            builder1 = Receiver(Path(temp) / 'recv1.db', manifest1)
            builder2 = Receiver(Path(temp) / 'recv2.db', manifest2)
            b1 = reopened.read_page(manifest1['id'], 'x', 1)
            b2 = reopened.read_page(manifest2['id'], 'x', 1)
            self.assertEqual(b1[3], page('A', 1))
            self.assertEqual(b2[3], page('A', 1))
            receipt1 = builder1.accept(b1)
            # The first acknowledgement must not make the second's B vanish.
            reopened.ack_page(receipt1)
            self.assertEqual(reopened.read_page(manifest2['id'], 'x', 1)[3],
                             page('A', 1))
            receipt2 = builder2.accept(b2)
            artifact1 = builder1.fetch('x')
            self.assertEqual(artifact1.revision, 'r1')
            self.assertEqual(artifact1.data, x)
            self.assertEqual(builder1.fetch('z').data, b'Z')
            reopened.ack_page(receipt2)
            self.assertEqual(builder2.fetch('x'), artifact1)
            self.assertEqual(builder2.fetch('z').data, b'Z')

            # After the final acks only r2 and r3 bytes remain.
            self.assertEqual(fresh_driver.occupancy(), r2_bytes + r3_bytes)
            self.assertEqual(reopened.fetch('x').data, r3x)

            # Closing the fully acked views frees their reservations and names;
            # closing an already-unknown view is reported as Incomplete.
            reopened.close_delivery(manifest1['id'])
            with self.assertRaises(Incomplete):
                reopened.close_delivery(manifest1['id'])
            reopened.close_delivery(manifest2['id'])
            self.assertEqual(fresh_driver.occupancy(), r2_bytes + r3_bytes)
            # The retired revision name is reusable once no view references it.
            reopened.stage('r1', 'x', b'reused')


class DeliveryProtocolTests(unittest.TestCase):
    def _registry(self, temp, capacity=7 * PAGE):
        driver = StoreDriver(Path(temp) / 'store.db')
        registry = Registry(Path(temp) / 'registry.db', ('x', 'z'),
                            delivery_store=(capacity, driver))
        return registry, driver

    def test_empty_artifact_has_no_pages_and_round_trips(self):
        with TemporaryDirectory() as temp:
            registry, _driver = self._registry(temp)
            registry.stage('r1', 'x', b'')
            registry.stage('r1', 'z', b'Z')
            registry.activate('r1')
            manifest = registry.begin_delivery()
            self.assertEqual(manifest['platforms']['x']['pages'], [])
            receiver = Receiver(Path(temp) / 'recv.db', manifest)
            self.assertEqual(receiver.fetch('x').data, b'')
            self.assertEqual(registry.fetch('x').data, b'')

    def test_ack_conflict_and_close_semantics(self):
        with TemporaryDirectory() as temp:
            registry, driver = self._registry(temp)
            registry.stage('r1', 'x', b'hello')
            registry.stage('r1', 'z', b'Z')
            registry.activate('r1')
            manifest = registry.begin_delivery()
            page0 = registry.read_page(manifest['id'], 'x', 0)
            registry.ack_page((manifest['id'], 'x', 0, checksum(b'hello')))
            with self.assertRaises(Conflict):
                registry.read_page(manifest['id'], 'x', 0)
            # Repeated acknowledgement succeeds.
            registry.ack_page((manifest['id'], 'x', 0, checksum(b'hello')))
            registry.close_delivery(manifest['id'])
            with self.assertRaises(Incomplete):
                registry.read_page(manifest['id'], 'x', 0)
            with self.assertRaises(Incomplete):
                registry.close_delivery(manifest['id'])

    def test_error_mapping(self):
        with TemporaryDirectory() as temp:
            registry, _driver = self._registry(temp)
            with self.assertRaises(Incomplete):
                registry.begin_delivery()
            registry.stage('r1', 'x', b'hello')
            registry.stage('r1', 'z', b'Z')
            registry.activate('r1')
            manifest = registry.begin_delivery()
            with self.assertRaises(ValueError):
                registry.read_page(manifest['id'], 'nope', 0)
            with self.assertRaises(ValueError):
                registry.read_page(manifest['id'], 'x', 99)
            with self.assertRaises(ValueError):
                registry.read_page(manifest['id'], 'x', -1)
            with self.assertRaises(Incomplete):
                registry.read_page('deadbeef', 'x', 0)
            with self.assertRaises(Damaged):
                registry.ack_page((manifest['id'], 'x', 0, '0' * 64))
            with self.assertRaises(ValueError):
                registry.ack_page((manifest['id'], 'x', 0, 'zz'))
            receiver = Receiver(Path(temp) / 'recv.db', manifest)
            with self.assertRaises(Conflict):
                receiver.accept(('other-view', 'x', 0, b'hello'))
            with self.assertRaises(Damaged):
                receiver.accept((manifest['id'], 'x', 0, b'HELLO'))
            with self.assertRaises(ValueError):
                receiver.accept((manifest['id'], 'nope', 0, b'hello'))
            with self.assertRaises(KeyError):
                receiver.fetch('nope')
            with self.assertRaises(Incomplete):
                receiver.fetch('z')

    def test_lost_write_receipt_is_reconciled_on_reopen(self):
        with TemporaryDirectory() as temp:
            driver = StoreDriver(Path(temp) / 'store.db')
            registry = Registry(Path(temp) / 'registry.db', ('x',),
                                delivery_store=(4 * PAGE, driver))
            driver.lose_next_write = True
            with self.assertRaises(TimeoutError):
                registry.stage('r1', 'x', b'hello')
            # The bytes are durable even though the receipt was lost.
            self.assertEqual(driver.occupancy(), len(b'hello'))
            reopened = Registry(Path(temp) / 'registry.db', ('x',),
                                delivery_store=(4 * PAGE,
                                                StoreDriver(Path(temp) / 'store.db')))
            reopened.stage('r1', 'x', b'hello')  # reconciled, no double count
            reopened.stage('r1', 'z' if False else 'x', b'hello')
            reopened.activate('r1')
            self.assertEqual(reopened.fetch('x').data, b'hello')

    def test_capacity_rejects_and_preserves_existing_data(self):
        with TemporaryDirectory() as temp:
            driver = StoreDriver(Path(temp) / 'store.db')
            registry = Registry(Path(temp) / 'registry.db', ('x',),
                                delivery_store=(PAGE, driver))
            registry.stage('r1', 'x', b'a' * PAGE)
            before = driver.occupancy()
            with self.assertRaises(NoSpace):
                registry.stage('r2', 'x', b'b' * PAGE)
            self.assertEqual(driver.occupancy(), before)

    def test_view_cap_is_four(self):
        with TemporaryDirectory() as temp:
            registry, _driver = self._registry(temp)
            registry.stage('r1', 'x', b'hello')
            registry.stage('r1', 'z', b'Z')
            registry.activate('r1')
            for _ in range(4):
                registry.begin_delivery()
            with self.assertRaises(ValueError):
                registry.begin_delivery()

    def test_identity_cap_is_eight_and_platform_limits(self):
        with TemporaryDirectory() as temp:
            driver = StoreDriver(Path(temp) / 'store.db')
            registry = Registry(Path(temp) / 'registry.db', ('x',),
                                delivery_store=(100 * PAGE, driver))
            for index in range(8):
                registry.stage('r%d' % index, 'x', b'v%d' % index)
            with self.assertRaises(ValueError):
                registry.stage('r8', 'x', b'v8')
            with self.assertRaises(ValueError):
                Registry(Path(temp) / 'other.db', tuple('p%d' % i for i in range(7)),
                         delivery_store=(100 * PAGE, driver))

    def test_artifact_limit_is_one_mib(self):
        with TemporaryDirectory() as temp:
            registry, _driver = self._registry(temp)
            with self.assertRaises(ValueError):
                registry.stage('r1', 'x', b'x' * (2 ** 20 + 1))

    def test_retire_unknown_is_incomplete_and_reopen_policy_mismatch(self):
        with TemporaryDirectory() as temp:
            driver = StoreDriver(Path(temp) / 'store.db')
            registry = Registry(Path(temp) / 'registry.db', ('x',),
                                delivery_store=(10 * PAGE, driver))
            with self.assertRaises(Incomplete):
                registry.retire('ghost')
            with self.assertRaises(ValueError):
                Registry(Path(temp) / 'registry.db', ('y',),
                         delivery_store=(10 * PAGE, driver))
            with self.assertRaises(ValueError):
                Registry(Path(temp) / 'registry.db', ('x',),
                         delivery_store=(11 * PAGE, driver))

    def test_interrupted_retirement_blocks_writes_until_resumed(self):
        with TemporaryDirectory() as temp:
            driver = StoreDriver(Path(temp) / 'store.db')
            registry = Registry(Path(temp) / 'registry.db', ('x', 'z'),
                                delivery_store=(6 * PAGE, driver))
            # r1 has two pages; the view below only acks one of them.
            r1x = page('A', 0) + page('B', 1)
            registry.stage('r1', 'x', r1x)
            registry.stage('r1', 'z', b'Z')
            registry.activate('r1')
            manifest = registry.begin_delivery()
            z_page = registry.read_page(manifest['id'], 'z', 0)
            self.assertEqual(z_page[3], b'Z')
            registry.ack_page((manifest['id'], 'z', 0, checksum(b'Z')))
            registry.stage('r2', 'x', page('R', 0))
            registry.stage('r2', 'z', b'Q')
            registry.activate('r2')
            # Retiring r1 must drop its two unreferenced x pages and the z
            # page; the first persistent drop loses its receipt.
            driver.lose_next_drop = True
            with self.assertRaises(TimeoutError):
                registry.retire('r1')
            # Every mutation of the retiring revision conflicts while the job
            # is unfinished; unrelated revision names remain usable.
            with self.assertRaises(Conflict):
                registry.stage('r1', 'x', b'new')
            with self.assertRaises(Conflict):
                registry.activate('r1')
            # Reads of the active revision never wait on storage housekeeping.
            self.assertEqual(registry.fetch('x').data, page('R', 0))
            # Reopen and finish the same retirement.
            fresh = StoreDriver(Path(temp) / 'store.db')
            reopened = Registry(Path(temp) / 'registry.db', ('x', 'z'),
                                delivery_store=(6 * PAGE, fresh))
            reopened.retire('r1')
            # The view still pins its unacked page, so the name stays blocked.
            with self.assertRaises(Conflict):
                reopened.stage('r1', 'x', b'new')
            # Closing the last view frees the retired name.
            reopened.close_delivery(manifest['id'])
            reopened.stage('r1', 'x', b'new')

    def test_repeated_retire_succeeds_and_drops_are_idempotent(self):
        with TemporaryDirectory() as temp:
            driver = StoreDriver(Path(temp) / 'store.db')
            registry = Registry(Path(temp) / 'registry.db', ('x',),
                                delivery_store=(2 * PAGE, driver))
            registry.stage('r1', 'x', page('A', 0))
            registry.activate('r1')
            registry.stage('r2', 'x', page('R', 0))
            registry.activate('r2')
            registry.retire('r1')
            before = driver.occupancy()
            self.assertIsNone(registry.retire('r1'))  # idempotent
            self.assertEqual(driver.occupancy(), before)


if __name__ == '__main__':
    unittest.main()
