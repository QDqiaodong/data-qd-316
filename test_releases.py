import itertools
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from demo import PLATFORMS, exercise
from releases import (Damaged, Incomplete, NoRoute, Conflict, Registry,
                      checksum, DATA_PIECES, PARITY_PIECES, TOTAL_PIECES,
                      MANIFEST_LIMIT, ARTIFACT_LIMIT)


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

    def test_new_error_types_are_exported(self):
        self.assertTrue(issubclass(NoRoute, Exception))
        self.assertTrue(issubclass(Conflict, Exception))


# --------------------------------------------------------------------------- #
# Real, persistent deployer used by the upgrade plan/run regression scenarios.
# State lives in SQLite so reopening (a new driver + registry instance) sees
# everything a previous process committed; other writers may mutate it
# concurrently to prove apply-time drift is rejected.
# --------------------------------------------------------------------------- #
class DeploymentDriver:
    def __init__(self, path, platforms, initial):
        self.path = str(path)
        self.platforms = tuple(platforms)
        self.initial = dict(initial)
        self.lose_receipt_for = None
        self.before_apply_hook = None
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS deployed '
                       '(platform TEXT PRIMARY KEY, version TEXT, marker TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS journal (tag TEXT PRIMARY KEY, platform TEXT, target TEXT)')
            for platform in self.platforms:
                version, marker = self.initial[platform]
                db.execute('INSERT OR IGNORE INTO deployed VALUES (?,?,?)', (platform, version, marker))

    def read(self):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute('SELECT platform,version,marker FROM deployed').fetchall()
        return {platform: (version, marker) for platform, version, marker in rows}

    def apply(self, expected_snapshot, platform, artifact, tag):
        if callable(self.before_apply_hook):
            self.before_apply_hook(self)
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute('SELECT platform,version,marker FROM deployed').fetchall()
            live = {name: (version, marker) for name, version, marker in rows}
            # Atomic compare of the full matrix: every other platform must
            # already equal the expected post-hop snapshot, and this platform
            # must still hold its expected prior value before we touch it.
            expected_prior = dict(expected_snapshot)
            expected_prior[platform] = live[platform]
            if live != expected_prior:
                raise Conflict('snapshot drifted before apply of %s' % platform)
            db.execute('UPDATE deployed SET version=?, marker=? WHERE platform=?',
                       (artifact.revision, tag, platform))
            db.execute('INSERT INTO journal VALUES (?,?,?)', (tag, platform, artifact.revision))
        # A committed apply whose receipt is lost: raise TimeoutError exactly
        # as a remote deployer would, after the data is durable.
        if self.lose_receipt_for == tag:
            self.lose_receipt_for = None
            raise TimeoutError('receipt lost for %s' % tag)

    def journal(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute('SELECT tag,platform,target FROM journal ORDER BY tag').fetchall()

    def set_marker(self, platform, marker):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('UPDATE deployed SET marker=? WHERE platform=?', (marker, platform))

    def set_version(self, platform, version):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('UPDATE deployed SET version=? WHERE platform=?', (version, platform))


A, B = 'a', 'b'
UP_PLATFORMS = (A, B)
START = {A: ('a0', ''), B: ('b0', '')}


def build_upgrade_registry(path):
    registry = Registry(path, UP_PLATFORMS)
    payload = {
        # m is deliberately cheap; n carries many more bytes.
        A: {'a0': b'a0', 'm': b'm' * 10, 'n': b'n' * 1000, 'a2': b'a2' * 100},
        B: {'b0': b'b0', 'b2': b'b2' * 100},
    }
    for platform, variants in payload.items():
        for version, data in variants.items():
            registry.stage(version, platform, data)
    return registry


def upgrade_inputs():
    edges = {
        # a0 may branch to the cheap m or the expensive n; both reach a2.
        A: [('a0', 'm'), ('a0', 'n'), ('m', 'a2'), ('n', 'a2')],
        B: [('b0', 'b2')],
    }
    bans = {
        ((A, 'a0'), (B, 'b2')),
        ((A, 'm'), (B, 'b2')),
        ((A, 'a2'), (B, 'b0')),
    }
    goal = {A: 'a2', B: 'b2'}
    return edges, bans, goal


def open_world(temp):
    db_path = Path(temp) / 'registry.db'
    driver_path = Path(temp) / 'driver.db'
    registry = build_upgrade_registry(db_path)
    driver = DeploymentDriver(driver_path, UP_PLATFORMS, START)
    return registry, driver, db_path, driver_path


class UpgradePlanningTests(unittest.TestCase):
    def test_cheap_m_branch_is_unroutable_and_n_branch_is_chosen(self):
        with TemporaryDirectory() as temp:
            registry, driver, _, _ = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            plan = registry.plan(edges, bans, goal, driver)
            self.assertEqual([(hop['platform'], hop['target']) for hop in plan['hops']],
                             [(A, 'n'), (B, 'b2'), (A, 'a2')])
            self.assertEqual(plan['snapshot'], {A: ['a0', ''], B: ['b0', '']})
            self.assertEqual(plan['goal'], goal)
            # The plan is JSON round-trippable and carries unique id/tag data.
            self.assertEqual(json.loads(json.dumps(plan)), plan)
            tags = [hop['tag'] for hop in plan['hops']]
            self.assertEqual(tags, [plan['id'] + ':0', plan['id'] + ':1', plan['id'] + ':2'])
            self.assertEqual(len(set(tags)), 3)
            for hop in plan['hops']:
                self.assertEqual(set(hop), {'step', 'platform', 'target', 'digest', 'bytes', 'tag'})

    def test_missing_or_corrupt_target_edges_are_not_walkable(self):
        with TemporaryDirectory() as temp:
            registry, driver, db_path, _ = open_world(temp)
            edges, bans, goal = upgrade_inputs()

            with closing(sqlite3.connect(db_path)) as db, db:
                db.execute('DELETE FROM candidates WHERE revision=? AND platform=?', ('n', A))
            with self.assertRaises(NoRoute):
                registry.plan(edges, bans, goal, driver)

            registry.stage('n', A, b'n' * 1000)
            with closing(sqlite3.connect(db_path)) as db, db:
                db.execute('UPDATE candidates SET data=? WHERE revision=? AND platform=?',
                           (b'corrupt', 'n', A))
            with self.assertRaises(NoRoute):
                registry.plan(edges, bans, goal, driver)

    def test_ban_makes_goal_or_start_unroutable(self):
        with TemporaryDirectory() as temp:
            registry, driver, _, _ = open_world(temp)
            edges, _, goal = upgrade_inputs()
            with self.assertRaises(NoRoute):  # goal itself banned
                registry.plan(edges, {((A, 'a2'), (B, 'b2'))}, goal, driver)
            with self.assertRaises(NoRoute):  # start itself banned
                registry.plan(edges, {((A, 'a0'), (B, 'b0'))}, goal, driver)

    def test_invalid_inputs_raise_value_error(self):
        with TemporaryDirectory() as temp:
            registry, driver, _, _ = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            with self.assertRaises(ValueError):  # goal missing a platform
                registry.plan(edges, bans, {A: 'a2'}, driver)
            with self.assertRaises(ValueError):  # cyclic edge graph
                bad_edges = {A: [('a0', 'n'), ('n', 'a0')], B: edges[B]}
                registry.plan(bad_edges, bans, goal, driver)
            with self.assertRaises(ValueError):  # same-platform ban
                registry.plan(edges, bans | {((A, 'a0'), (A, 'n'))}, goal, driver)
            with self.assertRaises(ValueError):  # self loop
                bad_edges = {A: edges[A] + [('a0', 'a0')], B: edges[B]}
                registry.plan(bad_edges, bans, goal, driver)
            with self.assertRaises(ValueError):  # malformed snapshot entry
                class BadDriver:
                    def read(self):
                        return {A: ('a0',), B: ('b0', '')}
                registry.plan(edges, bans, goal, BadDriver())

    def test_tie_breaks_on_bytes_then_hops_then_sequence(self):
        with TemporaryDirectory() as temp:
            registry = Registry(Path(temp) / 'registry.db', ('x', 'y'))
            registry.stage('x1', 'x', b'x' * 10)
            registry.stage('y1', 'y', b'y' * 10)
            driver = DeploymentDriver(Path(temp) / 'driver.db', ('x', 'y'),
                                      {'x': ('x0', ''), 'y': ('y0', '')})
            edges = {'x': [('x0', 'x1')], 'y': [('y0', 'y1')]}
            plan = registry.plan(edges, set(), {'x': 'x1', 'y': 'y1'}, driver)
            self.assertEqual([hop['platform'] for hop in plan['hops']], ['x', 'y'])

    def test_version_limit_includes_snapshot_and_goal(self):
        with TemporaryDirectory() as temp:
            registry = Registry(Path(temp) / 'registry.db', ('z',))
            # v0 (snapshot) through v6 = seven versions, over the six cap.
            for i in range(7):
                registry.stage('v%d' % i, 'z', b'v')
            driver = DeploymentDriver(Path(temp) / 'driver.db', ('z',), {'z': ('v0', '')})
            chain = [('v%d' % i, 'v%d' % (i + 1)) for i in range(6)]
            with self.assertRaises(ValueError):
                registry.plan({'z': chain}, set(), {'z': 'v6'}, driver)
            # Dropping the final edge stays within six versions and plans fine.
            plan = registry.plan({'z': chain[:5]}, set(), {'z': 'v5'}, driver)
            self.assertEqual([hop['target'] for hop in plan['hops']],
                             ['v1', 'v2', 'v3', 'v4', 'v5'])

    def test_zero_hop_plan_when_snapshot_already_at_goal(self):
        with TemporaryDirectory() as temp:
            registry = Registry(Path(temp) / 'registry.db', ('x',))
            driver = DeploymentDriver(Path(temp) / 'driver.db', ('x',), {'x': ('x1', 'mk')})
            plan = registry.plan({'x': []}, set(), {'x': 'x1'}, driver)
            self.assertEqual(plan['hops'], [])
            self.assertEqual(registry.run(plan, driver), {'x': ['x1', 'mk']})


class UpgradeRunTests(unittest.TestCase):
    def test_lost_receipt_resume_then_damage_then_full_success(self):
        with TemporaryDirectory() as temp:
            registry, driver, db_path, driver_path = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            plan = registry.plan(edges, bans, goal, driver)
            n_tag = plan['hops'][0]['tag']
            b_tag = plan['hops'][1]['tag']
            a_tag = plan['hops'][2]['tag']

            # The independent deployer commits n but loses the receipt.
            driver.lose_receipt_for = n_tag
            with self.assertRaises(TimeoutError):
                registry.run(plan, driver)

            # Reopen everything: only n is live and the lost-receipt hop is
            # recognised as a committed prefix, never re-applied.
            driver = DeploymentDriver(driver_path, UP_PLATFORMS, START)
            registry = Registry(db_path, UP_PLATFORMS)
            self.assertEqual(driver.read(), {A: ('n', n_tag), B: ('b0', '')})

            # Damage b2 before resuming: the run stops with Damaged and
            # nothing beyond n takes effect.
            with closing(sqlite3.connect(db_path)) as db, db:
                db.execute('UPDATE candidates SET data=? WHERE revision=? AND platform=?',
                           (b'broken-bytes', 'b2', B))
            with self.assertRaises(Damaged):
                registry.run(plan, driver)
            self.assertEqual(driver.read(), {A: ('n', n_tag), B: ('b0', '')})

            # Repair b2 and run to completion.
            with closing(sqlite3.connect(db_path)) as db, db:
                db.execute('UPDATE candidates SET digest=?, data=? WHERE revision=? AND platform=?',
                           (checksum(b'b2' * 100), b'b2' * 100, 'b2', B))
            snapshot = registry.run(plan, driver)
            self.assertEqual(snapshot, {
                A: ['a2', a_tag], B: ['b2', b_tag],
            })
            # Every hop deployed exactly once across all attempts.
            self.assertEqual(sorted(tag for tag, _, _ in driver.journal()),
                             sorted([n_tag, b_tag, a_tag]))

            # Reopening and re-running the completed plan is idempotent and
            # never re-applies a hop.
            driver = DeploymentDriver(driver_path, UP_PLATFORMS, START)
            registry = Registry(db_path, UP_PLATFORMS)
            self.assertEqual(registry.run(plan, driver), snapshot)
            self.assertEqual(sorted(tag for tag, _, _ in driver.journal()),
                             sorted([n_tag, b_tag, a_tag]))

    def test_same_version_different_marker_on_resume_is_conflict(self):
        with TemporaryDirectory() as temp:
            registry, driver, _, driver_path = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            plan = registry.plan(edges, bans, goal, driver)
            n_tag = plan['hops'][0]['tag']

            driver.lose_receipt_for = n_tag
            with self.assertRaises(TimeoutError):
                registry.run(plan, driver)

            # Reopen; the device at n keeps the version but changes the marker.
            driver = DeploymentDriver(driver_path, UP_PLATFORMS, START)
            registry = Registry(Path(temp) / 'registry.db', UP_PLATFORMS)
            driver.set_marker(A, 'someone-else-deployed-here')
            with self.assertRaises(Conflict):
                registry.run(plan, driver)
            # The retried hop was never re-applied.
            self.assertEqual([tag for tag, _, _ in driver.journal()], [n_tag])
            self.assertEqual(driver.read()[A], ('n', 'someone-else-deployed-here'))

    def test_drift_appearing_during_apply_is_rejected(self):
        with TemporaryDirectory() as temp:
            registry, driver, _, _ = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            plan = registry.plan(edges, bans, goal, driver)

            def drift(d):
                # A concurrent writer changes the other platform between
                # read() and the atomic compare-and-persist inside apply.
                d.set_marker(B, 'concurrent')

            driver.before_apply_hook = drift
            with self.assertRaises(Conflict):
                registry.run(plan, driver)
            # The first apply refused the drifted snapshot; nothing deployed.
            self.assertEqual(driver.read(), {A: ('a0', ''), B: ('b0', 'concurrent')})
            self.assertEqual(driver.journal(), [])

    def test_incomplete_artifact_mid_run(self):
        with TemporaryDirectory() as temp:
            registry, driver, db_path, _ = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            plan = registry.plan(edges, bans, goal, driver)
            with closing(sqlite3.connect(db_path)) as db, db:
                db.execute('DELETE FROM candidates WHERE revision=? AND platform=?', ('n', A))
            with self.assertRaises(Incomplete):
                registry.run(plan, driver)
            self.assertEqual(driver.read(), {A: ('a0', ''), B: ('b0', '')})

    def test_unknown_live_state_matches_no_prefix(self):
        with TemporaryDirectory() as temp:
            registry, driver, _, _ = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            plan = registry.plan(edges, bans, goal, driver)
            driver.set_version(A, 'rogue')
            with self.assertRaises(Conflict):
                registry.run(plan, driver)
            self.assertEqual(driver.journal(), [])

    def test_noncontiguous_prefix_is_conflict(self):
        with TemporaryDirectory() as temp:
            registry, driver, _, driver_path = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            plan = registry.plan(edges, bans, goal, driver)
            # Simulate a live state that matches hop 1 but not hop 0: no
            # contiguous prefix exists, so resume must refuse rather than
            # skipping the missing first hop.
            with closing(sqlite3.connect(driver_path)) as db, db:
                db.execute("UPDATE deployed SET version='b2', marker=? WHERE platform=?",
                           (plan['hops'][1]['tag'], B))
            with self.assertRaises(Conflict):
                registry.run(plan, driver)
            self.assertEqual(driver.journal(), [])

    def test_digest_summary_mismatch_is_damaged(self):
        with TemporaryDirectory() as temp:
            registry, driver, _, _ = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            plan = registry.plan(edges, bans, goal, driver)
            plan['hops'][0]['digest'] = 'deadbeef'  # tamper the plan summary
            with self.assertRaises(Damaged):
                registry.run(plan, driver)
            self.assertEqual(driver.journal(), [])

    def test_corrupt_stored_bytes_at_run_time_is_damaged(self):
        with TemporaryDirectory() as temp:
            registry, driver, db_path, _ = open_world(temp)
            edges, bans, goal = upgrade_inputs()
            plan = registry.plan(edges, bans, goal, driver)
            with closing(sqlite3.connect(db_path)) as db, db:
                db.execute('UPDATE candidates SET data=? WHERE revision=? AND platform=?',
                           (b'tampered', 'n', A))
            with self.assertRaises(Damaged):
                registry.run(plan, driver)
            self.assertEqual(driver.journal(), [])
            self.assertEqual(driver.read(), START)


class OfflineBundleTests(unittest.TestCase):
    PLATS = ('amd64', 'arm64', 'riscv64')
    PAYLOAD = {name: ('r2:' + name).encode().ljust(16, b'-') for name in PLATS}

    def _publisher(self, temp):
        registry = Registry(Path(temp) / 'pub.db', self.PLATS)
        for platform in self.PLATS:
            registry.stage('r1', platform, b'r1:' + platform.encode())
        registry.activate('r1')
        for platform in self.PLATS:
            registry.stage('r2', platform, self.PAYLOAD[platform])
        return registry

    def _mirror(self, temp, name='mirror.db'):
        registry = Registry(Path(temp) / name, self.PLATS)
        for platform in self.PLATS:
            registry.stage('r1', platform, b'old:' + platform.encode())
        registry.activate('r1')
        return registry

    def _bundle(self, registry):
        manifest_bytes, parts = registry.export_bundle('r2')
        manifest = json.loads(manifest_bytes)
        self.assertEqual(set(manifest),
                         {'version', 'revision', 'platforms', 'pieces', 'codec', 'codec_params'})
        self.assertEqual(manifest['version'], 1)
        self.assertEqual(manifest['revision'], 'r2')
        self.assertEqual([entry['platform'] for entry in manifest['platforms']],
                         sorted(self.PLATS))
        self.assertEqual(
            manifest['platforms'],
            [{'platform': name, 'size': 16, 'sha256': checksum(self.PAYLOAD[name])}
             for name in sorted(self.PLATS)])
        self.assertEqual(len(manifest['pieces']), TOTAL_PIECES)
        self.assertEqual(manifest['pieces'],
                         [checksum(parts[index]) for index in range(TOTAL_PIECES)])
        self.assertTrue(manifest['codec'])
        self.assertIsInstance(manifest['codec_params'], dict)
        self.assertEqual(sorted(parts), list(range(TOTAL_PIECES)))
        width = max(1, (48 + DATA_PIECES - 1) // DATA_PIECES)
        self.assertTrue(all(len(piece) == width for piece in parts.values()))
        self.assertLessEqual(
            len(manifest_bytes) + TOTAL_PIECES * width,
            MANIFEST_LIMIT + TOTAL_PIECES * width)
        self.assertLessEqual(len(manifest_bytes), MANIFEST_LIMIT)
        return manifest_bytes, parts

    def test_export_manifest_shape_and_budget(self):
        with TemporaryDirectory() as temp:
            publisher = self._publisher(temp)
            self._bundle(publisher)
            # An unactivated revision may be exported, a missing one may not.
            with self.assertRaises(Incomplete):
                publisher.export_bundle('r3')

    def test_export_rejects_damaged_stored_bytes(self):
        with TemporaryDirectory() as temp:
            publisher = self._publisher(temp)
            path = Path(temp) / 'pub.db'
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('UPDATE candidates SET data=? WHERE revision=? AND platform=?',
                           (b'broken', 'r2', 'arm64'))
            with self.assertRaises(Damaged):
                publisher.export_bundle('r2')

    def test_recovery_with_lost_and_corrupt_pieces_then_full_matrix(self):
        with TemporaryDirectory() as temp:
            manifest_bytes, parts = self._bundle(self._publisher(temp))
            mirror = self._mirror(temp)
            damaged = dict(parts)
            del damaged[0]
            damaged[1] = b'!' * len(parts[1])  # wrong bytes -> treated as lost
            self.assertEqual(mirror.import_bundle(manifest_bytes, damaged), 'r2')
            reopened = Registry(Path(temp) / 'mirror.db', self.PLATS)
            for platform in self.PLATS:
                artifact = reopened.fetch(platform)
                self.assertEqual(artifact.revision, 'r2')
                self.assertEqual(artifact.data, self.PAYLOAD[platform])

    def test_every_pair_of_piece_losses_recovers(self):
        with TemporaryDirectory() as temp:
            manifest_bytes, parts = self._bundle(self._publisher(temp))
            for lost in itertools.combinations(range(TOTAL_PIECES), 2):
                mirror = self._mirror(temp, 'pair-%d-%d.db' % lost)
                surviving = {index: piece for index, piece in parts.items()
                             if index not in lost}
                self.assertEqual(mirror.import_bundle(manifest_bytes, surviving), 'r2')
                for platform in self.PLATS:
                    self.assertEqual(mirror.fetch(platform).data, self.PAYLOAD[platform])

    def test_parity_and_data_piece_gone_without_local_artifacts_is_incomplete(self):
        with TemporaryDirectory() as temp:
            manifest_bytes, parts = self._bundle(self._publisher(temp))
            mirror = self._mirror(temp)
            path = Path(temp) / 'mirror.db'
            residual = {index: parts[index] for index in range(DATA_PIECES) if index != 0}
            with closing(sqlite3.connect(path)) as db:
                before = db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0]
                active_before = db.execute('SELECT revision FROM active').fetchone()[0]
            with self.assertRaises(Incomplete):
                mirror.import_bundle(manifest_bytes, residual)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0], before)
                self.assertEqual(db.execute('SELECT revision FROM active').fetchone()[0], 'r1')
            # A correct recorded digest alone (bytes missing from the medium)
            # still cannot cover the piece: Incomplete and again no new writes.
            mirror.stage('r2', 'amd64', self.PAYLOAD['amd64'])
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('DELETE FROM candidates WHERE revision=? AND platform=?',
                           ('r2', 'amd64'))
                db.execute('INSERT INTO candidates VALUES (?,?,?,?)',
                           ('r2', 'amd64', checksum(self.PAYLOAD['amd64']), b''))
            with closing(sqlite3.connect(path)) as db:
                before = db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0]
            with self.assertRaises(Incomplete):
                mirror.import_bundle(manifest_bytes, residual)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0], before)
                self.assertEqual(db.execute('SELECT revision FROM active').fetchone()[0], 'r1')

    def test_local_artifacts_fill_gap_and_repair_corrupt_candidate(self):
        with TemporaryDirectory() as temp:
            manifest_bytes, parts = self._bundle(self._publisher(temp))
            mirror = self._mirror(temp)
            path = Path(temp) / 'mirror.db'
            residual = {index: parts[index] for index in range(DATA_PIECES) if index != 0}
            mirror.stage('r2', 'amd64', self.PAYLOAD['amd64'])
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('INSERT INTO candidates VALUES (?,?,?,?)',
                           ('r2', 'arm64', checksum(self.PAYLOAD['arm64']), b'tampered-bytes!'))
            self.assertEqual(mirror.import_bundle(manifest_bytes, residual), 'r2')
            reopened = Registry(path, self.PLATS)
            for platform in self.PLATS:
                self.assertEqual(reopened.fetch(platform).data, self.PAYLOAD[platform])
            # Repeating the same import is idempotent.
            self.assertEqual(reopened.import_bundle(manifest_bytes, parts), 'r2')

    def test_digest_conflict_is_reported_and_state_is_preserved(self):
        with TemporaryDirectory() as temp:
            manifest_bytes, parts = self._bundle(self._publisher(temp))
            mirror = self._mirror(temp)
            path = Path(temp) / 'mirror.db'
            other = bytes(byte ^ 1 for byte in self.PAYLOAD['riscv64'])
            self.assertEqual(len(other), len(self.PAYLOAD['riscv64']))
            self.assertNotEqual(checksum(other), checksum(self.PAYLOAD['riscv64']))
            mirror.stage('r2', 'riscv64', other)
            with closing(sqlite3.connect(path)) as db:
                candidates = db.execute(
                    'SELECT revision,platform,digest,data FROM candidates ORDER BY 1,2').fetchall()
                active = db.execute('SELECT revision FROM active').fetchone()
            with self.assertRaises(Conflict):
                mirror.import_bundle(manifest_bytes, parts)
            # Identity conflicts take priority over missing/corrupt pieces too.
            lossy = {index: piece for index, piece in parts.items()
                     if index not in (0, 1, DATA_PIECES)}
            with self.assertRaises(Conflict):
                mirror.import_bundle(manifest_bytes, lossy)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(
                    db.execute('SELECT revision,platform,digest,data FROM candidates '
                               'ORDER BY 1,2').fetchall(), candidates)
                self.assertEqual(db.execute('SELECT revision FROM active').fetchone(), active)

    def test_invalid_manifests_and_parts_raise_value_error(self):
        with TemporaryDirectory() as temp:
            manifest_bytes, parts = self._bundle(self._publisher(temp))
            manifest = json.loads(manifest_bytes)
            mirror = self._mirror(temp)

            def mangle(**changes):
                clone = dict(manifest)
                clone.update(changes)
                return json.dumps(clone, separators=(',', ':')).encode('utf-8')

            bad_manifests = [
                b'not json',
                json.dumps(manifest).encode('utf-16'),
                mangle(version=2),
                mangle(revision=''),
                mangle(revision='x' * 129),
                mangle(platforms=[]),
                mangle(platforms=manifest['platforms'][:2]),
                mangle(platforms=[dict(entry, sha256='ABC' + '0' * 61)
                                  for entry in manifest['platforms']]),
                mangle(platforms=list(reversed(manifest['platforms']))),
                mangle(platforms=[dict(entry, size=-1) for entry in manifest['platforms']]),
                mangle(pieces=manifest['pieces'][:-1]),
                mangle(pieces=[piece.upper() for piece in manifest['pieces']]),
                mangle(codec=''),
                mangle(codec='something-else'),
                mangle(codec_params={'data_pieces': 12, 'parity_pieces': 8}),
            ]
            for bad in bad_manifests:
                with self.assertRaises(ValueError):
                    mirror.import_bundle(bad, parts)
            with self.assertRaises(ValueError):
                mirror.import_bundle(manifest_bytes, [])  # parts not a dict
            with self.assertRaises(ValueError):
                mirror.import_bundle(manifest_bytes, {**parts, TOTAL_PIECES: b'x'})
            with self.assertRaises(ValueError):
                mirror.import_bundle(manifest_bytes, {'0': parts[0]})
            # codec_params is optional; the piece count must still match.
            no_params = {key: value for key, value in manifest.items()
                         if key != 'codec_params'}
            self.assertEqual(
                mirror.import_bundle(json.dumps(no_params, separators=(',', ':')).encode('utf-8'),
                                     parts), 'r2')
            # Wrong length / bad digest are lost pieces, not ValueErrors.
            bad_parts = dict(parts)
            bad_parts[2] = parts[2] + b'x'
            bad_parts[3] = b'0' * len(parts[3])
            self.assertEqual(mirror.import_bundle(manifest_bytes, bad_parts), 'r2')

    def test_bundle_for_other_platform_matrix_is_rejected(self):
        with TemporaryDirectory() as temp:
            manifest_bytes, parts = self._bundle(self._publisher(temp))
            other = Registry(Path(temp) / 'other.db', ('amd64', 'arm64'))
            with self.assertRaises(ValueError):
                other.import_bundle(manifest_bytes, parts)

    def test_empty_artifacts_round_trip(self):
        with TemporaryDirectory() as temp:
            publisher = Registry(Path(temp) / 'pub.db', ('only',))
            publisher.stage('r1', 'only', b'bootstrap')
            publisher.activate('r1')
            publisher.stage('r2', 'only', b'')
            manifest_bytes, parts = publisher.export_bundle('r2')
            manifest = json.loads(manifest_bytes)
            self.assertEqual(manifest['platforms'][0]['size'], 0)
            mirror = Registry(Path(temp) / 'mirror.db', ('only',))
            mirror.stage('r1', 'only', b'bootstrap')
            mirror.activate('r1')
            residual = {index: parts[index] for index in range(DATA_PIECES)}
            self.assertEqual(mirror.import_bundle(manifest_bytes, residual), 'r2')
            self.assertEqual(mirror.fetch('only').data, b'')

    def test_six_platform_matrix_recovers_with_parity_only_losses(self):
        with TemporaryDirectory() as temp:
            platforms = tuple('p%d' % index for index in range(6))
            publisher = Registry(Path(temp) / 'pub.db', platforms)
            payload = {name: bytes((index + 1,) * 4096)
                       for index, name in enumerate(platforms)}
            for name in platforms:
                publisher.stage('r1', name, b'boot')
            publisher.activate('r1')
            for name in platforms:
                publisher.stage('r2', name, payload[name])
            manifest_bytes, parts = publisher.export_bundle('r2')
            manifest = json.loads(manifest_bytes)
            self.assertEqual(len(manifest['platforms']), 6)
            width = max(1, (6 * 4096 + DATA_PIECES - 1) // DATA_PIECES)
            self.assertLessEqual(
                len(manifest_bytes) + TOTAL_PIECES * width,
                MANIFEST_LIMIT + TOTAL_PIECES * width)
            mirror = Registry(Path(temp) / 'mirror.db', platforms)
            for name in platforms:
                mirror.stage('r1', name, b'boot')
            mirror.activate('r1')
            for lost in ((DATA_PIECES, DATA_PIECES + 1),
                         (0, DATA_PIECES + PARITY_PIECES - 1)):
                surviving = {index: piece for index, piece in parts.items()
                             if index not in lost}
                mirror = Registry(Path(temp) / 'mirror.db', platforms)
                self.assertEqual(mirror.import_bundle(manifest_bytes, surviving), 'r2')
                for name in platforms:
                    self.assertEqual(mirror.fetch(name).data, payload[name])

    def test_recovered_bytes_contradicting_manifest_are_damaged(self):
        with TemporaryDirectory() as temp:
            manifest_bytes, parts = self._bundle(self._publisher(temp))
            manifest = json.loads(manifest_bytes)
            mirror = self._mirror(temp)
            # Trusted manifest whose artifact digest cannot match the payload:
            # two lost pieces are recoverable from parity, but the rebuilt
            # bytes fail the manifest summary.
            manifest['platforms'][0]['sha256'] = '0' * 64
            tampered = json.dumps(manifest, separators=(',', ':')).encode('utf-8')
            surviving = {index: piece for index, piece in parts.items()
                         if index not in (4, 5)}
            with self.assertRaises(Damaged):
                mirror.import_bundle(tampered, surviving)
            self.assertEqual(mirror.fetch('amd64').revision, 'r1')

    def test_name_and_artifact_limits_are_enforced(self):
        with TemporaryDirectory() as temp:
            publisher = self._publisher(temp)
            with self.assertRaises(ValueError):
                publisher.export_bundle('x' * 129)
            path = Path(temp) / 'pub.db'
            big = b'z' * (ARTIFACT_LIMIT + 1)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('INSERT INTO candidates VALUES (?,?,?,?)',
                           ('r9', 'amd64', checksum(big), big))
                for platform in ('arm64', 'riscv64'):
                    db.execute('INSERT INTO candidates VALUES (?,?,?,?)',
                               ('r9', platform, checksum(b'ok'), b'ok'))
            with self.assertRaises(Damaged):
                publisher.export_bundle('r9')


if __name__ == '__main__':
    unittest.main()
