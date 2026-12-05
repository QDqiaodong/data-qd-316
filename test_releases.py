import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from demo import PLATFORMS, exercise
from releases import (Damaged, Incomplete, NoRoute, Conflict, Registry,
                      checksum)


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


if __name__ == '__main__':
    unittest.main()
