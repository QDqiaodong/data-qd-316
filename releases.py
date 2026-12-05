"""Activate a complete platform matrix and resolve verified artifact bytes.

The legacy stage/activate/fetch semantics are unchanged: ``activate`` only
switches the registry's read pointer; deployment state lives in an external
driver.  On top of that, :meth:`Registry.plan` searches a shortest legal
sequence of single-platform upgrades across a platform DAG under cross-platform
bans, and :meth:`Registry.run` drives an external deployer through such a
plan with resumable, exactly-once-per-hop semantics.
"""
import hashlib
import heapq
import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass


class Incomplete(ValueError):
    pass


class Damaged(ValueError):
    pass


class NoRoute(Exception):
    pass


class Conflict(Exception):
    pass


# A hop may upgrade at most this fraction of the platform matrix.
MAX_PLATFORMS = 6
# A platform may name at most this many versions across its whole DAG.
MAX_VERSIONS = 6


@dataclass(frozen=True)
class Artifact:
    revision: str
    digest: str
    data: bytes


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _is_nonempty_str(value):
    return isinstance(value, str) and bool(value)


class Registry:
    def __init__(self, path, platforms):
        self.path = path
        platforms = tuple(platforms)
        if (not platforms or any(not isinstance(p, str) or not p for p in platforms)
                or len(set(platforms)) != len(platforms)):
            raise ValueError('expected distinct nonempty platform labels')
        self.platforms = frozenset(platforms)
        with self._db(True) as db:
            db.execute('CREATE TABLE IF NOT EXISTS policy (id INTEGER PRIMARY KEY CHECK(id=1), platforms TEXT)')
            policy = json.dumps(sorted(platforms))
            db.execute('INSERT OR IGNORE INTO policy VALUES (1,?)', (policy,))
            if db.execute('SELECT platforms FROM policy').fetchone() != (policy,):
                raise ValueError('platform matrix differs from registry policy')
            db.execute('CREATE TABLE IF NOT EXISTS candidates (revision TEXT, platform TEXT, digest TEXT, data BLOB, '
                       'PRIMARY KEY(revision,platform))')
            db.execute('CREATE TABLE IF NOT EXISTS active (id INTEGER PRIMARY KEY CHECK(id=1), revision TEXT)')

    @contextmanager
    def _db(self, write=False):
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db

    def stage(self, revision, platform, data):
        if (not isinstance(revision, str) or not revision or platform not in self.platforms
                or not isinstance(data, bytes) or len(data) > 2**20):
            raise ValueError('invalid variant')
        digest = checksum(data)
        with self._db(True) as db:
            db.execute('INSERT OR IGNORE INTO candidates VALUES (?,?,?,?)', (revision, platform, digest, data))
            row = db.execute('SELECT digest,data FROM candidates WHERE revision=? AND platform=?',
                             (revision, platform)).fetchone()
            if row != (digest, data):
                raise ValueError('variant already staged with different bytes')
        return digest

    def activate(self, revision):
        with self._db(True) as db:
            rows = db.execute('SELECT platform,digest,data FROM candidates WHERE revision=?', (revision,)).fetchall()
            if {platform for platform, _, _ in rows} != self.platforms:
                raise Incomplete('release has missing variants')
            for platform, digest, data in rows:
                if checksum(data) != digest:
                    raise Damaged(platform)
            db.execute('INSERT OR REPLACE INTO active VALUES (1,?)', (revision,))

    def fetch(self, platform):
        if platform not in self.platforms:
            raise KeyError(platform)
        with self._db() as db:
            row = db.execute('SELECT c.revision,c.digest,c.data FROM active a JOIN candidates c '
                             'ON c.revision=a.revision WHERE c.platform=?', (platform,)).fetchone()
            if row is None:
                raise Incomplete('no active variant')
            artifact = Artifact(*row)
            if checksum(artifact.data) != artifact.digest:
                raise Damaged(platform)
            return artifact

    # ------------------------------------------------------------------ #
    # Upgrade planning
    # ------------------------------------------------------------------ #
    def plan(self, edges, bans, goal, driver):
        """Plan a shortest legal upgrade from the driver's live snapshot.

        ``edges`` maps each platform to a directed acyclic graph given as a
        collection of ``(source, target)`` version pairs.  ``bans`` is a set
        of cross-platform ``((platform, version), (platform, version))``
        pairs that must never coexist.  ``goal`` maps every platform to its
        target version.  The starting point is ``driver.read()``, a mapping of
        platform to ``(version, marker)``.
        """
        labels = sorted(self.platforms)
        index = {label: i for i, label in enumerate(labels)}
        _check(len(labels) <= MAX_PLATFORMS, 'at most %d platforms are supported' % MAX_PLATFORMS)

        _check(isinstance(goal, dict), 'goal must map each platform to a version')
        _check(set(goal) == self.platforms, 'goal must name every platform exactly once')
        _check(all(_is_nonempty_str(goal[label]) for label in labels), 'goal versions must be nonempty strings')

        _check(isinstance(edges, dict), 'edges must map platforms to DAGs')
        _check(set(edges) == self.platforms, 'edges must name every platform exactly once')

        graphs = {}
        graph_versions_by_label = {}
        for label in labels:
            raw_edges = edges[label]
            _check(_is_pair_collection(raw_edges), 'edges for %s must be (source, target) pairs' % label)
            graph = {}
            versions = set()
            for source, target in raw_edges:
                _check(_is_nonempty_str(source) and _is_nonempty_str(target),
                       'edge versions must be nonempty strings')
                _check(source != target, 'self loops are not allowed')
                graph.setdefault(source, set()).add(target)
                versions.add(source)
                versions.add(target)
            _check(_is_acyclic(graph), 'edge graph for %s contains a cycle' % label)
            graphs[label] = graph
            graph_versions_by_label[label] = versions

        start = self._read_snapshot(driver, labels)
        for label in labels:
            start_version = start[label][0]
            all_versions = graph_versions_by_label[label] | {start_version, goal[label]}
            _check(len(all_versions) <= MAX_VERSIONS,
                   'platform %s names more than %d versions including its snapshot and goal'
                   % (label, MAX_VERSIONS))
            _check(start_version in graph_versions_by_label[label] or start_version == goal[label],
                   'snapshot version %s is not in the edge graph for %s' % (start_version, label))
            _check(goal[label] in graph_versions_by_label[label] or goal[label] == start_version,
                   'goal version %s is not in the edge graph for %s' % (goal[label], label))

        _check(isinstance(bans, (set, frozenset, tuple, list)), 'bans must be a collection of pairs')
        ban_list = []
        for ban in bans:
            _check(isinstance(ban, (tuple, list)) and len(ban) == 2, 'each ban must be a pair')
            left, right = ban
            _check(_is_placement(left) and _is_placement(right), 'ban entries must be (platform, version) pairs')
            left_platform, _ = left
            right_platform, _ = right
            _check(left_platform in index and right_platform in index, 'ban names unknown platform')
            _check(left_platform != right_platform, 'bans must span distinct platforms')
            ban_list.append((left, right))

        # Only staged, byte-verified artifacts may be traversed or deployed.
        with self._db() as db:
            rows = db.execute('SELECT revision,platform,digest,data FROM candidates').fetchall()
        artifacts = {}
        for revision, platform, digest, data in rows:
            if checksum(data) == digest:
                artifacts[(platform, revision)] = Artifact(revision, digest, bytes(data))

        def banned(state):
            placement = {(labels[i], state[i]) for i in range(len(labels))}
            for left, right in ban_list:
                if left in placement and right in placement:
                    return True
            return False

        start_state = tuple(start[label][0] for label in labels)
        target_state = tuple(goal[label] for label in labels)
        if banned(start_state):
            raise NoRoute('starting snapshot violates a ban')
        if banned(target_state):
            raise NoRoute('goal snapshot violates a ban')

        # Dijkstra over states; heap entries carry the full hop path so the
        # priority (total target bytes, hop count, lexicographic hop sequence)
        # is fully ordered and the first pop of a state is its best route.
        heap = [(0, 0, (), start_state)]
        paths = {start_state: ()}
        while heap:
            total, hop_count, path, state = heapq.heappop(heap)
            if paths.get(state) != path:
                continue
            if state == target_state:
                break
            for i, label in enumerate(labels):
                for next_version in graphs[label].get(state[i], ()):
                    if (label, next_version) not in artifacts:
                        continue  # missing or corrupt target edge is not walkable
                    next_state = list(state)
                    next_state[i] = next_version
                    next_state = tuple(next_state)
                    if banned(next_state) or next_state in paths:
                        continue
                    hop = (label, next_version)
                    next_path = path + (hop,)
                    paths[next_state] = next_path
                    heapq.heappush(
                        heap,
                        (total + len(artifacts[(label, next_version)].data),
                         hop_count + 1, next_path, next_state),
                    )

        if target_state not in paths:
            raise NoRoute('no legal upgrade path reaches the goal')

        hops = list(paths[target_state])

        plan_id = uuid.uuid4().hex
        jump_hops = []
        for step, (label, version) in enumerate(hops):
            artifact = artifacts[(label, version)]
            jump_hops.append({
                'step': step,
                'platform': label,
                'target': version,
                'digest': artifact.digest,
                'bytes': len(artifact.data),
                'tag': '%s:%d' % (plan_id, step),
            })

        return {
            'id': plan_id,
            'snapshot': {label: list(start[label]) for label in labels},
            'goal': {label: goal[label] for label in labels},
            'hops': jump_hops,
        }

    # ------------------------------------------------------------------ #
    # Deployment
    # ------------------------------------------------------------------ #
    def run(self, plan, driver):
        """Apply ``plan`` through ``driver`` and return the live snapshot.

        Re-running after a restart recognises the already committed prefix by
        its full versions and markers and continues at the next hop.  A hop
        whose apply receipt was lost is never re-applied.
        """
        labels = sorted(self.platforms)
        _check(len(labels) <= MAX_PLATFORMS, 'at most %d platforms are supported' % MAX_PLATFORMS)
        _check(isinstance(plan, dict), 'plan must be an object')
        plan_id = plan.get('id')
        _check(_is_nonempty_str(plan_id), 'plan id must be a nonempty string')
        raw_hops = plan.get('hops')
        _check(isinstance(raw_hops, list), 'plan hops must be a list')
        for step, hop in enumerate(raw_hops):
            _check(isinstance(hop, dict), 'each hop must be an object')
            _check(hop.get('platform') in self.platforms, 'hop names unknown platform')
            _check(_is_nonempty_str(hop.get('target')), 'hop target must be a nonempty string')
            _check(_is_nonempty_str(hop.get('digest')), 'hop digest must be a nonempty string')
            _check(isinstance(hop.get('bytes'), int) and hop['bytes'] >= 0,
                   'hop bytes must be a nonnegative integer')
            expected_tag = '%s:%d' % (plan_id, step)
            _check(hop.get('tag') == expected_tag, 'hop tag must be unique by id and step')
        snapshot = plan.get('snapshot')
        _check(isinstance(snapshot, dict) and set(snapshot) == self.platforms,
               'plan snapshot must cover every platform')

        live = self._read_snapshot(driver, labels)

        # Reconstruct the full-matrix snapshot after each prefix step, then
        # take the longest prefix whose snapshot equals the live snapshot by
        # exact versions AND markers.  Walking prefix snapshots (rather than
        # matching hops one by one) correctly handles a platform that changes
        # on more than one hop.
        prefix_states = [{label: tuple(live[label]) for label in labels}]
        current = {label: tuple(live[label]) for label in labels}
        for hop in raw_hops:
            current = {label: current[label] for label in labels}
            current[hop['platform']] = (hop['target'], hop['tag'])
            prefix_states.append(current)

        start_snapshot = {label: tuple(snapshot[label]) for label in labels}
        committed = 0
        for step in range(len(raw_hops), -1, -1):
            if prefix_states[step] == live:
                committed = step
                break
        state = {label: live[label] for label in labels}
        for hop in raw_hops[:committed]:
            state[hop['platform']] = (hop['target'], hop['tag'])

        if committed < len(raw_hops) and committed == 0 and live != start_snapshot:
            # Nothing of this plan is committed and the live state is not the
            # plan's starting snapshot: an external change conflicts with it.
            raise Conflict('live snapshot matches no committed plan prefix')

        for step in range(committed, len(raw_hops)):
            hop = raw_hops[step]
            label = hop['platform']

            with self._db() as db:
                row = db.execute(
                    'SELECT revision,digest,data FROM candidates WHERE platform=? AND revision=?',
                    (label, hop['target'])).fetchone()
            if row is None:
                raise Incomplete('missing artifact for %s %s' % (label, hop['target']))
            artifact = Artifact(row[0], row[1], bytes(row[2]))
            if (checksum(artifact.data) != artifact.digest or artifact.digest != hop['digest']
                    or len(artifact.data) != hop['bytes']):
                raise Damaged('artifact for %s %s does not match the plan summary'
                              % (label, hop['target']))

            expected_snapshot = {platform: tuple(state[platform]) for platform in labels}
            expected_snapshot[label] = (hop['target'], hop['tag'])
            # driver.apply atomically verifies the full versions and markers,
            # persists the deployment and updates only this platform.
            driver.apply(expected_snapshot, label, artifact, hop['tag'])
            state[label] = (hop['target'], hop['tag'])

        return {label: list(state[label]) for label in labels}

    def _read_snapshot(self, driver, labels):
        read = driver.read()
        _check(isinstance(read, dict), 'driver.read must return a platform snapshot')
        _check(set(read) == self.platforms, 'driver snapshot must cover every platform')
        snapshot = {}
        for label in labels:
            entry = read[label]
            _check(isinstance(entry, (tuple, list)) and len(entry) == 2,
                   'snapshot entry for %s must be (version, marker)' % label)
            version, marker = entry
            _check(_is_nonempty_str(version) and isinstance(marker, str),
                   'snapshot entry for %s must be a version string and marker string' % label)
            snapshot[label] = (version, marker)
        return snapshot


def _is_pair_collection(value):
    return isinstance(value, (set, frozenset, tuple, list)) and all(
        isinstance(pair, (tuple, list)) and len(pair) == 2 for pair in value)


def _is_placement(value):
    return (isinstance(value, (tuple, list)) and len(value) == 2
            and _is_nonempty_str(value[0]) and _is_nonempty_str(value[1]))


def graph_versions(graph):
    versions = set(graph)
    for targets in graph.values():
        versions.update(targets)
    return versions


def _is_acyclic(graph):
    indegree = {node: 0 for node in graph_versions(graph)}
    for source, targets in graph.items():
        for target in targets:
            indegree[target] += 1
    queue = [node for node, degree in indegree.items() if degree == 0]
    seen = 0
    while queue:
        node = queue.pop()
        seen += 1
        for target in graph.get(node, ()):
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
    return seen == len(indegree)
