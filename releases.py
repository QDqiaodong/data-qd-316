"""Activate a complete platform matrix and resolve verified artifact bytes.

The legacy stage/activate/fetch semantics are unchanged: ``activate`` only
switches the registry's read pointer; deployment state lives in an external
driver.  On top of that, :meth:`Registry.plan` searches a shortest legal
sequence of single-platform upgrades across a platform DAG under cross-platform
bans, and :meth:`Registry.run` drives an external deployer through such a
plan with resumable, exactly-once-per-hop semantics.

:meth:`Registry.export_bundle` and :meth:`Registry.import_bundle` add offline
full-matrix delivery over an unreliable medium: the publisher serializes a
revision into a manifest plus erasure-coded pieces, and a mirror reconstructs
the matrix from any surviving pieces (and its own staged candidates) before
atomically switching its read pointer.
"""
import hashlib
import heapq
import json
import re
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

# Offline bundle limits.
BUNDLE_NAME_LIMIT = 128
ARTIFACT_LIMIT = 2 ** 20
MANIFEST_LIMIT = 8192
DATA_PIECES = 16
PARITY_PIECES = 8
TOTAL_PIECES = DATA_PIECES + PARITY_PIECES
CODEC_ID = 'reed-solomon-gf256-cauchy-v1'
_HEX64 = re.compile(r'[0-9a-f]{64}\Z')


# --------------------------------------------------------------------------- #
# Reed-Solomon erasure coding over GF(2^8), primitive polynomial 0x11d (x^8 +
# x^4 + x^3 + x^2 + 1), generator 2.  The encoding is systematic: pieces 0..15
# hold the zero-padded payload, pieces 16..23 are parity built from a Cauchy
# matrix so any 16 of the 24 pieces reconstruct every payload byte, i.e. any
# two (in fact up to eight) pieces may be missing or corrupt.
# --------------------------------------------------------------------------- #
def _build_gf_tables():
    exp = [0] * 512
    log = [0] * 256
    value = 1
    for i in range(255):
        exp[i] = value
        log[value] = i
        value <<= 1
        if value & 0x100:
            value ^= 0x11d
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return exp, log


_GF_EXP, _GF_LOG = _build_gf_tables()


def _gf_inv(value):
    return _GF_EXP[255 - _GF_LOG[value]]


def _gf_mul(left, right):
    if left == 0 or right == 0:
        return 0
    return _GF_EXP[_GF_LOG[left] + _GF_LOG[right]]


def _cauchy_constant(data_index, parity_index):
    """Entry (data_index, parity_index) of the Cauchy parity matrix."""
    return _gf_inv(data_index ^ (DATA_PIECES + parity_index))


# Per parity piece, a translation table mapping every byte value to its
# GF(256) product with that piece's Cauchy constant.
_PARITY_TABLES = tuple(
    tuple(
        bytes(_gf_mul(value, _cauchy_constant(data_index, parity_index))
              for value in range(256))
        for data_index in range(DATA_PIECES)
    )
    for parity_index in range(PARITY_PIECES)
)


def _scalar_table(scalar):
    return bytes(_gf_mul(value, scalar) for value in range(256))


def _rs_parity(pieces):
    """Return the ``PARITY_PIECES`` parity pieces for 16 equal-length pieces."""
    parity = []
    for parity_index in range(PARITY_PIECES):
        accumulator = 0
        tables = _PARITY_TABLES[parity_index]
        for data_index, piece in enumerate(pieces):
            accumulator ^= int.from_bytes(piece.translate(tables[data_index]), 'big')
        parity.append(accumulator.to_bytes(len(pieces[0]), 'big'))
    return parity


def _invert_matrix(matrix):
    """Invert a square GF(256) matrix via Gauss-Jordan elimination."""
    size = len(matrix)
    work = [list(row) + [1 if i == j else 0 for j in range(size)]
            for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = next((row for row in range(column, size)
                      if work[row][column] != 0), None)
        if pivot is None:
            raise Damaged('erasure equations are inconsistent with the manifest')
        work[column], work[pivot] = work[pivot], work[column]
        inverse_pivot = _gf_inv(work[column][column])
        work[column] = [_gf_mul(entry, inverse_pivot) for entry in work[column]]
        for row in range(size):
            if row == column:
                continue
            factor = work[row][column]
            if factor:
                work[row] = [
                    entry ^ _gf_mul(factor, work[column][k])
                    for k, entry in enumerate(work[row])
                ]
    return [row[size:] for row in work]


def _rs_reconstruct(available, width):
    """Rebuild all 16 data pieces from surviving pieces.

    ``available`` maps piece index to verified bytes; missing or corrupt
    pieces are simply absent.  Raises ``Incomplete`` when fewer than 16 pieces
    survive and ``Damaged`` when the surviving equations do not solve.
    """
    if len(available) < DATA_PIECES:
        raise Incomplete('not enough surviving pieces to reconstruct the release')
    known = sorted(available)[:DATA_PIECES]
    if known == list(range(DATA_PIECES)):
        return [available[index] for index in range(DATA_PIECES)]

    # Rows of the systematic generator [I_16 ; Cauchy] at the known indices;
    # the Cauchy construction makes every such 16x16 submatrix invertible.
    generator = []
    for index in known:
        if index < DATA_PIECES:
            generator.append([1 if column == index else 0
                              for column in range(DATA_PIECES)])
        else:
            parity_index = index - DATA_PIECES
            generator.append([_cauchy_constant(column, parity_index)
                              for column in range(DATA_PIECES)])
    inverse = _invert_matrix(generator)

    known_pieces = [available[index] for index in known]
    data = []
    for target in range(DATA_PIECES):
        accumulator = 0
        for row_index, piece in enumerate(known_pieces):
            scalar = inverse[target][row_index]
            if scalar:
                accumulator ^= int.from_bytes(piece.translate(_scalar_table(scalar)),
                                              'big')
        data.append(accumulator.to_bytes(width, 'big'))

    # A surviving data piece must agree with the solved equations; any
    # contradiction means the trusted manifest and the medium disagree.
    for index in known:
        if index < DATA_PIECES and data[index] != available[index]:
            raise Damaged('reconstructed bytes contradict a surviving piece')
    return data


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


def _valid_bundle_name(value):
    """Bundle revisions and platform names are nonempty UTF-8 <= 128 bytes."""
    if not isinstance(value, str) or not value:
        return False
    try:
        return len(value.encode('utf-8')) <= BUNDLE_NAME_LIMIT
    except UnicodeEncodeError:
        return False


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
    # Offline full-matrix delivery
    # ------------------------------------------------------------------ #
    def export_bundle(self, revision):
        """Serialize one revision from a single read snapshot into
        ``(manifest_bytes, {piece_index: bytes})``.

        The revision need not be active.  A missing platform raises
        ``Incomplete``; bytes failing their stored checksum raise ``Damaged``.
        """
        if not _valid_bundle_name(revision):
            raise ValueError('invalid revision name')
        labels = sorted(self.platforms)
        if not 1 <= len(labels) <= MAX_PLATFORMS \
                or any(not _valid_bundle_name(platform) for platform in labels):
            raise ValueError('platform matrix is outside the bundle limits')
        with self._db() as db:
            rows = dict((platform, db.execute(
                'SELECT digest,data FROM candidates WHERE revision=? AND platform=?',
                (revision, platform)).fetchone()) for platform in labels)
        if any(rows[platform] is None for platform in labels):
            raise Incomplete('release has missing variants')

        entries = []
        blob = bytearray()
        for platform in labels:
            digest, data = rows[platform]
            data = bytes(data)
            if checksum(data) != digest:
                raise Damaged(platform)
            if len(data) > ARTIFACT_LIMIT:
                raise Damaged(platform)
            entries.append({'platform': platform, 'size': len(data), 'sha256': digest})
            blob.extend(data)

        total = len(blob)
        width = max(1, (total + DATA_PIECES - 1) // DATA_PIECES)
        padded = bytes(blob) + b'\x00' * (DATA_PIECES * width - total)
        data_pieces = [padded[index * width:(index + 1) * width]
                       for index in range(DATA_PIECES)]
        pieces = data_pieces + _rs_parity(data_pieces)
        piece_digests = [checksum(piece) for piece in pieces]

        manifest = {
            'version': 1,
            'revision': revision,
            'platforms': entries,
            'pieces': piece_digests,
            'codec': CODEC_ID,
            'codec_params': {'data_pieces': DATA_PIECES, 'parity_pieces': PARITY_PIECES},
        }
        manifest_bytes = json.dumps(manifest, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        if len(manifest_bytes) > MANIFEST_LIMIT:
            raise Damaged('manifest exceeds %d bytes' % MANIFEST_LIMIT)
        if len(manifest_bytes) + len(pieces) * width > MANIFEST_LIMIT + TOTAL_PIECES * width:
            raise Damaged('bundle exceeds the piece budget')
        return manifest_bytes, {index: piece for index, piece in enumerate(pieces)}

    def import_bundle(self, manifest, parts):
        """Reconstruct an offline bundle and atomically adopt its matrix.

        The manifest arrives through a trusted channel; ``parts`` may miss
        pieces or carry corrupt ones.  Format problems raise ``ValueError``,
        a pre-existing candidate with a different recorded digest raises
        ``Conflict``, unrecoverable media loss raises ``Incomplete`` and
        contradictory bytes raise ``Damaged``.  On success the read pointer
        switches to the bundle revision and the revision is returned.
        """
        parsed = _parse_manifest(manifest)
        (revision, platforms, sizes, digests, piece_digests,
         codec, codec_params, total, width) = parsed
        labels = [entry['platform'] for entry in platforms]
        if set(labels) != self.platforms:
            raise ValueError('bundle platform matrix differs from registry policy')

        # parts is untrusted: any malformed entry is simply a lost piece.
        if not isinstance(parts, dict):
            raise ValueError('bundle parts must be a dict')
        for key in parts:
            if not isinstance(key, int) or isinstance(key, bool) \
                    or not 0 <= key < TOTAL_PIECES:
                raise ValueError('invalid piece number %r' % (key,))
        # parts is untrusted: gaps, wrong lengths and digest mismatches are
        # simply lost pieces; only entries verified against the manifest count.
        available = {}
        for index in range(TOTAL_PIECES):
            value = parts.get(index)
            if isinstance(value, bytes) and len(value) == width \
                    and checksum(value) == piece_digests[index]:
                available[index] = value

        with self._db() as db:
            existing = {}
            for platform in labels:
                existing[platform] = db.execute(
                    'SELECT digest,data FROM candidates WHERE revision=? AND platform=?',
                    (revision, platform)).fetchone()

        # Identity constraints win over every media/recovery outcome.
        for platform in labels:
            row = existing[platform]
            if row is not None and row[0] != digests[platform]:
                raise Conflict('candidate for %s/%s has a different recorded digest'
                               % (revision, platform))

        # Locally staged, byte-verified artifacts may fill missing data pieces.
        local = {}
        for platform in labels:
            row = existing[platform]
            if row is None:
                continue
            stored_digest, stored_data = row
            stored_data = bytes(stored_data)
            if (len(stored_data) == sizes[platform]
                    and checksum(stored_data) == stored_digest == digests[platform]):
                local[platform] = stored_data

        offsets = {}
        cursor = 0
        for platform in labels:
            offsets[platform] = cursor
            cursor += sizes[platform]

        filled = [False] * DATA_PIECES
        data_pieces = [b'\x00' * width for _ in range(DATA_PIECES)]
        for index in range(DATA_PIECES):
            if index in available:
                data_pieces[index] = available[index]
                filled[index] = True
                continue
            start, end = index * width, (index + 1) * width
            covered = [platform for platform in labels
                       if offsets[platform] < end
                       and offsets[platform] + sizes[platform] > start]
            if covered and all(platform in local for platform in covered):
                rebuilt = bytearray(width)
                for platform in covered:
                    source_start = max(start, offsets[platform])
                    source_end = min(end, offsets[platform] + sizes[platform])
                    local_start = source_start - offsets[platform]
                    target_start = source_start - start
                    rebuilt[target_start:target_start + (source_end - source_start)] = \
                        local[platform][local_start:local_start + (source_end - source_start)]
                if checksum(bytes(rebuilt)) != piece_digests[index]:
                    raise Damaged('manifest piece digest contradicts local artifacts')
                data_pieces[index] = bytes(rebuilt)
                filled[index] = True

        if not all(filled):
            surviving = dict(available)
            for index in range(DATA_PIECES):
                if filled[index]:
                    surviving[index] = data_pieces[index]
            data_pieces = _rs_reconstruct(surviving, width)

        blob = b''.join(data_pieces)[:total]
        # Verify the recovered original bytes against the trusted manifest.
        recovered = {}
        for platform in labels:
            offset = offsets[platform]
            data = blob[offset:offset + sizes[platform]]
            if checksum(data) != digests[platform]:
                raise Damaged('recovered artifact for %s fails its manifest digest' % platform)
            recovered[platform] = data

        with self._db(True) as db:
            # Re-check identity inside the write transaction so a concurrent
            # import that committed a different candidate cannot be overwritten.
            for platform in labels:
                row = db.execute(
                    'SELECT digest FROM candidates WHERE revision=? AND platform=?',
                    (revision, platform)).fetchone()
                if row is not None and row[0] != digests[platform]:
                    raise Conflict('candidate for %s/%s has a different recorded digest'
                                   % (revision, platform))
            for platform in labels:
                db.execute(
                    'INSERT INTO candidates (revision,platform,digest,data) VALUES (?,?,?,?) '
                    'ON CONFLICT(revision,platform) DO UPDATE SET digest=excluded.digest, data=excluded.data',
                    (revision, platform, digests[platform], recovered[platform]))
            db.execute('INSERT OR REPLACE INTO active VALUES (1,?)', (revision,))
        return revision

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


def _parse_manifest(manifest):
    """Strictly validate a trusted bundle manifest and return its fields.

    Every structural or semantic problem raises ``ValueError``; the bytes are
    trusted, so digest contradictions discovered later are ``Damaged``.
    """
    if not isinstance(manifest, (bytes, bytearray)):
        raise ValueError('manifest must be UTF-8 JSON bytes')
    raw = bytes(manifest)
    if len(raw) > MANIFEST_LIMIT:
        raise ValueError('manifest exceeds %d bytes' % MANIFEST_LIMIT)
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise ValueError('manifest is not valid UTF-8')

    def reject_duplicates(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                raise ValueError('duplicate manifest key %r' % key)
            seen.add(key)
        return dict(pairs)

    try:
        document = json.loads(text, object_pairs_hook=reject_duplicates)
    except json.JSONDecodeError:
        raise ValueError('manifest is not valid JSON')
    if not isinstance(document, dict):
        raise ValueError('manifest must be a JSON object')

    required = {'version', 'revision', 'platforms', 'pieces', 'codec'}
    optional = {'codec_params'}
    if not required <= set(document) <= required | optional:
        raise ValueError('manifest has missing or unexpected fields')
    if document['version'] != 1:
        raise ValueError('unsupported manifest version')
    revision = document['revision']
    if not _valid_bundle_name(revision):
        raise ValueError('invalid revision name')

    raw_platforms = document['platforms']
    if not isinstance(raw_platforms, list) or not 1 <= len(raw_platforms) <= MAX_PLATFORMS:
        raise ValueError('manifest must name 1 to %d platforms' % MAX_PLATFORMS)
    platforms = []
    seen_platforms = set()
    sizes = {}
    digests = {}
    for entry in raw_platforms:
        if not isinstance(entry, dict) or set(entry) != {'platform', 'size', 'sha256'}:
            raise ValueError('each platform entry needs platform, size and sha256')
        name = entry['platform']
        if not _valid_bundle_name(name) or name in seen_platforms:
            raise ValueError('invalid or repeated platform name')
        size = entry['size']
        if not isinstance(size, int) or isinstance(size, bool) or not 0 <= size <= ARTIFACT_LIMIT:
            raise ValueError('artifact size out of range')
        digest = entry['sha256']
        if not isinstance(digest, str) or _HEX64.match(digest) is None:
            raise ValueError('artifact sha256 must be 64 lowercase hex characters')
        seen_platforms.add(name)
        platforms.append({'platform': name, 'size': size, 'sha256': digest})
        sizes[name] = size
        digests[name] = digest
    if [entry['platform'] for entry in platforms] != sorted(seen_platforms):
        raise ValueError('platform entries must be sorted by platform name')

    labels = [entry['platform'] for entry in platforms]
    total = sum(sizes.values())
    width = max(1, (total + DATA_PIECES - 1) // DATA_PIECES)

    piece_digests = document['pieces']
    if not isinstance(piece_digests, list) or not 18 <= len(piece_digests) <= TOTAL_PIECES:
        raise ValueError('manifest must list 18 to %d piece digests' % TOTAL_PIECES)
    for digest in piece_digests:
        if not isinstance(digest, str) or _HEX64.match(digest) is None:
            raise ValueError('piece sha256 must be 64 lowercase hex characters')

    codec = document['codec']
    if not isinstance(codec, str) or not codec:
        raise ValueError('codec must be a nonempty string')
    if codec != CODEC_ID:
        raise ValueError('unsupported codec %r' % codec)
    codec_params = document.get('codec_params',
                                {'data_pieces': DATA_PIECES, 'parity_pieces': PARITY_PIECES})
    if not isinstance(codec_params, dict) or codec_params != {
            'data_pieces': DATA_PIECES, 'parity_pieces': PARITY_PIECES}:
        raise ValueError('unsupported codec parameters')
    if len(piece_digests) != TOTAL_PIECES:
        raise ValueError('piece count does not match codec parameters')

    return (revision, platforms, sizes, digests, piece_digests,
            codec, codec_params, total, width)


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
