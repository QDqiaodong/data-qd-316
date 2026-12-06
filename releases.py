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


class NoSpace(Exception):
    pass


# A hop may upgrade at most this fraction of the platform matrix.
MAX_PLATFORMS = 6
# A platform may name at most this many versions across its whole DAG.
MAX_VERSIONS = 6
# A node-backed registry may stage at most this many identities.
MAX_IDENTITIES = 8

# Offline bundle limits.
BUNDLE_NAME_LIMIT = 128
ARTIFACT_LIMIT = 2 ** 20
MANIFEST_LIMIT = 8192
DATA_PIECES = 16
PARITY_PIECES = 8
TOTAL_PIECES = DATA_PIECES + PARITY_PIECES
CODEC_ID = 'reed-solomon-gf256-cauchy-v1'
_HEX64 = re.compile(r'[0-9a-f]{64}\Z')

# Online delivery limits.
PAGE_SIZE = 4096
MAX_VIEWS = 4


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


def _valid_name(value):
    """Node names, revisions and platforms: nonempty UTF-8 <= 128 bytes."""
    return isinstance(value, str) and _valid_bundle_name(value)


class Registry:
    def __init__(self, path, platforms, nodes=None, delivery_store=None):
        self.path = path
        platforms = tuple(platforms)
        if (not platforms or any(not isinstance(p, str) or not p for p in platforms)
                or len(set(platforms)) != len(platforms)):
            raise ValueError('expected distinct nonempty platform labels')
        self.platforms = frozenset(platforms)
        self._nodes = None
        self._drivers = {}
        self._delivery = None
        if delivery_store is not None:
            if nodes is not None:
                raise ValueError('delivery_store and nodes are exclusive storage modes')
            self._init_delivery(delivery_store, platforms)
            return
        if nodes is not None:
            self._nodes = self._validate_nodes(nodes, platforms)
            self._drivers = {name: driver for name, (_capacity, driver) in self._nodes.items()}
            with self._db(True) as db:
                self._init_node_schema(db)
                rows = db.execute('SELECT name,capacity FROM node_policy').fetchall()
                current = {name: capacity for name, capacity in rows}
                if set(current) != set(self._nodes):
                    raise ValueError('node membership differs from registry policy')
                for name, (capacity, _driver) in self._nodes.items():
                    if current[name] != capacity:
                        raise ValueError('node capacity differs from registry policy')
            return
        self._init_legacy(platforms)

    @staticmethod
    def _validate_nodes(nodes, platforms):
        if not isinstance(nodes, dict) or not 3 <= len(nodes) <= 5:
            raise ValueError('nodes must name 3 to 5 independent drivers')
        if len(platforms) > MAX_PLATFORMS:
            raise ValueError('at most %d platforms are supported' % MAX_PLATFORMS)
        if any(not _valid_name(platform) for platform in platforms):
            raise ValueError('invalid platform name')
        checked = {}
        for name, entry in nodes.items():
            if not _valid_name(name):
                raise ValueError('invalid node name')
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError('each node must be (capacity, driver)')
            capacity, driver = entry
            if (not isinstance(capacity, int) or isinstance(capacity, bool)
                    or capacity < 0):
                raise ValueError('node capacity must be a nonnegative integer')
            if not all(callable(getattr(driver, method, None))
                       for method in ('read', 'put', 'drop')):
                raise ValueError('node driver must implement read, put and drop')
            checked[name] = (capacity, driver)
        return checked

    def _init_legacy(self, platforms):
        with self._db(True) as db:
            db.execute('CREATE TABLE IF NOT EXISTS policy (id INTEGER PRIMARY KEY CHECK(id=1), platforms TEXT)')
            policy = json.dumps(sorted(platforms))
            db.execute('INSERT OR IGNORE INTO policy VALUES (1,?)', (policy,))
            if db.execute('SELECT platforms FROM policy').fetchone() != (policy,):
                raise ValueError('platform matrix differs from registry policy')
            db.execute('CREATE TABLE IF NOT EXISTS candidates (revision TEXT, platform TEXT, digest TEXT, data BLOB, '
                       'PRIMARY KEY(revision,platform))')
            db.execute('CREATE TABLE IF NOT EXISTS active (id INTEGER PRIMARY KEY CHECK(id=1), revision TEXT)')

    def _init_node_schema(self, db):
        db.execute('CREATE TABLE IF NOT EXISTS node_policy '
                   '(name TEXT PRIMARY KEY, capacity INTEGER NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS node_exits (name TEXT PRIMARY KEY)')
        db.execute('CREATE TABLE IF NOT EXISTS node_objects '
                   '(node TEXT, digest TEXT, key TEXT NOT NULL, size INTEGER NOT NULL, '
                   'state TEXT NOT NULL, PRIMARY KEY(node,digest))')
        db.execute('CREATE TABLE IF NOT EXISTS node_identities '
                   '(revision TEXT, platform TEXT, digest TEXT NOT NULL, size INTEGER NOT NULL, '
                   'PRIMARY KEY(revision,platform))')
        db.execute('CREATE TABLE IF NOT EXISTS node_promises '
                   '(revision TEXT, platform TEXT, node TEXT, '
                   'PRIMARY KEY(revision,platform,node))')
        db.execute('CREATE TABLE IF NOT EXISTS node_copies '
                   '(revision TEXT, platform TEXT, node TEXT, PRIMARY KEY(revision,platform,node))')
        db.execute('CREATE TABLE IF NOT EXISTS node_drains '
                   '(node TEXT PRIMARY KEY, done INTEGER NOT NULL, relocations INTEGER NOT NULL DEFAULT 0)')
        db.execute('CREATE TABLE IF NOT EXISTS active '
                   '(id INTEGER PRIMARY KEY CHECK(id=1), revision TEXT)')
        for name, (capacity, _driver) in self._nodes.items():
            db.execute('INSERT OR IGNORE INTO node_policy VALUES (?,?)', (name, capacity))

    @contextmanager
    def _db(self, write=False):
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db

    # ------------------------------------------------------------------ #
    # Single-store online delivery mode
    #
    # One exclusive content-addressed store holds every persistent byte:
    # staged artifacts live only as their 4096-byte pages (a one-page
    # artifact and a delivery page with identical bytes share one object).
    # The SQLite catalog keeps the page identities, delivery views and
    # retirement ledger, but never the bytes themselves.
    # ------------------------------------------------------------------ #
    def _init_delivery(self, delivery_store, platforms):
        if not isinstance(delivery_store, (tuple, list)) or len(delivery_store) != 2:
            raise ValueError('delivery_store must be (capacity, driver)')
        capacity, driver = delivery_store
        if (not isinstance(capacity, int) or isinstance(capacity, bool)
                or capacity < 0):
            raise ValueError('delivery capacity must be a nonnegative integer')
        if not all(callable(getattr(driver, method, None))
                   for method in ('read', 'put', 'drop')):
            raise ValueError('delivery driver must implement read, put and drop')
        if len(platforms) > MAX_PLATFORMS or any(not _valid_name(p) for p in platforms):
            raise ValueError('invalid platform matrix')
        self._delivery = (capacity, driver)
        labels = json.dumps(sorted(platforms))
        with self._db(True) as db:
            db.execute('CREATE TABLE IF NOT EXISTS policy '
                       '(id INTEGER PRIMARY KEY CHECK(id=1), platforms TEXT, capacity INTEGER)')
            db.execute('INSERT OR IGNORE INTO policy VALUES (1,?,?)', (labels, capacity))
            row = db.execute('SELECT platforms,capacity FROM policy').fetchone()
            if row != (labels, capacity):
                raise ValueError('platform matrix or capacity differs from registry policy')
            db.execute('CREATE TABLE IF NOT EXISTS d_identities '
                       '(revision TEXT, platform TEXT, digest TEXT NOT NULL, size INTEGER NOT NULL, '
                       'PRIMARY KEY(revision,platform))')
            db.execute('CREATE TABLE IF NOT EXISTS d_identity_pages '
                       '(revision TEXT, platform TEXT, idx INTEGER NOT NULL, digest TEXT NOT NULL, '
                       'size INTEGER NOT NULL, PRIMARY KEY(revision,platform,idx))')
            db.execute('CREATE TABLE IF NOT EXISTS d_objects '
                       '(digest TEXT PRIMARY KEY, key TEXT NOT NULL, size INTEGER NOT NULL, '
                       'state TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS d_active '
                       '(id INTEGER PRIMARY KEY CHECK(id=1), revision TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS d_views '
                       '(id TEXT PRIMARY KEY, revision TEXT NOT NULL, manifest TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS d_view_pages '
                       '(view TEXT, platform TEXT, idx INTEGER, digest TEXT NOT NULL, '
                       'PRIMARY KEY(view,platform,idx))')
            db.execute('CREATE TABLE IF NOT EXISTS d_acks '
                       '(view TEXT, platform TEXT, idx INTEGER, digest TEXT NOT NULL, '
                       'PRIMARY KEY(view,platform,idx))')
            db.execute('CREATE TABLE IF NOT EXISTS d_retirements '
                       '(revision TEXT PRIMARY KEY, done INTEGER NOT NULL DEFAULT 0)')
        self._d_reconcile_pending()

    @property
    def _ddriver(self):
        return self._delivery[1]

    @property
    def _dcapacity(self):
        return self._delivery[0]

    def _d_reconcile_pending(self):
        """Recover writes whose receipt was lost but whose bytes are durable."""
        with self._db(False) as db:
            rows = db.execute(
                "SELECT digest,key,size FROM d_objects WHERE state='pending'").fetchall()
        for digest, key, size in rows:
            try:
                data = self._ddriver.read(key)
            except KeyError:
                with self._db(True) as wdb:
                    wdb.execute("UPDATE d_objects SET state='dropped' WHERE digest=?", (digest,))
                continue
            except OSError:
                continue
            if data is None:
                continue
            data = bytes(data) if not isinstance(data, bytes) else data
            if len(data) == size and checksum(data) == digest:
                with self._db(True) as wdb:
                    wdb.execute("UPDATE d_objects SET state='live' WHERE digest=?", (digest,))

    def _d_occupancy(self, db):
        row = db.execute("SELECT COALESCE(SUM(size),0) FROM d_objects "
                         "WHERE state!='dropped'").fetchone()
        return row[0]

    def _d_put(self, digest, size, data):
        """Persist one content object, reconciling any prior attempt.

        A ``pending`` row is committed before the driver call, so a lost
        write receipt leaves a recoverable record.  No catalog lock is held
        while the driver is called, so parallel readers keep moving.
        """
        key = self._key_for(digest)
        with self._db(False) as db:
            row = db.execute('SELECT state FROM d_objects WHERE digest=?', (digest,)).fetchone()
        if row is not None and row[0] == 'live':
            try:
                stored = self._ddriver.read(key)
            except KeyError:
                stored = None
            if stored is not None:
                stored = bytes(stored) if not isinstance(stored, bytes) else stored
                if len(stored) != size or checksum(stored) != digest:
                    raise Damaged(key)
                return
        with self._db(True) as db:
            if row is None:
                if self._d_occupancy(db) + size > self._dcapacity:
                    raise NoSpace('delivery store is full')
                db.execute("INSERT INTO d_objects VALUES (?,?,?, 'pending')",
                           (digest, key, size))
            else:
                db.execute("UPDATE d_objects SET state='pending' WHERE digest=?", (digest,))
        self._ddriver.put(key, data)
        with self._db(True) as db:
            db.execute("UPDATE d_objects SET state='live' WHERE digest=?", (digest,))

    def _d_referenced_digests(self, db):
        """Digests a retained identity or an open view's *unacked* pages need."""
        refs = {digest for (digest,) in
                db.execute('SELECT digest FROM d_identity_pages').fetchall()}
        # A page stays reserved only while some open view has not acknowledged
        # it; an acknowledgement releases that view's reservation.
        refs.update(digest for (digest,) in db.execute(
            'SELECT vp.digest FROM d_view_pages vp '
            'LEFT JOIN d_acks a ON a.view=vp.view AND a.platform=vp.platform '
            'AND a.idx=vp.idx WHERE a.view IS NULL').fetchall())
        return refs

    def _d_reclaim(self):
        """Idempotently drop every stored object nobody still references.

        The driver drop happens first and the ledger is updated afterwards,
        so a lost drop receipt leaves the row live, matching real bytes, and
        a retry continues the same retirement without orphaning occupancy.
        """
        with self._db(True) as db:
            refs = self._d_referenced_digests(db)
            dead = [(digest, key) for digest, key in db.execute(
                    "SELECT digest,key FROM d_objects WHERE state!='dropped'").fetchall()
                    if digest not in refs]
        for digest, key in dead:
            try:
                self._ddriver.drop(key)
            except KeyError:
                pass
            with self._db(True) as db:
                db.execute("UPDATE d_objects SET state='dropped' WHERE digest=?", (digest,))

    @staticmethod
    def _d_pages(data):
        return [data[i:i + PAGE_SIZE] for i in range(0, len(data), PAGE_SIZE)]

    def _d_identity(self, db, revision, platform):
        return db.execute('SELECT digest,size FROM d_identities '
                          'WHERE revision=? AND platform=?', (revision, platform)).fetchone()

    def _d_check_identity(self, revision, platform, data):
        if (not _valid_name(revision) or platform not in self.platforms
                or not isinstance(data, bytes) or len(data) > ARTIFACT_LIMIT):
            raise ValueError('invalid variant')

    def _d_stage(self, revision, platform, data):
        self._d_check_identity(revision, platform, data)
        digest = checksum(data)
        self._d_reconcile_pending()
        pages = self._d_pages(data)
        with self._db(True) as db:
            retirement = db.execute('SELECT done FROM d_retirements WHERE revision=?',
                                    (revision,)).fetchone()
            if retirement is not None:
                done = retirement[0]
                view_open = db.execute('SELECT 1 FROM d_views WHERE revision=?',
                                       (revision,)).fetchone() is not None
                # An unfinished retirement, or a finished one an open view still
                # references, blocks reuse.  A finished retirement with no view
                # frees the name and its ledger marker is forgotten.
                if not done or view_open:
                    raise Conflict('revision %s is retired' % revision)
                db.execute('DELETE FROM d_retirements WHERE revision=?', (revision,))
            existing = self._d_identity(db, revision, platform)
            if existing is not None:
                if existing != (digest, len(data)):
                    raise ValueError('variant already staged with different bytes')
            elif db.execute('SELECT COUNT(*) FROM d_identities').fetchone()[0] >= MAX_IDENTITIES:
                raise ValueError('too many staged identities')
            present = {d for (d,) in db.execute(
                "SELECT digest FROM d_objects WHERE state!='dropped'").fetchall()}
            missing = []
            seen = set()
            for page in pages:
                page_digest = checksum(page)
                if page_digest not in present and page_digest not in seen:
                    seen.add(page_digest)
                    missing.append((page_digest, len(page)))
            if existing is None and self._d_occupancy(db) + sum(s for _, s in missing) \
                    > self._dcapacity:
                # Raising inside the transaction rolls back every catalog
                # change, so a staging that cannot fit preserves existing data.
                raise NoSpace('delivery store cannot hold the staged variant')
            if existing is None:
                db.execute('INSERT INTO d_identities VALUES (?,?,?,?)',
                           (revision, platform, digest, len(data)))
                for index, page in enumerate(pages):
                    db.execute('INSERT OR IGNORE INTO d_identity_pages VALUES (?,?,?,?,?)',
                               (revision, platform, index, checksum(page), len(page)))
        # Persist missing page objects outside the catalog transaction so a
        # slow driver never blocks parallel reads.
        for index, page in enumerate(pages):
            page_digest = checksum(page)
            if any(page_digest == d for d, _ in missing):
                self._d_put(page_digest, len(page), page)
        return digest

    def _d_activate(self, revision):
        if not _valid_name(revision):
            raise ValueError('invalid revision name')
        self._d_reconcile_pending()
        with self._db(False) as db:
            if db.execute('SELECT 1 FROM d_retirements WHERE revision=?',
                          (revision,)).fetchone():
                raise Conflict('revision %s is retired' % revision)
            rows = db.execute('SELECT platform FROM d_identities WHERE revision=?',
                              (revision,)).fetchall()
            if {platform for (platform,) in rows} != self.platforms:
                raise Incomplete('release has missing variants')
            needed = {}
            for platform, in rows:
                for page_digest, page_size in db.execute(
                        'SELECT digest,size FROM d_identity_pages '
                        'WHERE revision=? AND platform=? ORDER BY idx',
                        (revision, platform)).fetchall():
                    needed[page_digest] = page_size
        # Verify every page's durable bytes before switching the read pointer.
        for page_digest, page_size in sorted(needed.items()):
            try:
                stored = self._ddriver.read(self._key_for(page_digest))
            except KeyError:
                raise Incomplete('stored bytes missing for %s' % page_digest)
            stored = bytes(stored) if not isinstance(stored, bytes) else stored
            if len(stored) != page_size or checksum(stored) != page_digest:
                raise Damaged(page_digest)
        with self._db(True) as db:
            if db.execute('SELECT 1 FROM d_retirements WHERE revision=?',
                          (revision,)).fetchone():
                raise Conflict('revision %s is retired' % revision)
            if {platform for (platform,) in db.execute(
                    'SELECT platform FROM d_identities WHERE revision=?',
                    (revision,)).fetchall()} != self.platforms:
                raise Incomplete('release has missing variants')
            db.execute('INSERT OR REPLACE INTO d_active VALUES (1,?)', (revision,))

    def _d_fetch(self, platform):
        if platform not in self.platforms:
            raise KeyError(platform)
        with self._db(False) as db:
            row = db.execute('SELECT revision FROM d_active').fetchone()
            if row is None:
                raise Incomplete('no active variant')
            revision = row[0]
            identity = self._d_identity(db, revision, platform)
            if identity is None:
                raise Incomplete('no active variant')
            digest, size = identity
            pages = db.execute('SELECT digest,size FROM d_identity_pages '
                               'WHERE revision=? AND platform=? ORDER BY idx',
                               (revision, platform)).fetchall()
        blob = bytearray()
        for page_digest, page_size in pages:
            try:
                stored = self._ddriver.read(self._key_for(page_digest))
            except KeyError:
                raise Incomplete('missing page for %s' % platform)
            stored = bytes(stored) if not isinstance(stored, bytes) else stored
            if len(stored) != page_size or checksum(stored) != page_digest:
                raise Damaged(platform)
            blob.extend(stored)
        if checksum(bytes(blob)) != digest or len(blob) != size:
            raise Damaged(platform)
        return Artifact(revision, digest, bytes(blob))

    # ------------------------------------------------------------------ #
    # Delivery views
    # ------------------------------------------------------------------ #
    def begin_delivery(self):
        if self._delivery is None:
            raise ValueError('online delivery requires a delivery_store registry')
        self._d_reconcile_pending()
        with self._db(True) as db:
            active = db.execute('SELECT revision FROM d_active').fetchone()
            if active is None:
                raise Incomplete('no active revision')
            revision = active[0]
            if db.execute('SELECT COUNT(*) FROM d_views').fetchone()[0] >= MAX_VIEWS:
                raise ValueError('at most %d delivery views may be open' % MAX_VIEWS)
            entries = {}
            for platform in sorted(self.platforms):
                identity = self._d_identity(db, revision, platform)
                if identity is None:
                    raise Incomplete('no active variant')
                artifact_digest, size = identity
                pages = [page_digest for (page_digest,) in db.execute(
                    'SELECT digest FROM d_identity_pages WHERE revision=? AND platform=? '
                    'ORDER BY idx', (revision, platform)).fetchall()]
                entries[platform] = {'size': size, 'sha256': artifact_digest,
                                     'pages': pages}
            view_id = uuid.uuid4().hex
            manifest = {'id': view_id, 'revision': revision, 'platforms': entries}
            db.execute('INSERT INTO d_views VALUES (?,?,?)',
                       (view_id, revision, json.dumps(manifest, ensure_ascii=False)))
            for platform in sorted(self.platforms):
                for index, page_digest in enumerate(entries[platform]['pages']):
                    db.execute('INSERT INTO d_view_pages VALUES (?,?,?,?)',
                               (view_id, platform, index, page_digest))
        return manifest

    def _d_view(self, db, view_id):
        row = db.execute('SELECT revision,manifest FROM d_views WHERE id=?',
                         (view_id,)).fetchone()
        if row is None:
            return None
        return row[0], json.loads(row[1])

    def read_page(self, view_id, platform, index):
        if self._delivery is None:
            raise ValueError('online delivery requires a delivery_store registry')
        if not _valid_name(view_id) or not _valid_name(platform):
            raise ValueError('invalid view or platform')
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError('invalid page index')
        with self._db(False) as db:
            view = self._d_view(db, view_id)
            if view is None:
                raise Incomplete('unknown delivery view')
            _revision, manifest = view
            entry = manifest['platforms'].get(platform)
            if entry is None:
                raise ValueError('unknown platform for view')
            if index >= len(entry['pages']):
                raise ValueError('page index out of range')
            if db.execute('SELECT 1 FROM d_acks WHERE view=? AND platform=? AND idx=?',
                          (view_id, platform, index)).fetchone():
                raise Conflict('page already acknowledged')
            page_digest = entry['pages'][index]
            obj = db.execute("SELECT key,size,state FROM d_objects WHERE digest=?",
                             (page_digest,)).fetchone()
        if obj is None or obj[2] == 'dropped':
            raise Incomplete('page is no longer retained')
        key, page_size, _state = obj
        try:
            data = self._ddriver.read(key)
        except KeyError:
            raise Incomplete('page is no longer retained')
        data = bytes(data) if not isinstance(data, bytes) else data
        if len(data) != page_size or checksum(data) != page_digest:
            raise Damaged('stored page fails its manifest digest')
        return (view_id, platform, index, data)

    def ack_page(self, receipt):
        if self._delivery is None:
            raise ValueError('online delivery requires a delivery_store registry')
        if not isinstance(receipt, (tuple, list)) or len(receipt) != 4:
            raise ValueError('receipt must be (id, platform, index, sha256)')
        view_id, platform, index, digest = receipt
        if not _valid_name(view_id) or not _valid_name(platform):
            raise ValueError('invalid view or platform')
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError('invalid page index')
        if not isinstance(digest, str) or _HEX64.match(digest) is None:
            raise ValueError('invalid page digest')
        with self._db(False) as db:
            view = self._d_view(db, view_id)
            if view is None:
                raise Incomplete('unknown delivery view')
            _revision, manifest = view
            entry = manifest['platforms'].get(platform)
            if entry is None:
                raise ValueError('unknown platform for view')
            if index >= len(entry['pages']):
                raise ValueError('page index out of range')
            if digest != entry['pages'][index]:
                raise Damaged('receipt digest does not match the manifest')
            already = db.execute('SELECT 1 FROM d_acks WHERE view=? AND platform=? AND idx=?',
                                 (view_id, platform, index)).fetchone()
        if already is not None:
            return
        with self._db(True) as db:
            db.execute('INSERT OR IGNORE INTO d_acks VALUES (?,?,?,?)',
                       (view_id, platform, index, digest))
        # Reclaim only what no retained identity needs; while the revision is
        # still staged its own page references keep the body intact, so this
        # frees bytes once the revision has been retired.
        self._d_reclaim()

    def close_delivery(self, view_id):
        if self._delivery is None:
            raise ValueError('online delivery requires a delivery_store registry')
        if not _valid_name(view_id):
            raise ValueError('invalid view id')
        with self._db(True) as db:
            row = db.execute('SELECT revision FROM d_views WHERE id=?',
                             (view_id,)).fetchone()
            if row is None:
                raise Incomplete('unknown delivery view')
            revision = row[0]
            db.execute('DELETE FROM d_acks WHERE view=?', (view_id,))
            db.execute('DELETE FROM d_view_pages WHERE view=?', (view_id,))
            db.execute('DELETE FROM d_views WHERE id=?', (view_id,))
            # When the last view of a retired revision closes, nothing can
            # reference the revision any more and its name becomes reusable.
            if db.execute('SELECT 1 FROM d_views WHERE revision=?',
                          (revision,)).fetchone() is None:
                db.execute('DELETE FROM d_retirements WHERE revision=? AND done=1',
                           (revision,))
        self._d_reclaim()

    def retire(self, revision):
        if self._delivery is None:
            raise ValueError('retire requires a delivery_store registry')
        if not _valid_name(revision):
            raise ValueError('invalid revision name')
        self._d_reconcile_pending()
        with self._db(True) as db:
            active = db.execute('SELECT revision FROM d_active').fetchone()
            if active is not None and active[0] == revision:
                raise Conflict('cannot retire the active revision')
            known = db.execute('SELECT 1 FROM d_identities WHERE revision=? LIMIT 1',
                               (revision,)).fetchone()
            recorded = db.execute('SELECT done FROM d_retirements WHERE revision=?',
                                  (revision,)).fetchone()
            if known is None and recorded is None:
                raise Incomplete('unknown revision')
            if recorded is not None and recorded[0] == 1 and db.execute(
                    'SELECT 1 FROM d_views WHERE revision=?',
                    (revision,)).fetchone() is None:
                # A fully completed retirement with no lingering view is a
                # successful no-op when retried.
                return
            if recorded is None:
                # The row exists for the whole resumable job, so every other
                # mutation sees a recorded retirement and raises Conflict.
                db.execute('INSERT INTO d_retirements (revision,done) VALUES (?,0)',
                           (revision,))
            db.execute('DELETE FROM d_identity_pages WHERE revision=?', (revision,))
            db.execute('DELETE FROM d_identities WHERE revision=?', (revision,))
        self._d_reclaim()
        with self._db(True) as db:
            # Reclaim left only objects some open view still has unacked, so
            # the revision's own body is fully gone: the job is complete.  The
            # row stays as the reusable name marker until close_delivery or a
            # fresh stage of that name clears it.
            db.execute('UPDATE d_retirements SET done=1 WHERE revision=?', (revision,))
        self._d_reclaim()


    # ------------------------------------------------------------------ #
    # Node-backed durable copies
    #
    # Catalog metadata (identities, promised replicas, object membership and
    # drain progress) lives in the SQLite registry.  Persistent artifact
    # bytes live only in the independent node drivers, addressed by a
    # content-derived digest key.  Objects are content addressed so two
    # identities with identical bytes may share one node's stored object.
    # ------------------------------------------------------------------ #
    def _require_nodes(self):
        if self._nodes is None:
            raise ValueError('registry has no storage nodes')
        return self._nodes

    def _driver(self, node):
        return self._drivers[node]

    @staticmethod
    def _key_for(digest):
        return 'sha256-' + digest

    def _verify_object(self, node, key, size, digest):
        """Return verified bytes, or ``None`` if the object is unreachable."""
        try:
            data = self._driver(node).read(key)
        except (KeyError, OSError):
            return None
        if data is None:
            return None
        if not isinstance(data, bytes):
            data = bytes(data)
        if len(data) != size or checksum(data) != digest:
            raise Damaged(node)
        return data

    def _reconcile_pending(self, db):
        """Recover writes whose receipt was lost but whose bytes are durable."""
        for node, digest, key, size in db.execute(
                "SELECT node,digest,key,size FROM node_objects WHERE state='pending'").fetchall():
            try:
                data = self._driver(node).read(key)
            except KeyError:
                db.execute("UPDATE node_objects SET state='dropped' "
                           "WHERE node=? AND digest=?", (node, digest))
                continue
            except OSError:
                continue
            if data is not None and len(data) == size and checksum(data) == digest:
                db.execute("UPDATE node_objects SET state='live' WHERE node=? AND digest=?",
                           (node, digest))

    def _occupancy(self, db, node=None):
        query = "SELECT node,SUM(size) FROM node_objects WHERE state!='dropped'"
        params = ()
        if node is not None:
            query += ' AND node=?'
            params = (node,)
        return {name: total for name, total in db.execute(query, params).fetchall()}

    def _has_space(self, db, node, digest, size):
        row = db.execute('SELECT state FROM node_objects WHERE node=? AND digest=?',
                         (node, digest)).fetchone()
        if row is not None and row[0] in ('live', 'pending'):
            return True
        return self._occupancy(db, node).get(node, 0) + size <= self._nodes[node][0]

    def _members(self, db):
        exited = {name for (name,) in db.execute('SELECT name FROM node_exits')}
        return [name for name in self._nodes if name not in exited]

    def _writable(self, db):
        """Writes are serialized; any unfinished drain blocks new objects."""
        return db.execute('SELECT 1 FROM node_drains WHERE done=0').fetchone() is None

    def _place(self, node, digest, size, data):
        """Persist one complete object, sharing an existing copy when present.

        A ``pending`` row is committed before the driver call, so a lost
        receipt leaves a recoverable record.  ``NoSpace`` is decided before
        writing.  No catalog transaction (and thus no lock) is held while the
        driver is called, so parallel readers never wait on a slow write.
        """
        key = self._key_for(digest)
        with self._db(False) as db:
            row = db.execute('SELECT key,state FROM node_objects WHERE node=? AND digest=?',
                             (node, digest)).fetchone()
        if row is not None and row[1] == 'live':
            try:
                stored = self._driver(node).read(key)
            except KeyError:
                stored = None
            if stored is not None:
                stored = bytes(stored) if not isinstance(stored, bytes) else stored
                if len(stored) != size or checksum(stored) != digest:
                    raise Damaged(node)
                return
        with self._db(True) as db:
            row = db.execute('SELECT state FROM node_objects WHERE node=? AND digest=?',
                             (node, digest)).fetchone()
            if row is None:
                if not self._has_space(db, node, digest, size):
                    raise NoSpace(node)
                db.execute('INSERT INTO node_objects (node,digest,key,size,state) '
                           "VALUES (?,?,?,?, 'pending')", (node, digest, key, size))
            else:
                db.execute("UPDATE node_objects SET state='pending' WHERE node=? AND digest=?",
                           (node, digest))
        self._driver(node).put(key, data)
        with self._db(True) as db:
            db.execute("UPDATE node_objects SET state='live' WHERE node=? AND digest=?",
                       (node, digest))

    def _unreferenced(self, db):
        """Objects no identity copy or promise still references, as drops."""
        out = []
        for node, digest, key in db.execute(
                "SELECT node,digest,key FROM node_objects WHERE state!='dropped'").fetchall():
            if db.execute('SELECT 1 FROM node_copies c JOIN node_identities i '
                          'ON i.revision=c.revision AND i.platform=c.platform '
                          'WHERE c.node=? AND i.digest=?', (node, digest)).fetchone():
                continue
            if db.execute('SELECT 1 FROM node_promises p JOIN node_identities i '
                          'ON i.revision=p.revision AND i.platform=p.platform '
                          'WHERE p.node=? AND i.digest=?', (node, digest)).fetchone():
                continue
            out.append((node, digest, key))
        return out

    def _drop_objects(self, objects):
        """Delete driver bytes, then record the drop.

        A missing key is success.  Any other driver failure propagates and the
        object row stays live, so ledger occupancy keeps matching real bytes.
        """
        for node, digest, key in objects:
            try:
                self._driver(node).drop(key)
            except KeyError:
                pass
            except OSError:
                raise
            with self._db(True) as db:
                db.execute("UPDATE node_objects SET state='dropped' WHERE node=? AND digest=?",
                           (node, digest))

    def _check_identity(self, revision, platform, data):
        if (not _valid_name(revision) or platform not in self.platforms
                or not isinstance(data, bytes) or len(data) > ARTIFACT_LIMIT):
            raise ValueError('invalid variant')

    def _identity(self, db, revision, platform):
        return db.execute('SELECT digest,size FROM node_identities '
                          'WHERE revision=? AND platform=?', (revision, platform)).fetchone()

    def _copy_nodes(self, db, revision, platform):
        return [node for (node,) in db.execute(
            'SELECT node FROM node_copies WHERE revision=? AND platform=?',
            (revision, platform))]

    def _achieve(self, db, revision, platform, digest, size):
        """Return ``(node, bytes)`` for a byte-verified copy."""
        damaged = False
        for node in self._copy_nodes(db, revision, platform):
            row = db.execute('SELECT key,state FROM node_objects WHERE node=? AND digest=?',
                             (node, digest)).fetchone()
            if row is None or row[1] == 'dropped':
                continue
            try:
                data = self._verify_object(node, row[0], size, digest)
            except Damaged:
                damaged = True
                continue
            if data is not None:
                return node, data
        if damaged:
            raise Damaged(platform)
        raise Incomplete('no readable copy for %s/%s' % (revision, platform))

    def _new_pair(self, db, digest, size):
        members = self._members(db)
        if len(members) < 2:
            raise NoSpace('fewer than two writable nodes')
        rows = []
        for node in members:
            row = db.execute('SELECT state FROM node_objects WHERE node=? AND digest=?',
                             (node, digest)).fetchone()
            shared = row is not None and row[0] == 'live'
            if shared or self._has_space(db, node, digest, size):
                rows.append((node, 0 if shared else size))
        occupancy = self._occupancy(db)
        best = None
        for i, (first, first_cost) in enumerate(rows):
            for second, second_cost in rows[i + 1:]:
                rank = (first_cost + second_cost,
                        occupancy.get(first, 0) + occupancy.get(second, 0),
                        first, second)
                if best is None or rank < best[0]:
                    best = (rank, (first, second))
        if best is None:
            raise NoSpace('no two nodes can accept the copies')
        return best[1]

    def _stage_new(self, identity, digest, data, labels):
        size = len(data)
        placed = []
        try:
            for node in labels:
                if node not in self._nodes:
                    raise ValueError('unknown node %r' % (node,))
                with self._db(False) as db:
                    if db.execute('SELECT 1 FROM node_exits WHERE name=?', (node,)).fetchone():
                        raise Conflict('node %s has exited' % node)
                self._place(node, digest, size, data)
                placed.append(node)
        finally:
            if len(placed) < 2:
                # Roll back a half-finished first staging.
                drops = []
                with self._db(True) as db:
                    for node in placed:
                        row = db.execute('SELECT key FROM node_objects WHERE node=? '
                                         "AND digest=? AND state!='dropped'",
                                         (node, digest)).fetchone()
                        if row is not None:
                            drops.append((node, digest, row[0]))
                    drops.extend(self._unreferenced(db))
                self._drop_objects(drops)
        if len(placed) < 2:
            raise NoSpace('no two nodes can accept the copies')
        with self._db(True) as db:
            if self._identity(db, identity[0], identity[1]) is not None:
                return
            db.execute('INSERT INTO node_identities VALUES (?,?,?,?)',
                       (identity[0], identity[1], digest, size))
            for node in placed:
                db.execute('INSERT OR IGNORE INTO node_promises VALUES (?,?,?)',
                           (identity[0], identity[1], node))
                db.execute('INSERT OR IGNORE INTO node_copies VALUES (?,?,?)',
                           (identity[0], identity[1], node))

    def stage(self, revision, platform, data, copies=None):
        if self._delivery is not None:
            if copies is not None:
                raise ValueError('copies require a node-backed registry')
            return self._d_stage(revision, platform, data)
        if self._nodes is None:
            if copies is not None:
                raise ValueError('copies require a node-backed registry')
            return self._legacy_stage(revision, platform, data)
        self._check_identity(revision, platform, data)
        digest = checksum(data)
        identity = (revision, platform)
        with self._db(False) as db:
            existing = self._identity(db, revision, platform)
        if existing is not None:
            if existing[0] != digest:
                raise ValueError('variant already staged with different bytes')
            return digest
        if copies is not None:
            if not isinstance(copies, (tuple, list)) or len(copies) != 2:
                raise ValueError('copies must name two distinct nodes')
            labels = list(copies)
            if not all(isinstance(name, str) for name in labels) or len(set(labels)) != 2:
                raise ValueError('copies must name two distinct nodes')
        with self._db(True) as db:
            if not self._writable(db):
                raise Conflict('drain in progress')
            if db.execute('SELECT COUNT(*) FROM node_identities').fetchone()[0] \
                    >= MAX_IDENTITIES:
                raise ValueError('too many staged identities')
            if copies is None:
                labels = self._new_pair(db, digest, len(data))
        self._stage_new(identity, digest, data, labels)
        return digest

    def activate(self, revision):
        if self._delivery is not None:
            return self._d_activate(revision)
        if self._nodes is None:
            return self._legacy_activate(revision)
        if not _valid_name(revision):
            raise ValueError('invalid revision name')
        with self._db(False) as db:
            if not self._writable(db):
                raise Conflict('drain in progress')
            rows = db.execute('SELECT platform,digest,size FROM node_identities '
                              'WHERE revision=?', (revision,)).fetchall()
            if {platform for platform, _, _ in rows} != self.platforms:
                raise Incomplete('release has missing variants')
        # Verify outside the write transaction so parallel readers are not
        # blocked behind driver I/O.
        with self._db(False) as db:
            for platform, digest, size in rows:
                self._achieve(db, revision, platform, digest, size)
        with self._db(True) as db:
            if not self._writable(db):
                raise Conflict('drain in progress')
            for platform, digest, size in rows:
                if self._identity(db, revision, platform) != (digest, size):
                    raise Conflict('release changed during activation')
            db.execute('INSERT OR REPLACE INTO active VALUES (1,?)', (revision,))

    def fetch(self, platform):
        if self._delivery is not None:
            return self._d_fetch(platform)
        if self._nodes is None:
            return self._legacy_fetch(platform)
        if platform not in self.platforms:
            raise KeyError(platform)
        with self._db(False) as db:
            row = db.execute('SELECT revision FROM active').fetchone()
            if row is None:
                raise Incomplete('no active variant')
            revision = row[0]
            identity = self._identity(db, revision, platform)
            if identity is None:
                raise Incomplete('no active variant')
            digest, size = identity
            copies = []
            for node in self._copy_nodes(db, revision, platform):
                object_row = db.execute(
                    'SELECT key,state FROM node_objects WHERE node=? AND digest=?',
                    (node, digest)).fetchone()
                if object_row is not None and object_row[1] == 'live':
                    copies.append((node, object_row[0]))
        # Read the drivers outside the catalog transaction: a migration that
        # only needs the other copy must never wait on, or block, this read.
        damaged = False
        for node, key in copies:
            try:
                data = self._verify_object(node, key, size, digest)
            except Damaged:
                damaged = True
                continue
            if data is not None:
                return Artifact(revision, digest, data)
        if damaged:
            raise Damaged(platform)
        raise Incomplete('no readable copy')

    def replicas(self, revision, platform):
        if self._nodes is None:
            raise ValueError('registry has no storage nodes')
        if not _valid_name(revision) or platform not in self.platforms:
            raise ValueError('invalid identity')
        with self._db(False) as db:
            if self._identity(db, revision, platform) is None:
                raise Incomplete('unknown identity')
            nodes = [node for (node,) in db.execute(
                'SELECT node FROM node_promises WHERE revision=? AND platform=? '
                'ORDER BY node', (revision, platform))]
            return tuple(nodes)

    def discard(self, revision):
        if not _valid_name(revision):
            raise ValueError('invalid revision name')
        if self._delivery is not None:
            raise ValueError('delivery_store registries retire revisions instead of discarding them')
        if self._nodes is None:
            with self._db(True) as db:
                if db.execute('SELECT revision FROM active').fetchone() == (revision,):
                    raise Conflict('cannot discard the active revision')
                db.execute('DELETE FROM candidates WHERE revision=?', (revision,))
            return
        with self._db(True) as db:
            active = db.execute('SELECT revision FROM active').fetchone()
            if active is not None and active[0] == revision:
                raise Conflict('cannot discard the active revision')
            if not self._writable(db):
                raise Conflict('drain in progress')
            for platform in [p for (p,) in db.execute(
                    'SELECT platform FROM node_identities WHERE revision=?', (revision,))]:
                db.execute('DELETE FROM node_copies WHERE revision=? AND platform=?',
                           (revision, platform))
                db.execute('DELETE FROM node_promises WHERE revision=? AND platform=?',
                           (revision, platform))
                db.execute('DELETE FROM node_identities WHERE revision=? AND platform=?',
                           (revision, platform))
            drops = self._unreferenced(db)
        self._drop_objects(drops)

    # ------------------------------------------------------------------ #
    # Drain
    # ------------------------------------------------------------------ #
    def _plan_drain(self, node):
        """Simulate the whole evacuation; return ``(moves, relocations)``.

        Every identity touching ``node`` keeps two distinct verified copies
        inside the remaining members, no node exceeds capacity, and at most
        one extra copy spawns beyond the draining node.  The simulation mutates
        per-node occupancy and per-node digest presence exactly as the real
        copies would, so a move only frees space after its target copy exists.
        """
        with self._db(False) as db:
            identities = {(revision, platform): (digest, size) for revision, platform, digest, size
                          in db.execute('SELECT revision,platform,digest,size FROM node_identities')}
            members = self._members(db)
            occupancy = {name: 0 for name in members}
            presence = {name: set() for name in members}
            for name, digest, size in db.execute(
                    "SELECT node,digest,size FROM node_objects WHERE state!='dropped'").fetchall():
                if name in members:
                    occupancy[name] += size
                    presence[name].add(digest)
            copies = {identity: set() for identity in identities}
            for revision, platform, name in db.execute(
                    'SELECT revision,platform,node FROM node_copies').fetchall():
                if (revision, platform) in copies and name in members:
                    copies[(revision, platform)].add(name)
            budget_row = db.execute('SELECT relocations FROM node_drains WHERE node=?',
                                    (node,)).fetchone()
        if node not in members:
            return [], []
        budget = 1 - (budget_row[0] if budget_row else 0)
        remaining = [name for name in members if name != node]
        if len(remaining) < 2:
            raise NoSpace('fewer than two nodes remain')

        def shared_at(name, digest, identity):
            return any(name in copies[other] and identities[other][0] == digest
                       for other in identities if other != identity)

        def holders(digest):
            return [name for name in members if digest in presence[name]]

        def fits(name, digest, size):
            if digest in presence[name]:
                return True
            return occupancy[name] + size <= self._nodes[name][0]

        def reserve(name, digest, size):
            if digest not in presence[name]:
                occupancy[name] += size
                presence[name].add(digest)

        def release(name, digest, size, identity):
            """Remove an identity's copy and drop bytes no one else holds."""
            copies[identity].discard(name)
            if not shared_at(name, digest, identity):
                # No other identity needs this node's object.
                if digest in presence[name]:
                    presence[name].discard(digest)
                    occupancy[name] -= size
                else:
                    # Defensive: already unaccounted for.
                    return

        def target_for(identity, forbidden):
            digest, size = identities[identity]
            best = None
            for name in remaining:
                if name in forbidden or not fits(name, digest, size):
                    continue
                cost = 0 if digest in presence[name] else size
                rank = (cost, occupancy[name], name)
                if best is None or rank < best[0]:
                    best = (rank, name)
            return None if best is None else best[1]

        def relocate():
            """Free capacity by moving one untouched identity's copy."""
            nonlocal budget
            if budget <= 0:
                return False
            for identity in sorted(identities):
                if node in copies[identity] or len(copies[identity]) < 2:
                    continue
                digest, size = identities[identity]
                for source in sorted(copies[identity]):
                    if source == node:
                        continue
                    if shared_at(source, digest, identity):
                        continue
                    for destination in remaining:
                        if destination == source or destination in copies[identity]:
                            continue
                        if not fits(destination, digest, size):
                            continue
                        reserve(destination, digest, size)
                        copies[identity].add(destination)
                        release(source, digest, size, identity)
                        budget -= 1
                        relocations.append((identity, source, destination))
                        return True
            return False

        relocations = []
        moves = []

        for identity in sorted(identities):
            if node not in copies[identity]:
                continue
            digest, size = identities[identity]
            secured = [name for name in copies[identity]
                       if name != node and digest in presence[name]]
            targets = []
            while len(secured) < 2:
                target = target_for(identity, set(secured))
                if target is None:
                    if relocate():
                        continue
                    raise NoSpace('capacity cannot cover the drain')
                reserve(target, digest, size)
                copies[identity].add(target)
                secured.append(target)
                targets.append(target)
            final = {sorted(secured)[0], sorted(secured)[1]}
            # Simulate releasing this identity's draining-node copy and any
            # extra copies beyond the promised two.
            release(node, digest, size, identity)
            for extra in sorted(copies[identity]):
                if extra in final:
                    continue
                release(extra, digest, size, identity)
            moves.append({'identity': identity, 'digest': digest, 'size': size,
                          'targets': targets, 'final': final})
        return moves, relocations

    def _apply_relocation(self, relocation):
        identity, source, destination = relocation
        with self._db(False) as db:
            digest, size = self._identity(db, identity[0], identity[1])
            nodes = self._copy_nodes(db, identity[0], identity[1])
        data = None
        for name in nodes:
            if name == source:
                continue
            with self._db(False) as db:
                row = db.execute('SELECT key,state FROM node_objects WHERE node=? AND digest=?',
                                 (name, digest)).fetchone()
            if row is None or row[1] == 'dropped':
                continue
            try:
                data = self._verify_object(name, row[0], size, digest)
            except OSError:
                continue
            if data is not None:
                break
        if data is None:
            raise Incomplete('no verified copy to relocate')
        self._place(destination, digest, size, data)
        with self._db(True) as db:
            if db.execute('SELECT 1 FROM node_exits WHERE name=?', (destination,)).fetchone():
                raise Conflict('node %s has exited' % destination)
            db.execute('INSERT OR IGNORE INTO node_copies VALUES (?,?,?)',
                       (identity[0], identity[1], destination))
            db.execute('INSERT OR IGNORE INTO node_promises VALUES (?,?,?)',
                       (identity[0], identity[1], destination))
            db.execute('DELETE FROM node_copies WHERE revision=? AND platform=? AND node=?',
                       (identity[0], identity[1], source))
            db.execute('DELETE FROM node_promises WHERE revision=? AND platform=? AND node=?',
                       (identity[0], identity[1], source))
            db.execute('UPDATE node_drains SET relocations=1')
            drops = self._unreferenced(db)
        self._drop_objects(drops)

    def _apply_move(self, node, move):
        identity = move['identity']
        digest, size = move['digest'], move['size']
        with self._db(False) as db:
            source_nodes = self._copy_nodes(db, identity[0], identity[1])
        data = None
        for name in source_nodes:
            if name == node:
                continue
            with self._db(False) as db:
                row = db.execute('SELECT key,state FROM node_objects WHERE node=? AND digest=?',
                                 (name, digest)).fetchone()
            if row is None or row[1] == 'dropped':
                continue
            try:
                data = self._verify_object(name, row[0], size, digest)
            except OSError:
                continue
            if data is not None:
                break
        if data is None:
            raise Incomplete('no verified copy can be moved')
        added = []
        try:
            for target in move['targets']:
                self._place(target, digest, size, data)
                added.append(target)
                with self._db(True) as db:
                    db.execute('INSERT OR IGNORE INTO node_copies VALUES (?,?,?)',
                               (identity[0], identity[1], target))
        except TimeoutError:
            # The receipt is lost, but the bytes may be durable and the
            # object's pending row is kept so a retry reconciles it.
            raise
        except (OSError, NoSpace):
            if len(added) < len(move['targets']):
                drops = []
                with self._db(True) as db:
                    for target in added:
                        db.execute('DELETE FROM node_copies WHERE revision=? AND platform=? '
                                   'AND node=?', (identity[0], identity[1], target))
                    drops.extend(self._unreferenced(db))
                self._drop_objects(drops)
            raise
        drops = []
        with self._db(True) as db:
            db.execute('DELETE FROM node_promises WHERE revision=? AND platform=?',
                       (identity[0], identity[1]))
            for name in sorted(move['final']):
                db.execute('INSERT INTO node_promises VALUES (?,?,?)',
                           (identity[0], identity[1], name))
            for name in self._copy_nodes(db, identity[0], identity[1]):
                if name in move['final']:
                    continue
                db.execute('DELETE FROM node_copies WHERE revision=? AND platform=? AND node=?',
                           (identity[0], identity[1], name))
            drops.extend(self._unreferenced(db))
        self._drop_objects(drops)

    def drain(self, node):
        if self._nodes is None:
            raise ValueError('registry has no storage nodes')
        if not isinstance(node, str) or not _valid_name(node) or node not in self._nodes:
            raise ValueError('unknown node')
        with self._db(True) as db:
            row = db.execute('SELECT done FROM node_drains WHERE node=?', (node,)).fetchone()
            if (row is not None and row[0]) or \
                    db.execute('SELECT 1 FROM node_exits WHERE name=?', (node,)).fetchone():
                return node
            db.execute('INSERT OR IGNORE INTO node_drains VALUES (?,0,0)', (node,))
            self._reconcile_pending(db)
            other = db.execute('SELECT node FROM node_drains WHERE done=0 AND node!=?',
                               (node,)).fetchone()
            if other is not None:
                raise Conflict('drain of %s is already in progress' % other[0])
        try:
            moves, relocations = self._plan_drain(node)
        except NoSpace:
            with self._db(True) as db:
                if db.execute('SELECT relocations FROM node_drains WHERE node=?',
                              (node,)).fetchone() == (0,):
                    db.execute('DELETE FROM node_drains WHERE node=?', (node,))
            raise
        for relocation in relocations:
            self._apply_relocation(relocation)
        for move in moves:
            self._apply_move(node, move)
        drops = []
        with self._db(True) as db:
            self._reconcile_pending(db)
            self._drop_unverifiable_copies(db)
            drops.extend(self._unreferenced(db))
        self._drop_objects(drops)
        with self._db(False) as db:
            remaining = db.execute("SELECT COUNT(*) FROM node_objects WHERE node=? "
                                   "AND state!='dropped'", (node,)).fetchone()[0]
        if remaining:
            raise NoSpace('node still holds objects')
        with self._db(False) as db:
            for revision, platform, digest, size in db.execute(
                    'SELECT revision,platform,digest,size FROM node_identities').fetchall():
                copies = sorted(set(self._copy_nodes(db, revision, platform)))
                if len(copies) < 2:
                    raise Incomplete('identity lacks two distinct copies')
                verified = 0
                for copy in copies:
                    row = db.execute('SELECT key,state FROM node_objects WHERE node=? AND digest=?',
                                     (copy, digest)).fetchone()
                    if row is None or row[1] != 'live':
                        continue
                    try:
                        data = self._verify_object(copy, row[0], size, digest)
                    except Damaged:
                        continue
                    if data is not None:
                        verified += 1
                if verified < 2:
                    raise Incomplete('identity lacks two verified copies')
        with self._db(True) as db:
            db.execute('INSERT OR IGNORE INTO node_exits VALUES (?)', (node,))
            db.execute('UPDATE node_drains SET done=1 WHERE node=?', (node,))
        return node

    def _drop_unverifiable_copies(self, db):
        """Forget copy/promise rows whose object vanished from its node."""
        for revision, platform, digest, size in db.execute(
                'SELECT revision,platform,digest,size FROM node_identities').fetchall():
            for name in self._copy_nodes(db, revision, platform):
                row = db.execute('SELECT state FROM node_objects WHERE node=? AND digest=?',
                                 (name, digest)).fetchone()
                if row is not None and row[0] == 'live':
                    continue
                if row is None or row[0] == 'dropped':
                    db.execute('DELETE FROM node_copies WHERE revision=? AND platform=? AND node=?',
                               (revision, platform, name))
                    db.execute('DELETE FROM node_promises WHERE revision=? AND platform=? AND node=?',
                               (revision, platform, name))

    def _legacy_stage(self, revision, platform, data):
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

    def _legacy_activate(self, revision):
        with self._db(True) as db:
            rows = db.execute('SELECT platform,digest,data FROM candidates WHERE revision=?', (revision,)).fetchall()
            if {platform for platform, _, _ in rows} != self.platforms:
                raise Incomplete('release has missing variants')
            for platform, digest, data in rows:
                if checksum(data) != digest:
                    raise Damaged(platform)
            db.execute('INSERT OR REPLACE INTO active VALUES (1,?)', (revision,))

    def _legacy_fetch(self, platform):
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


# --------------------------------------------------------------------------- #
# Online delivery manifest
# --------------------------------------------------------------------------- #
def _parse_delivery_manifest(manifest):
    """Strictly validate a delivery manifest and return its plain dict.

    The manifest travels through a trusted channel, so structural problems
    raise ``ValueError``; page-byte contradictions discovered later raise
    ``Damaged``.
    """
    if isinstance(manifest, (bytes, bytearray)):
        try:
            document = json.loads(bytes(manifest).decode('utf-8'),
                                  object_pairs_hook=_reject_duplicate_keys)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError('manifest must be a JSON document')
    elif isinstance(manifest, str):
        try:
            document = json.loads(manifest, object_pairs_hook=_reject_duplicate_keys)
        except json.JSONDecodeError:
            raise ValueError('manifest must be a JSON document')
    elif isinstance(manifest, dict):
        document = manifest
    else:
        raise ValueError('manifest must be a JSON object')
    if set(document) != {'id', 'revision', 'platforms'}:
        raise ValueError('manifest has missing or unexpected fields')
    view_id, revision = document['id'], document['revision']
    if not _valid_name(view_id) or not _valid_name(revision):
        raise ValueError('invalid manifest id or revision')
    raw_platforms = document['platforms']
    if not isinstance(raw_platforms, dict) or not 1 <= len(raw_platforms) <= MAX_PLATFORMS:
        raise ValueError('manifest must name 1 to %d platforms' % MAX_PLATFORMS)
    seen = set()
    parsed = {}
    for name, entry in raw_platforms.items():
        if not _valid_name(name) or name in seen:
            raise ValueError('invalid or repeated platform name')
        seen.add(name)
        if not isinstance(entry, dict) or set(entry) != {'size', 'sha256', 'pages'}:
            raise ValueError('each platform entry needs size, sha256 and pages')
        size = entry['size']
        if not isinstance(size, int) or isinstance(size, bool) or not 0 <= size <= ARTIFACT_LIMIT:
            raise ValueError('artifact size out of range')
        digest = entry['sha256']
        if not isinstance(digest, str) or _HEX64.match(digest) is None:
            raise ValueError('artifact sha256 must be 64 lowercase hex characters')
        pages = entry['pages']
        if not isinstance(pages, list):
            raise ValueError('pages must be a list of page digests')
        expected_pages = 0 if size == 0 else (size + PAGE_SIZE - 1) // PAGE_SIZE
        if len(pages) != expected_pages:
            raise ValueError('page count does not match artifact size')
        for index, page_digest in enumerate(pages):
            if not isinstance(page_digest, str) or _HEX64.match(page_digest) is None:
                raise ValueError('page sha256 must be 64 lowercase hex characters')
            expected_length = min(PAGE_SIZE, size - index * PAGE_SIZE)
            if expected_length <= 0:
                raise ValueError('page count does not match artifact size')
        parsed[name] = {'size': size, 'sha256': digest, 'pages': list(pages)}
    return {'id': view_id, 'revision': revision, 'platforms': parsed}


def _reject_duplicate_keys(pairs):
    seen = set()
    for key, _ in pairs:
        if key in seen:
            raise ValueError('duplicate manifest key %r' % key)
        seen.add(key)
    return dict(pairs)


class Receiver:
    """Persistent build-side receiver for one fixed delivery manifest."""

    def __init__(self, path, manifest):
        self.path = path
        self.manifest = _parse_delivery_manifest(manifest)
        self.view_id = self.manifest['id']
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS receiver_policy '
                       '(id INTEGER PRIMARY KEY CHECK(id=1), view_id TEXT, manifest TEXT)')
            stored_manifest = json.dumps(self.manifest, ensure_ascii=False,
                                         separators=(',', ':'))
            db.execute('INSERT OR IGNORE INTO receiver_policy VALUES (1,?,?)',
                       (self.view_id, stored_manifest))
            row = db.execute('SELECT view_id,manifest FROM receiver_policy').fetchone()
            if row[0] != self.view_id or json.loads(row[1]) != self.manifest:
                raise ValueError('receiver storage belongs to a different manifest')
            db.execute('CREATE TABLE IF NOT EXISTS receiver_pages '
                       '(platform TEXT, idx INTEGER, data BLOB NOT NULL, '
                       'PRIMARY KEY(platform,idx))')

    def _entry(self, platform):
        return self.manifest['platforms'].get(platform)

    def accept(self, page):
        if not isinstance(page, (tuple, list)) or len(page) != 4:
            raise ValueError('page must be (id, platform, index, bytes)')
        view_id, platform, index, data = page
        if not _valid_name(view_id) or not _valid_name(platform):
            raise ValueError('invalid view id or platform')
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError('invalid page index')
        if not isinstance(data, bytes):
            raise ValueError('page payload must be bytes')
        if view_id != self.view_id:
            raise Conflict('page belongs to a different delivery view')
        entry = self._entry(platform)
        if entry is None:
            raise ValueError('unknown platform for manifest')
        if index >= len(entry['pages']):
            raise ValueError('page index out of range')
        expected_length = min(PAGE_SIZE, entry['size'] - index * PAGE_SIZE)
        if len(data) != expected_length:
            raise Damaged('page length does not match the manifest')
        page_digest = checksum(data)
        if page_digest != entry['pages'][index]:
            raise Damaged('page digest does not match the manifest')
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            existing = db.execute('SELECT data FROM receiver_pages WHERE platform=? AND idx=?',
                                  (platform, index)).fetchone()
            if existing is not None:
                if bytes(existing[0]) != data:
                    raise Damaged('stored page contradicts the manifest')
            else:
                db.execute('INSERT INTO receiver_pages VALUES (?,?,?)',
                           (platform, index, data))
        return (self.view_id, platform, index, page_digest)

    def fetch(self, platform):
        if not _valid_name(platform):
            raise ValueError('invalid platform')
        entry = self._entry(platform)
        if entry is None:
            raise KeyError(platform)
        with closing(sqlite3.connect(self.path, timeout=3)) as db:
            rows = db.execute('SELECT idx,data FROM receiver_pages WHERE platform=?',
                              (platform,)).fetchall()
        held = {index: bytes(data) for index, data in rows}
        if len(held) != len(entry['pages']):
            raise Incomplete('delivery view is missing pages')
        blob = bytearray()
        for index in range(len(entry['pages'])):
            data = held[index]
            if len(data) != min(PAGE_SIZE, entry['size'] - index * PAGE_SIZE) \
                    or checksum(data) != entry['pages'][index]:
                raise Damaged('stored page contradicts the manifest')
            blob.extend(data)
        result = bytes(blob)
        if len(result) != entry['size'] or checksum(result) != entry['sha256']:
            raise Damaged('assembled artifact fails its manifest digest')
        return Artifact(self.manifest['revision'], entry['sha256'], result)
