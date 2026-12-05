"""Activate a complete platform matrix and resolve verified artifact bytes."""
import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass


class Incomplete(ValueError):
    pass


class Damaged(ValueError):
    pass


@dataclass(frozen=True)
class Artifact:
    revision: str
    digest: str
    data: bytes


def checksum(data):
    return hashlib.sha256(data).hexdigest()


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
