from pathlib import Path
from tempfile import TemporaryDirectory

from releases import Incomplete, Registry


PLATFORMS = ('linux/amd64', 'linux/arm64')


def exercise(path):
    registry = Registry(path, PLATFORMS)
    for platform in PLATFORMS:
        registry.stage('r1', platform, ('r1:' + platform).encode())
    registry.activate('r1')
    registry.stage('r2', PLATFORMS[0], b'amd64-v2')
    try:
        registry.activate('r2')
    except Incomplete:
        assert [registry.fetch(p).revision for p in PLATFORMS] == ['r1', 'r1']
    else:
        raise AssertionError('incomplete release activated')
    registry.stage('r2', PLATFORMS[1], b'arm64-v2')
    registry.activate('r2')
    reopened = Registry(path, PLATFORMS)
    return tuple((a.revision, a.data) for a in map(reopened.fetch, PLATFORMS))


if __name__ == '__main__':
    with TemporaryDirectory() as temp:
        assert exercise(Path(temp) / 'registry.db') == (('r2', b'amd64-v2'), ('r2', b'arm64-v2'))
        print('partial_release=rejected active_before=r1 amd64=amd64-v2 arm64=arm64-v2')
