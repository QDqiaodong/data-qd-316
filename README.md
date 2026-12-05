# Platform matrix releases

Registry.stage stores immutable bytes and a SHA-256 digest under a revision and platform. Registry.activate switches the active revision in SQLite only after every configured platform is present and verified. Registry.fetch takes an exact platform and reads verified bytes with their release provenance. A failed activation leaves the prior revision in place. Each fetch has its own database snapshot. This store retains staged revisions and does not negotiate a fallback. Each artifact is limited to 1 MiB.

## Run locally

Python 3.9+ and the standard library. The demo stages synthetic bytes for two platform labels in a temporary database.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
```

Expected demonstration output

```text
partial_release=rejected active_before=r1 amd64=amd64-v2 arm64=arm64-v2
```
