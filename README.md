# Platform matrix releases

Registry.stage stores immutable bytes and a SHA-256 digest under a revision and platform. Registry.activate switches the active revision in SQLite only after every configured platform is present and verified. Registry.fetch takes an exact platform and reads verified bytes with their release provenance. A failed activation leaves the prior revision in place. Each fetch has its own database snapshot. This store retains staged revisions and does not negotiate a fallback. Each artifact is limited to 1 MiB.

## Node-backed copies

`Registry(path, platforms, nodes=nodes)` keeps the catalog (identities,
promised replicas and drain progress) in SQLite but stores persistent artifact
bytes only on 3-5 independent nodes. `nodes` is `{name: (capacity_bytes,
driver)}`; a driver implements `read(key)` (returning bytes or raising
`KeyError` when absent), `put(key, data)` (one atomic durable write, maybe
losing its receipt with `TimeoutError`) and `drop(key)` (idempotent). Capacity
counts every persistent object on the node, including temporarily unacknowledged
ones, and is re-checked from the drivers on reopen.

`stage(revision, platform, data, copies=None)` writes two byte-verified
complete copies on distinct writable nodes, chosen by `copies` or by the
registry. Identical bytes at two identities may share one node's stored object.
`replicas(revision, platform)` reports the two promised nodes. `activate`
re-quires the full matrix and verifies a copy of each artifact before switching
the read pointer. `fetch(platform)` returns the active revision's bytes from any
one verified copy, even while another copy is unreadable or corrupt; only when
both fail does it raise `Damaged` (any checksum mismatch) or `Incomplete` (no
readable copy). `discard(revision)` deletes every identity of a non-active
revision and frees unreferenced bytes.

`drain(node)` evacuates a node before it fills up and removes it from the
writable membership: no new objects go there, reads and deletes still work, and
every retained identity leaves with two verified copies on distinct remaining
nodes. At most one extra copy of an identity wholly elsewhere may be relocated
to make room. When capacity cannot be found it raises `NoSpace` and leaves
capacities, membership and promises untouched. A drain interrupted by a lost
`TimeoutError` receipt resumes after reopening with the same nodes (and fresh
drivers over the same storage), reconciling pending writes from the durable
bytes without double counting. Until it completes, reads and `replicas` keep
working while other writers get `Conflict`.

## Online build delivery (single exclusive store)

`Registry(path, platforms, delivery_store=(capacity, driver))` adds an online
delivery mode over one exclusive content-addressed store. The driver still
implements node-style `read(key)`, atomic `put(key, bytes)` and idempotent
`drop(key)`, but both writes and deletes may durably succeed and then raise
`TimeoutError` (a lost receipt). The catalog lives in SQLite; no artifact bytes
ever do. Staged artifacts are kept only as their 4096-byte pages, so the sum of
the real stored bytes never exceeds `capacity`. A staging that cannot fit raises
`NoSpace` and leaves every existing byte untouched. Limits match the node mode:
1 MiB per artifact (empty allowed), at most 6 platforms, 8 staged identities and
4 open delivery views. The legacy constructors keep their original contracts.

`stage/activate/fetch` keep artifact identity, full-matrix verification and the
active read endpoint. `begin_delivery()` fixes the currently active matrix and
returns a JSON-round-trippable manifest with `id`, `revision` and `platforms`,
where each platform maps to `{"size", "sha256", "pages"}`; `pages` is the ordered
list of SHA-256 digests of the 4096-byte pages (the tail page keeps its real
length; an empty artifact has no pages).

`read_page(id, platform, index)` returns `(id, platform, index, bytes)` for an
unacknowledged, verified page; an acknowledged page raises `Conflict`.
`ack_page((id, platform, index, sha256))` takes the builder's durable receipt,
checks the full identity and the page digest, and is idempotent; one receipt
acknowledges one page of one view. `close_delivery(id)` ends a view and releases
its reservations. Unknown views or the absence of an active revision raise
`Incomplete`, bad arguments or page coordinates raise `ValueError`, and a digest
mismatch raises `Damaged`.

`Receiver(path, manifest)` is the independent persistent builder. `accept(page)`
checks the view, position, length and page digest against the fixed manifest:
the wrong view is `Conflict`, bad bytes are `Damaged`, and out-of-order or
reopened transfers are supported, with a repeated page returning the same
persistent receipt. Bad pages never count toward progress. `fetch(platform)`
returns the original revision's `Artifact` only once the whole view is complete
and verified, otherwise `Incomplete`; an unknown platform raises `KeyError`.

`retire(revision)` retires a non-active revision (the active one raises
`Conflict`; retrying a completed retirement succeeds). Once retirement begins the
revision can never be activated or staged again, and other modifications to it
raise `Conflict` until the resumable job finishes. On success its body bytes are
reclaimed, keeping only the bytes still needed by pages some open view has not
acknowledged; later acks and view closes reclaim anything that has become
useless. Unacknowledged pages stay readable throughout, and active reads never
wait for a storage write or delete. A lost storage receipt propagates unchanged;
reopening and retrying continues the same retirement without orphaned occupancy.
A retired revision whose name no open view references can be reused.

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
