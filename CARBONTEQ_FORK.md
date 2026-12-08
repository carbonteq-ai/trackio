# CarbonTeq AI Trackio fork

This repository is an additive fork of
[`gradio-app/trackio`](https://github.com/gradio-app/trackio). It preserves the
Trackio Python package, HTTP API, SQLite-compatible and Parquet persistence,
artifacts, and the existing UI while adding platform-specific observability
integrations.

## Python distribution

CarbonTeq publishes the fork as `carbonteq-trackio` while preserving the
`trackio` import package and `trackio` console command. The current published
fork release is `0.31.5.post13`, derived from upstream Trackio `0.31.5`; the
latest development release is `0.31.5.post14.dev36` (tag
`carbonteq-v0.31.5.post14.dev36`).
Post-release numbers advance when CarbonTeq publishes additional fork changes
without moving the upstream base.

Framework packages must depend on `carbonteq-trackio`, not the upstream-owned
`trackio` distribution and not a transitive Git URL. Self-deployed Trackio
Spaces use the same CarbonTeq distribution identity so the deployed runtime
retains the fork's storage, trace, and query behavior.

## Dependency bounds for vLLM v0.35 consumers (`0.31.5.post14.dev36`)

`0.31.5.post14.dev36` is dev35 (`83663d4a`) with two dependency bounds raised
to upstream's: `huggingface-hub<3` (was `<2`) and `pillow<14` (was `<13`).
Posttrain 0.5.0 installs Trackio beside the CarbonTeq vLLM v0.35 fork, which
requires `huggingface-hub>=2` and `pillow>=13`. No code changes and no schema
migration. Unit and integration tests pass with huggingface-hub 2.6.0 and
pillow 13.0.0 (542 passed); the two failures are environmental and also fail
on dev35: `test_gpu_hardware` needs the `gpu` extra and a GPU, and
`test_sqlite_storage_runs_doris_sql_with_the_provided_functions` expects a
`QUANTILE` SQLite function. The `mcp` extra keeps `mcp<2`; Posttrain does not
install it.

## Bounded run reads for Observatory (`0.31.5.post14.dev35`)

`0.31.5.post14.dev35` is built on dev34 (tag `carbonteq-v0.31.5.post14.dev34`,
commit `29815340`, the version the shared server runs). It needs no schema
migration; Doris stays at schema version 6. Both changes remove reads that
grew with the size of a run rather than with what the caller asked for.

- `get_run_artifacts` returns each linked version's `description`, `metadata`
  and `manifest_digest` from the join it already performs (both engines).
  `Api` `Run.artifacts()` uses those fields when present and reads one
  manifest per artifact only from an older server that omits them. A 2.6B
  training run with 144 linked artifacts went from 145 requests (13.7 s) to
  one (0.07 s) against the production database, with identical output.
- Doris `get_trace_steps` counts rows per step with one `GROUP BY` instead of
  reading every trace's transcript and payload (about 650 KB per Verifiers
  trace) and counting in Python; SQLite already counted in SQL. The same run's
  4,480 traces count in 0.08 s.

Considered and not taken: storing a compact per-trace summary column so
summary pages skip the full payload. It needs a schema-version-7 migration,
so it waits until reads that cannot use indexed fact columns still prove too
slow.

Regression tests: `tests/unit/test_artifact_server.py`
(`test_run_artifacts_carry_manifest_fields_so_readers_need_one_request`,
`test_run_artifacts_read_manifests_from_servers_without_manifest_fields`),
`tests/unit/test_doris_trace_steps.py`, and the SQLite stand-in for Doris SQL in
`tests/unit/test_run_purge_shared_artifacts.py`. The read paths were checked
read-only against the production database from a local dev35 server
(2026-10-06). Validate with `uv run --frozen --extra dev --extra spaces python
-m pytest -q tests/unit` (the GPU hardware test needs a GPU and `--extra gpu`).

## Run purge with shared artifact versions (`0.31.5.post14.dev34`)

`0.31.5.post14.dev34` is built on dev33 (tag `carbonteq-v0.31.5.post14.dev33`,
commit `68222ffd`, the version the shared server runs since its environment
metrics deployment). It needs no schema migration; Doris stays at schema
version 6.

- Identical artifact content logged by several runs is one shared version (the
  version id is keyed by project, name, and manifest digest) with an output
  link per run. The run purge preview used to mark such a version for deletion
  because it only counted input links as dependents, and the storage apply then
  refused it ("Trackio artifact purge set still has consumers") after it had
  already deleted the selected run's metrics, configs, traces, and links. The
  run disappeared, its other versions were left linked to no run, and the
  purge could neither be repeated nor finished. Now `run_purge_summary` reads
  every link on each version (`get_artifact_version_links` on both engines),
  retains a version that an unselected run also produced
  (`retained_by_run_ids`, `delete: false`, not a blocker), and blocks on an
  unselected consumer only when no unselected producer survives.
- Both engines validate the whole artifact deletion set (every version exists
  and only the purged runs link it) before the first delete. Doris has no
  multi-table transaction, so it deletes artifact versions first and the rows
  that make a run exist (its links, then its metrics) last; an interrupted
  purge leaves the run visible to a fresh preview.
- `get_run_purge_plan` and `purge_runs` accept `allow_absent`. With it, a
  selected run that no longer exists is reported in `absent_run_ids` (and the
  receipt's `already_absent_provider_run_ids`) instead of blocking, so a caller
  that knows it started the deletion can finish it. Without it, an absent run
  still blocks.
- `get_unreferenced_artifact_purge_plan(project, metadata)` and
  `purge_unreferenced_artifacts(project, metadata, plan_digest)` preview and
  delete artifact versions that no run links (input or output) and whose
  producer no longer exists, selected by exact metadata values (Posttrain
  passes its `project_id` and `run_id`). The apply is digest-bound and
  re-checks that nothing links the versions; CAS blobs no retained manifest
  references are deleted afterwards. The remote client exposes
  `run_purge_plan(..., allow_absent=)`, `purge_runs(..., allow_absent=)`,
  `unreferenced_artifact_purge_plan`, and `purge_unreferenced_artifacts`;
  `allow_absent` is sent only when set, so ordinary previews still work against
  older servers.

Regression tests: `tests/unit/test_run_purge_shared_artifacts.py` (SQLite and
the SQLite stand-in for Doris SQL),
`tests/unit/test_local_server_api.py::test_remote_client_finishes_an_interrupted_purge_and_its_leftover_versions`,
and, against an isolated Doris database,
`tests/integration/test_doris_storage.py::test_run_purge_retains_shared_versions_and_sweeps_leftovers_on_real_doris`
(13 passed on `trackio_candidate`, schema version 6, on 2026-10-05).
Validate with `uv run --frozen --extra dev --extra spaces --extra gpu python -m
pytest -q tests/unit` and, against an isolated Doris database,
`python -m pytest -q tests/integration/test_doris_storage.py`.

## Current extension

`0.31.5.post14.dev33` is an unreleased candidate built on dev32 (tag
`carbonteq-v0.31.5.post14.dev32`, published). It adds one change:

- **Environment metrics.** A source projection (`verifiers.trace`) may supply
  `environment_metrics`: the environment's own numeric per-episode diagnostics
  (an agent benchmark's tool mistakes, empty results, unknown ids, and so on).
  The environment chooses the names (at most 256 characters) and their meaning;
  Trackio stores finite numbers and never interprets them. Both engines keep
  one row per trace, projection and name in the new table
  `trace_environment_metrics(project_id, trace_id, projection_id, name, run_id,
  value)` (SQLite: `trace_id, run_id, projection_id, name, value`, cascading
  with the trace). The single and batch fact upserts write it, a newer
  projection replaces a trace's rows, and `delete_run`, `purge_runs` and
  `delete_project` remove them. The metrics enter the projection identity only
  when supplied, so projections without them keep the ids they already have; an
  enrichment (algorithm) update may not supply them. `project_sql` exposes the
  logical table `trace_environment_metrics(run_id, trace_type, external_id,
  name, value)`, which shows only each trace's current projection and joins to
  `traces` on `run_id`, `trace_type` and `external_id`. Doris moves to schema
  version 6 with one explicit, backup-gated step,
  `trackio storage migrate-doris --to 6`, whose only statement is
  `CREATE TABLE IF NOT EXISTS trace_environment_metrics` (unique key on
  project, trace, projection and name; inverted index on `run_id`). A dev33
  server refuses a v5 database, and a dev32-or-older server refuses a v6
  database at startup, so migrate and switch the server in one maintenance step.
  SQLite and Turso create the table on open. Existing facts have no metrics
  until the producer re-projects them. The same change closes a leak: Doris
  `delete_run`, `purge_runs` and `delete_project` never removed
  `trace_reward_components` rows, so deleted runs left orphaned component rows;
  they now remove those too. Regression tests:
  `tests/unit/test_trace.py::test_environment_metrics_are_stored_per_trace_and_replaced_by_a_new_projection`,
  `tests/unit/test_trace.py::test_projections_without_environment_metrics_keep_their_identity`,
  `tests/unit/test_trace.py::test_environment_metrics_round_trip_through_the_server_payload`,
  `tests/unit/test_trace.py::test_environment_metrics_must_be_finite_numbers_with_bounded_names`,
  `tests/unit/test_trace.py::test_an_enrichment_cannot_supply_environment_metrics`,
  `tests/unit/test_trace.py::test_project_sql_scopes_environment_metrics_to_the_project_on_doris`,
  `tests/unit/test_doris_schema.py::test_version_six_adds_the_trace_environment_metrics_table`,
  `tests/unit/test_doris_schema.py::test_version_five_migration_skips_an_existing_column_and_records_the_version`,
  `tests/unit/test_run_notes.py::test_doris_run_deletion_removes_per_trace_reward_components_and_environment_metrics`,
  and, against an isolated Doris database (2026-10-02, the database dropped
  afterwards), `tests/integration/test_doris_storage.py::test_environment_metrics_on_real_doris`
  plus the real version 5 to 6 migration, which applied its single statement and
  recorded version 6.

### dev32 (published)

`0.31.5.post14.dev32` is built on dev31 (tag
`carbonteq-v0.31.5.post14.dev31`). It adds two changes:

- `episode_ending` is a trace-fact dimension. A producer may label how each
  episode ended with bounded text (at most 128 characters; Posttrain uses
  labels such as `completed`, `turn_limit`, `reply_token_limit` and
  `context_rejected`, but Trackio does not interpret them). Both engines store
  it in the nullable column `fact_episode_ending`, written by the single and
  batch fact upserts, grouped and filtered by `TraceFactsQuery` and
  `TracePayloadQuery`, and exposed by `project_sql` in the logical `traces`
  table. SQLite and Turso add the column on open. Doris moves to schema
  version 5 with one explicit, backup-gated step,
  `trackio storage migrate-doris --to 5`, whose only statement is
  `ALTER TABLE traces ADD COLUMN fact_episode_ending VARCHAR(128) NULL`
  (skipped when the column already exists). A dev32 server refuses a v4
  database, and a dev31-or-older server refuses a v5 database at startup, so
  migrate and switch the server in one maintenance step. Existing facts keep a
  null ending until the producer re-projects them; native traces are not
  rewritten. Regression tests:
  `tests/unit/test_trace.py::test_episode_ending_is_a_materialized_fact_dimension`,
  `tests/unit/test_trace.py::test_episode_ending_dimension_must_be_bounded_text`,
  `tests/unit/test_doris_schema.py::test_version_five_adds_the_episode_ending_fact_column`,
  `tests/unit/test_doris_schema.py::test_version_five_migration_skips_an_existing_column_and_records_the_version`,
  and, against an isolated Doris database,
  `tests/integration/test_doris_storage.py::test_episode_ending_fact_dimension_on_real_doris`.
- Artifact version commits keep retrying while the server is slow. The commit
  is keyed by manifest digest, so repeating it returns the committed version.
  The client used to give up after four 60-second attempts, and a 150-update
  training run failed at the end although the server had committed every
  artifact. The commit now has a 300-second read window (also when the
  endpoint name carries its leading slash), retries transient failures with
  growing waits until a 30-minute deadline, reports retries at a bounded rate,
  and counts them as progress so the artifact flush does not time out
  meanwhile. The delta is in `trackio/remote_client.py` and `trackio/run.py`;
  the regression tests are in `tests/unit/test_remote_delivery.py`.

Both the server (schema, fact writes, queries) and producing clients (the
dimension name is validated client-side, and the artifact-commit retry is a
client change) must be upgraded to use `episode_ending`.

`0.31.5.post14.dev31` is a published prerelease candidate tagged
`carbonteq-v0.31.5.post14.dev31` at immutable fork commit
`6f292fe247eed46e6c8d0a5507205b6b9d830d97`. Its retained wheel is SHA-256
`4980ee67e56788c3a0755df2fe2eaacce8a95884b46a82403b0161990fa082d1` and sdist is
SHA-256 `7ce09dc7b5cbc956ad005cc31501307a9d3732459ff6c7f50d3f4f1402bb5121`;
both were published unchanged to `carbonteq/dev` by Posttrain workflow
`36293308911`. It retains dev30's behavior and makes remote delivery reliable
for long training runs; only clients need upgrading, and no schema change is
required.

- Logs (metrics and traces) go to `/bulk_log` in requests of at most 8 MB
  (`LOG_DELIVERY_MAX_BYTES`), both when sent live and when the local buffer is
  flushed; the unsent remainder of a failed request is kept, and each failing
  route is reported with its error at most once a minute. Before, the buffer
  was resent as one request that grew with every failure; behind the Cloudflare
  edge (body and 100-second limits) it never succeeded, and whatever was still
  buffered was lost when the process exited. A 150-update Posttrain run lost
  7,546 of its 11,876 traces this way.
- Direct multipart uploads reopen their session, which signs the parts again,
  at half the URL lifetime and once more when storage refuses a part with 403.
  Before, every part was signed once for 15 minutes and a 3.8 GB upload failed
  on part 418.
- Artifact queue and drain timeouts bound a stall (no part uploaded for that
  long), not the whole wait, so a large upload on a slow link completes.

The regression tests are `tests/unit/test_remote_delivery.py`.

`0.31.5.post14.dev30` is a published prerelease candidate tagged
`carbonteq-v0.31.5.post14.dev30` at immutable fork commit
`60e1306ebb406ea33776d40c7cf79ad5010f58a2`. Its retained wheel is
SHA-256 `606c10633bedcaab210565f5b77f3d595db00e2a1ba44471c16583aa9fe85859`
and sdist is SHA-256
`9beacecc5c5a6773350348a4d2b93ad714d68b54a68c37f1fbae9c9d9ac8b832`; both were
published unchanged to `carbonteq/dev` by Posttrain workflow `36289612769`, and
it serves the shared Trackio since 2026-09-27. It retains dev29's behavior
and replaces trace facts with set-oriented Doris writes: a batch fact write now
applies every source projection whose id changes with one reward-component
insert and one `UPDATE` for the page, not a `SELECT`, insert and `UPDATE` per
trace; unchanged projections are skipped and algorithm projections keep the
single-row path. On a merge-on-write unique-key table an `UPDATE` rewrites the
whole row, payload included, so re-projecting a run with a new fact calculator
cost 0.17 s per trace on the test database and about 0.38 s on the shared
server; the set-oriented path took 0.005 s per trace on 100 real rows. Results
are unchanged; no schema change; only the server needs upgrading. The delta is
in `DorisStorage.upsert_trace_facts_batch`; the regression test is
`tests/integration/test_doris_storage.py::test_batch_fact_replacement_is_set_oriented_and_exact_on_real_doris`,
which passed with the rest of that file (10 tests) against the test database
`trackio_candidate` on 2026-09-27.

`0.31.5.post14.dev29` is a published prerelease candidate tagged
`carbonteq-v0.31.5.post14.dev29` at immutable fork commit
`6b6c87ecca4ffb6cf617045ca53197aecbcbec18`. Its retained wheel is
SHA-256 `594084ca863a8f4aa686d59e3b005248a6a3b865d25ff910bf73fbe227c9b01d`
and sdist is SHA-256
`33a4b4d48fbb5b432eb8ce34f5993e24520a69f69c19ea9b9ec3cb8d5584a81f`; both were
published unchanged to `carbonteq/dev` by Posttrain workflow `36285539613`.
It retains dev28's storage,
trace-fact, payload-aggregate, inbox and run-note behavior and adds read-only
project SQL: `project_sql(project, sql, max_rows, timeout_seconds)`, served by
`/project_sql`, exposed as `Api.project_sql` and advertised by the
`project_sql` capability. See "Project SQL" below. It adds the runtime
dependency `sqlglot>=30.19,<31`. No Doris schema change is required; the
server and any client that calls the new query must be upgraded.

`0.31.5.post14.dev28` is a published prerelease candidate tagged
`carbonteq-v0.31.5.post14.dev28` at immutable fork commit
`144ed40c4554839b3764a2a53db000ac4f9c8bc6`. Its retained wheel is
SHA-256 `e16e312ccd4bf1689a23c9a261098f685dcc0caa296248155d17af55175c008b`
and sdist is SHA-256
`0ff6c87bf04ea7c5d762c8bd4121e6bc47df9bf07670f5ce3fe9c8a7bc043815`; both were
published unchanged to `carbonteq/dev` by Posttrain workflow `36279734325`.
It retains dev27's storage, trace-fact, payload-aggregate and inbox behavior
and adds revisioned Markdown run notes: a `run_notes` table on SQLite/Turso and Doris, five server
endpoints, and matching `Api` client methods. See "Run notes" below. Doris
moves to schema version 4, which requires the explicit, backup-gated
`trackio storage migrate-doris --to 4` before a dev28 server starts against an
existing Doris database. The server and any client that reads or writes notes
must be upgraded; other clients are unaffected.

`0.31.5.post14.dev27` retains dev26's storage, trace-fact and inbox behavior and
adds a read-only payload aggregate query: `Run.aggregate_trace_payload`,
served by `get_trace_payload_aggregates`. See "Trace payload aggregates" below.
No Doris schema change is required; the server and any client that calls the
new query must be upgraded.

`0.31.5.post14.dev26` is a published prerelease candidate tagged
`carbonteq-v0.31.5.post14.dev26` at immutable fork commit
`5593ef84865c1ab134ed24ac2534f6c018027052`. Its retained wheel is
SHA-256 `c4ecb89aed2f6620b93ddd4d20d2cfbfb364d75dd6b0f6c73fc8b50e9d2ef64f`
and sdist is SHA-256
`a4b791c82542c977432c448da2ee115676098510ed93b94806bfdfe4419b8af1`; both were
published unchanged to `carbonteq/dev` by Posttrain workflow `36057501387`.
This candidate retains dev25's trace-fact schema and query behavior and adds
server inbox failure isolation: a claimed importer batch that fails for a
non-outage reason is re-imported fragment by fragment, and a fragment that can
never be stored is moved to `inbox-dead-letter/` with an error sidecar instead
of blocking every healthy fragment claimed with it. See "Inbox failure
isolation" below. It adds the server settings `TRACKIO_INBOX_RETRY_MAX_AGE`
(default 86400), `TRACKIO_INBOX_RETRY_MAX_BACKOFF` (default 300), and
`TRACKIO_DORIS_MAX_STRING_BYTES` (default 10485760). No Doris schema change or
client contract change is required; only the Trackio server must be upgraded.

`0.31.5.post14.dev25` is a published prerelease candidate tagged
`carbonteq-v0.31.5.post14.dev25` at immutable fork commit
`bb40b7e333b7f74f4cf6923e3ff6030255ed746d`. Its retained wheel is
SHA-256 `a349d7cb5848865255019204fc2c1cc538d12164bda634a5360c2a9ff52a0f90`
and sdist is SHA-256
`72091a9064cbd0e1ba171bfbb080d16abf83798a32af85deca8bd98c01c59b61`.
This candidate adds exact `task_id` and `prompt_group_id` scalar
dimensions to materialized trace facts and exposes `sum_squares` for finite
numeric measures. SQLite and Doris aggregate these columns directly; callers
can compute complete prompt-group reward mean and population standard deviation
without loading native traces. Doris schema v3 is an explicit v2-to-v3 migration
that adds nullable columns and inverted indexes on run and prompt-group identity.
Existing Doris segments require a separate `BUILD INDEX` operation after the
index definitions are created; verify its completion before claiming indexed
historical reads. Existing source facts remain replayable but need a producer
reprojection/backfill to populate the new dimensions. Native traces are not
rewritten.
The delta is in `trackio/trace_facts.py`, `trackio/sqlite_storage.py`,
`trackio/doris_storage.py`, and `trackio/doris_schema.py`, with regression tests
in `tests/unit/test_trace.py`, `tests/unit/test_doris_schema.py`, and
`tests/integration/test_doris_storage.py`. The generic contract is intentionally
limited to bounded scalar identifiers and finite numeric moments; it does not
interpret Posttrain task semantics. Rebase review must retain the explicit
Doris migration, SQLite additive-column path, and identical aggregate coverage
on both engines. Validate with `python -m pytest -q tests/unit` and, against an
isolated Doris database, `python -m pytest -q
tests/integration/test_doris_storage.py::test_prompt_group_fact_moments_on_real_doris`.

`0.31.5.post14.dev24` retains the dev23 multipart retry behavior and imports
Hugging Face Hub commit operations through the package's public API. This
keeps the Trackio client importable with Hub 1.31 and later after the private
`huggingface_hub.hf_api.CommitOperationAdd` re-export was removed.

`0.31.5.post14.dev23` retains the dev21 bounded-finalization behavior and adds
bounded retry for idempotent direct multipart control-plane operations. A
transient network or HTTP 5xx response while creating a session,
acknowledging an uploaded part, or completing an upload no longer forces the
producer to regenerate the artifact or restart the entire job. In particular,
retrying an acknowledgment does not upload the already accepted object-store
part again.

`0.31.5.post14.dev22` is permanently unusable: its distribution metadata was
dev22 while `trackio.__version__` remained dev21. The development-index
clean-install gate detected the skew, and no framework lock may consume it.

`0.31.5.post14.dev21` makes background artifact publication safe for training
finalization. A caller may wait a bounded time for one queue slot rather than
draining every active publication, and the run-level finalization timeout is
explicit with a 600-second default. Remote presence checks, missing-blob
uploads, and manifest commits are serialized per run because the underlying
remote client is already serialized; closing that wider transaction prevents
overlapping checkpoint and adapter manifests from uploading the same absent
content-addressed blob twice. LoRA model and checkpoint semantics remain owned
by the training client: Trackio stores their manifests and deduplicates shared
file digests without merging their distinct lineage and recovery roles.

`trackio.VerifiersTrace` stores a queryable display projection alongside the
complete JSON-safe Verifiers trace record. Native Verifiers `traces.jsonl`
remains authoritative. Trackio is an idempotent, query-optimized copy keyed by
`(run_id, trace_type, external_id)`.

The existing `trackio.Trace` type and trace UI are unchanged. Verifiers traces
have a separate `/verifiers` workspace because a rollout is a graph with
branches, rewards, model calls, tools, phase timing, and environment errors—not
just a conversation. The Verifiers UI renders structured projections and links
each rollout to its producing experiment; it never displays the raw payload.
For an evaluation run, it also joins the selected rollout to the run's aggregate
`eval/*` metrics so per-rollout evidence and overall results remain distinct but
visible together.

The bundled dashboard uses the secure Vega 6 dependency line (`vega` 6.3.1,
`vega-lite` 6.4.3, and `vega-embed` 7.1.0). Trackio emits Vega-Lite v6 schemas,
keeps the canvas renderer explicit across the Embed 7 default-renderer change,
and escapes dashboard-generated axis-label lookup expressions before Vega
parses them. Frontend release gates include a production dependency audit,
representative hostile-label compilation/execution, the complete frontend test
suite, and a reproducible wheel build containing the generated dashboard. This
upgrade closes `GHSA-7f2v-3qq3-vvjf` in Vega expressions and
`GHSA-m9rg-mr6g-75gm` in `vega-functions`; the lock also carries patched
Svelte, Vite, and Vitest releases and both full and production-only audits must
remain at zero.

The self-hosted artifact API supports bounded, resumable uploads for model-sized
blobs. When `TRACKIO_ARTIFACT_STORAGE_BACKEND=s3`, the client negotiates a
multipart session and uploads each part directly to short-lived presigned URLs
for the configured S3-compatible endpoint; Trackio receives only part ETags,
completes the provider upload, streams the finished object once to verify its
size and SHA-256, and commits an artifact version only after that verification.
The configured endpoint must be reachable by the producing client (it may be
AWS S3, RustFS, MinIO, or another S3-compatible service). Deployments where
the server uses a private provider address can set
`TRACKIO_ARTIFACT_S3_PRESIGN_ENDPOINT` to the worker-reachable address used
only for signed URLs. With the default
`local` backend, or against an older server, the client uses the bounded
server-side compatibility path; legacy whole-file uploads remain capped at
32 MiB instead of buffering larger files in server memory.

Incomplete upload sessions are project-scoped staging state. Cleanup reports
reclaimable bytes in dry-run mode and expires only incomplete, aged sessions.
Completed content-addressed blobs and artifact versions are not eligible for
session cleanup.

The unreleased compatibility repair also routes the older server-side
resumable completion endpoint through the configured artifact store. This is
required while post8 clients coexist with an S3-backed post10 server: the
legacy endpoint must not write a verified blob only to the historical local
CAS and then let the manifest authority look for it in S3. Completed legacy
sessions recover an existing verified local-CAS blob into the configured store
before returning success. Publication and deployment remain open gates.

The same release repairs stale upload receipts in both direct multipart and
server-side resumable paths. A completed session is no longer treated as proof
that its content-addressed object still exists: Trackio checks the configured
store before returning the completed receipt and restarts the upload when
retention or migration removed the blob. This prevents an artifact producer
from skipping the upload and then failing completion or manifest commit.

The intended distribution for these compatibility and importer changes is
`carbonteq-trackio==0.31.5.post11`. It remains a candidate until the exact
commit, wheel hashes, deployment, direct-upload canary, and Doris backlog
readback are recorded.

`0.31.5.post12` adds an opt-in bounded background artifact publication path to
the client. `Run.log_artifact(..., background=True)` queues work on a per-run
executor, returns an artifact with a stable submission id and explicit state,
and `Run.flush_artifacts()` drains committed identities before run finalization.
The synchronous API remains the default and old callers continue to work.
The Posttrain adapter uses this option only when the installed client exposes
it, preserving a short compatibility window for older images.

`0.31.5.post13` also keeps bounded trace listings analytically useful without
returning transcript or tool-call bodies. For native Verifiers records,
`include_payload=false` derives latency, prompt/completion/reasoning usage,
model-call count, and tool-call count from the complete stored record, then
returns only those safe scalar summaries. This repairs historical Observatory
rows whose full detail had timing and token evidence while their paged summary
showed it as missing.

## Project SQL (`0.31.5.post14.dev29`)

Published as prerelease `0.31.5.post14.dev29` from branch `codex/run-notes`.
Deployment to the shared Trackio server is a separate operational gate.

`project_sql(project, sql, max_rows=None, timeout_seconds=None)` runs one
read-only Doris SQL statement over one project's data and returns `engine`,
`columns`, `rows` and `truncated`. The statement is written against logical
tables that look the same on both engines:

- `metric_rows(run_id, run_name, step, timestamp, metrics)`: one row per
  logged batch; `metrics` is the JSON object of logged values.
- `run_configs(run_id, run_name, config, created_at)`: `config` is JSON.
- `traces(run_id, run_name, step, timestamp, trace_type, external_id,
  metadata, fact_*)`: the materialized trace facts are columns (`fact_state`
  through `fact_algorithm_reward`); the native payload is not exposed.
- `run_notes(note_id, revision, scope, run_id, run_name, kind, title, body_md,
  source, created_at, revised_at, deleted)`: every revision of every note.

Behavior that must survive an upstream merge:

- The statement is parsed with sqlglot in the Doris dialect. It must be
  exactly one query (`SELECT`, optionally with `WITH`) whose table references
  are the logical tables or its own CTEs. Qualified names, unknown tables,
  table functions, `SELECT ... INTO`, and a CTE that reuses a logical table
  name are refused with `ProjectSqlError` (a `ValueError`) naming the reason.
- Every logical table the statement reads is prepended as a CTE over the base
  table. On Doris that CTE is `SELECT <columns> FROM <database>.<base> WHERE
  project_id = '<project>'`, so the statement cannot see another project's
  rows. On SQLite storage the base table is qualified as `main.<base>`, so the
  logical `traces` and `run_notes` do not resolve to themselves.
- `max_rows` defaults to 10000 and must be 1 to 100000; `timeout_seconds`
  defaults to 10 and must be above 0 and at most 120. One extra row is fetched
  to report `truncated`. Decimals, dates, bytes and non-finite floats are
  normalized to JSON-safe values.
- Doris: the statement runs on a pooled connection with the session
  `query_timeout` set to the rounded-up timeout and restored afterwards; a
  PyMySQL error is re-raised as `ProjectSqlError`.
- SQLite/Turso: the statement is translated to SQLite with sqlglot and run on a
  read-only connection under the existing query authorizer, with a progress
  handler enforcing the timeout. Doris stand-ins are registered for
  `json_extract_double`, `json_extract_bigint`, `json_extract_int`,
  `json_extract_string`, `json_extract_bool`, `max_by`, `min_by`,
  `stddev_samp`, `stddev`, `percentile` and `unix_timestamp`; JSON paths follow
  Doris quoting (`$."train/rl/entropy"`, `$.a.b[1].c`). Any other function
  missing on SQLite is refused by name together with the provided list.
- Server: `/project_sql` is an unauthenticated read like other reads; invalid
  statements are `TrackioAPIError` (HTTP 400). Client: `Api.project_sql` calls
  the server, or local `SQLiteStorage` without a server, and
  `Api.capabilities()["project_sql"]` is `True`. The older SQLite-only
  `query_project` is unchanged and still refused on Doris.

The delta is in `trackio/project_sql.py`, `trackio/doris_storage.py`,
`trackio/sqlite_storage.py`, `trackio/server.py`, `trackio/api.py` and
`pyproject.toml`/`uv.lock` (the `sqlglot>=30.19,<31` runtime dependency).
Regression tests are `tests/unit/test_project_sql.py` (validation, Doris
scoping and timeout set/restore against a fake connection, SQLite execution
with the stand-in functions, refusals, truncation, JSON path quoting, logical
tables named like base tables, `unix_timestamp`, and the local `Api` round
trip), the capability case in `tests/unit/test_api_reads.py`, and
`tests/integration/test_doris_storage.py::test_project_sql_is_scoped_read_only_and_uses_doris_functions`,
which passed against a real Doris (the test database `trackio_candidate`,
after its backup-gated migration to schema version 4) on 2026-09-27, together
with the run-note and other real-Doris tests.
Validate with `uv run python -m pytest -q tests/unit/test_project_sql.py` and
then `uv run python -m pytest -q tests/unit` under the default engine and with
`TRACKIO_DATABASE_ENGINE=sqlite`.

## Run notes (`0.31.5.post14.dev28`)

Released as the `0.31.5.post14.dev28` prerelease candidate from branch
`codex/run-notes`. Deployment to the shared Trackio server and the Doris
v3-to-v4 migration are separate operational gates.

A run note is Markdown attached to one run (`scope = 'run'`) or to the project
(`scope = 'project'`), with a `kind`, an optional `title`, optional JSON
`metadata`, and a `source` string recording how a revision was written
(Posttrain uses `cli`, `mcp` and `observatory`; the server only requires a
non-empty value of at most 64 bytes). There is no author or user concept. The
generic rules live in `trackio/run_notes.py`; both storage engines read a
note's revisions, ask that module which row to append, and persist it.

Behavior that must survive an upstream merge:

- Notes are append-only revisions keyed by a stable `note_id` (generated when
  omitted; caller-chosen ids are 1-128 characters from `[A-Za-z0-9._:/-]`).
  `created_at` is copied forward from revision 1; `revised_at` is the time of
  each revision; `parent_revision` names the revision it replaced.
- `add_run_note` stores revision 1. Repeating it with the same `note_id` and
  identical scope, run, kind, title and body returns the stored revision 1
  (safe retry); different content is a conflict.
- `revise_run_note` requires `expected_revision` to equal the latest revision
  and appends `latest + 1`. A stale revision, or any change to a deleted note,
  raises `RunNoteConflictError`, whose message and `current_revision` name the
  current revision. `kind`, `title` and `metadata` left as `None` carry
  forward; an empty title clears it.
- `delete_run_note` appends a tombstone revision (`deleted = 1`, body copied
  forward). Default listings hide it; `include_deleted=True` and
  `get_run_note_history` still return it and every earlier revision.
- `get_run_notes` returns the latest revision per note, newest `revised_at`
  first, filtered by `run_id`, `scope` and `kind`.
- A run note is resolved like other run-scoped writes: an explicit `run_id` is
  used as given (its `run_name` is looked up when omitted); a `run_name` alone
  resolves to the newest run with that name and fails if none exists.
- Run lifecycle: `delete_run` and `purge_runs` delete the run's notes;
  `rename_run` rewrites `run_name` on every revision; SQLite `move_run` copies
  every revision, with the same `note_id`, to the target project and removes
  them from the source; project deletion removes all notes. Project-scope
  notes are never touched by run operations.
- SQLite/Turso: `run_notes` is created idempotently by `init_db` with a unique
  `(note_id, revision)` index and indexes on `run_id` and `(scope,
  revised_at)`. Writes run under the project process lock; a unique-index
  violation is reported as a conflict. Parquet export writes every revision to
  `{project}_run_notes.parquet` (removed when the table is empty so deleted
  notes cannot be resurrected on import), and project names ending in
  `_run_notes` are reserved for that sidecar.
- Doris: schema version 4 adds `run_notes` with
  `UNIQUE KEY(project_id, note_id, revision)` and an inverted index on
  `run_id`. Because a Doris unique key upserts instead of rejecting a
  duplicate, revision allocation is serialized by a process-local lock; like
  artifact versions, this is correct only for the documented single Trackio
  server replica. `migration_statements(3, 4)` creates the table, and a
  multi-version migration is the ordered concatenation of single steps, so a
  v2 database can go directly to v4. `migrate-doris --apply` now verifies that
  every managed table exists before recording the version. The SQLite-to-Doris
  importer copies and reconciles every revision (`run_notes` is an
  authoritative, run-scoped table whose project-scope rows are included in
  source-inclusion verification).
- Server: `/get_run_notes` and `/get_run_note_history` are unauthenticated
  reads like other reads. `/add_run_note`, `/revise_run_note` and
  `/delete_run_note` require run-mutation access (`assert_can_mutate_runs`:
  the write token off Spaces) and write synchronously, bypassing the inbox.
  A conflict is `TrackioConflictError` (a `TrackioAPIError` and a
  `RuntimeError`) answered with HTTP 409 and a `conflict` object carrying
  `note_id` and `current_revision`; other invalid input stays HTTP 400.
- Client: `RemoteClient` raises `TrackioConflictError` for HTTP 409, and
  `Api.add_run_note` / `revise_run_note` / `delete_run_note` re-raise it as
  `RunNoteConflictError`. `Api(server_url, write_token=...)` passes a write
  token for mutations; without a server, `Api` uses local `SQLiteStorage`.
  `Api.capabilities()["run_notes"]` is `True`.

The delta is in `trackio/run_notes.py`, `trackio/exceptions.py`,
`trackio/sqlite_storage.py`, `trackio/doris_schema.py`,
`trackio/doris_storage.py`, `trackio/doris_migration.py`,
`trackio/doris_schema_migration.py`, `trackio/server.py`,
`trackio/asgi_app.py`, `trackio/remote_client.py` and `trackio/api.py`. The
Svelte dashboard and the MCP server do not expose notes yet. Regression tests
are `tests/unit/test_run_notes.py` (storage semantics, run lifecycle, Parquet
round trip, local and HTTP `Api` round trips including a write refused
without the write token, and the Doris provider's SQL exercised against an
in-memory SQLite stand-in), the version-4 cases in
`tests/unit/test_doris_schema.py`, the run-note cases in
`tests/unit/test_doris_migration.py`, and
`tests/integration/test_doris_storage.py::test_run_notes_revisions_and_lifecycle_on_real_doris`,
which has not yet been run against a real Doris and remains a release gate
before a dev28 or later server is deployed against Doris. Validate with
`uv run python -m pytest -q tests/unit/test_run_notes.py
tests/unit/test_doris_schema.py tests/unit/test_doris_migration.py` and then
`uv run python -m pytest -q tests/unit`.

## Trace payload aggregates (`0.31.5.post14.dev27`)

`TracePayloadQuery` aggregates numeric values read directly from each trace's
stored native payload in one storage query, grouped and filtered by the same
materialized fact dimensions as `TraceFactsQuery` (rollout step, task, prompt
group, model, truncation, error; not reward components). Each
`TracePayloadMeasure` names an output key, a JSON path, an optional `minus`
path for spans stored as start/end timestamps, and one of mean, sum, count,
min or max. Paths are bounded chains of object keys
(`^\$(\.[A-Za-z_][A-Za-z0-9_]{0,63}){1,8}$`), bound as query parameters; array
indexing and wildcards are rejected. A query carries 1 to 16 measures with
unique keys. Missing or non-numeric values do not contribute, and each bucket's
coverage reports how many traces did.

Doris evaluates `get_json_double(payload, path)`; SQLite evaluates
`json_extract` guarded by `json_type` so text never counts as zero. Posttrain
uses it for rollout phase time (inference, harness, setup, scoring) from
Verifiers `timing`. Measured on Doris 4.0.7 with 512 real 208 KB Verifiers
payloads: a five-measure per-step aggregate takes about 1.1 s, against about
0.2 s for a fact-only query. The cost is one JSON parse per row, independent
of measure count and query shape; storing the payload as Doris JSON was about
4x faster but is a schema change and is not part of this release.

The delta is in `trackio/trace_facts.py`, `trackio/sqlite_storage.py`,
`trackio/doris_storage.py`, `trackio/server.py`, `trackio/api.py` and
`trackio/run.py`, with regression tests in
`tests/unit/test_trace_payload_aggregates.py` and
`tests/integration/test_doris_storage.py::test_payload_timing_aggregates_on_real_doris`
(passed against the isolated `trackio_candidate` Doris database). Validate with
`python -m pytest -q tests/unit/test_trace_payload_aggregates.py`.

## Inbox failure isolation (`0.31.5.post14.dev26`)

Released as the `0.31.5.post14.dev26` prerelease candidate from branch
`codex/inbox-poison-isolation`. Deployment to the shared Trackio server and a
real-Doris backlog replay remain separate operational gates.

Before this change the server importer treated a claimed inbox batch as one
unit. Any exception returned every fragment in the batch to the inbox and the
same batch was retried forever, so one fragment that could never be stored
blocked every healthy fragment claimed with it. Production dev25 held an
evaluation run's trace, summary metrics, and completion events for hours behind
two 22.9 MB fragments whose native Verifiers `payload` exceeded the Doris
10 MiB `STRING` limit and behind sixteen trace-fact fragments whose parent
trace never arrived.

The importer now behaves as follows:

- A failed batch that is not a storage outage is re-imported one fragment at a
  time (scalar fragments, then trace metrics, then trace facts). Healthy
  fragments are committed and removed; each failing fragment is handled on its
  own. Claims whose file has disappeared are skipped instead of being imported
  from stale in-memory records.
- `fragments.classify_import_error` classifies failures. `transient`
  (connection loss, PyMySQL interface errors, pool checkout timeouts, known
  outage error codes and Doris timeout/too-many-versions messages) keeps the
  whole batch pending with backoff and is never dead-lettered. `permanent`
  (Doris strict-mode or length rejection, `DorisValueTooLargeError`, other
  `ValueError`/`TypeError`, PyMySQL `DataError`/`IntegrityError`) is moved to
  the dead-letter directory on its first isolated failure. Everything else,
  including a missing trace-fact parent (`KeyError ... does not exist`) and
  unrecognized Doris `1105` errors, is `retryable`: it is retried with backoff
  and dead-lettered once `TRACKIO_INBOX_RETRY_MAX_AGE` seconds (default 86400)
  have passed since its first failure.
- Backoff starts at 5 seconds and doubles up to `TRACKIO_INBOX_RETRY_MAX_BACKOFF`
  seconds (default 300). The scanner skips a fragment until its backoff expires.
  Attempt count, first-failure time, and the last error are stored in a
  `<fragment>.jsonl.retry.json` sidecar beside the pending fragment, so
  `recover_processing_fragments` and restarts preserve them; startup removes
  sidecars whose fragment no longer exists.
- Dead-lettered fragments move, unchanged, to
  `<TRACKIO_DIR>/inbox-dead-letter/<writer>/<fragment>.jsonl` with a
  `<fragment>.jsonl.error.json` sidecar (classification, error class, bounded
  message, attempts, first-failure and dead-letter times, record count, and
  record kinds). Nothing is deleted. One warning is logged per dead-lettered
  fragment. Operators replay a fragment by moving it back into the inbox.
- `DorisStorage.bulk_log` checks every metric JSON and trace
  `messages`/`metadata`/`search_text`/`payload` value against
  `TRACKIO_DORIS_MAX_STRING_BYTES` (default 10485760, `0` disables) before any
  statement runs and raises `DorisValueTooLargeError`. This gives an oversized
  native trace a typed, deterministic error instead of a partially applied
  batch and a strict-mode rejection. It does not change the Doris schema.

The oversized records were single `metric` records whose `traces/verifiers`
value was a complete native Verifiers record from a long agentic rollout. This
fork has no content-addressed offload for trace payloads; `cas.py` and the
artifact store handle only media and artifact bytes. Oversized traces are
therefore dead-lettered, not truncated; the native Verifiers `traces.jsonl`
remains the replay authority. Rejecting such traces at HTTP ingestion or
offloading their payloads is deferred because it changes the producer contract.

The delta is in `trackio/fragments.py` and `trackio/doris_storage.py`, with
operator documentation in `docs/source/environment_variables.md`. Regression
tests are `tests/unit/test_inbox_isolation.py` and the updated missing-parent
test in `tests/unit/test_fragments.py`. Rebase review must keep batch-then-
per-fragment isolation, outage-versus-data classification, durable retry
sidecars keyed by the pending fragment name, and the dead-letter directory
outside the scanned inbox. Validate with
`uv run python -m pytest -q tests/unit/test_inbox_isolation.py
tests/unit/test_fragments.py tests/unit/test_server_trace_durability.py` and
then `uv run python -m pytest -q tests/unit`.

## Verifiers v1 reward compatibility (`0.31.5.post14.dev20`)

This candidate keeps the full native Verifiers reward mapping unchanged while
projecting its convenience summary from both legacy scalar rewards and the v1
`{score, weight}` representation. Missing or unrecognized values contribute
zero to the summary instead of making trace persistence fail. This prevents a
query-oriented tracking projection from terminating an otherwise usable RL
rollout batch.

## Doris connection admission candidate (`0.31.5.post14.dev19`)

This candidate replaces one-PyMySQL-connection-per-operation behavior with a
bounded, reusable process-local pool. Ordinary API and durable-inbox work share
`TRACKIO_DORIS_POOL_SIZE - TRACKIO_DORIS_CONTROL_RESERVE` slots; artifact
manifest commit and its visibility read may use the reserved slots so evidence
finalization continues while bulk reads or imports are saturated. Dead sockets
are discarded, idle sockets are health-checked before reuse, physical sockets
are recycled by age, and a bounded checkout timeout surfaces retryable
backpressure instead of exhausting the Doris service-user limit.

The defaults are a 16-connection pool, a 2-connection control reserve, a
10-second checkout timeout, and 300-second connection recycling. Deployments
can set `TRACKIO_DORIS_POOL_SIZE`, `TRACKIO_DORIS_CONTROL_RESERVE`,
`TRACKIO_DORIS_POOL_TIMEOUT`, and `TRACKIO_DORIS_POOL_RECYCLE_SECONDS`
explicitly. Application worker counts may exceed the connection pool: the pool
is the physical database-concurrency authority.

## Trace-facts candidate (`0.31.5.post14.dev18`)

This candidate adds a generic, typed trace-facts projection for native
Verifiers traces. The full native record remains in `traces.payload` as replay
authority. The current projection is stored as nullable scalar columns on its
own `traces` row, while unbounded named reward components live in
`trace_reward_components`. It provides a narrow aggregation API over approved
dimensions and numeric measures, without JSON-path queries or Posttrain/model
semantics in Trackio.

Its aggregation contract also supports long-form reward-component contribution,
score, and weight. Callers may filter by an exact component name or group an
all-component query by component name and source kind; component coverage is
reported independently from the matching trace count. Scalar and component
aggregates are intentionally separate requests so a multi-component trace
cannot silently multiply scalar coverage.

The producer-facing `trackio.Run` exposes the same bounded aggregation method
as the read-side API. A remote run can therefore write its native trace and
then verify aggregate availability without constructing an internal read
object or reaching into storage.

`0.31.5.post14.dev8` establishes the client-side causal write boundary for a source
trace followed immediately by fact enrichment: it synchronously sends queued
native log records before the dependent upsert, under the same client lock.
This retains asynchronous logging for ordinary observations while preventing a
fact update from arriving before its parent trace.

`0.31.5.post14.dev9` completes that boundary for the Doris service. Native
trace batches bypass the asynchronous inbox acknowledgement and are committed
before the request returns; scalar-only metric batches retain the durable inbox
throughput path. This gives trace facts the read-after-write guarantee their
foreign-key-like parent relation requires.

`0.31.5.post14.dev10` completes the client half of that boundary when a caller
explicitly flushes before enrichment. Remote `Run.flush()` now delivers queued
metric records to the service instead of only checkpointing them in the local
retry buffer, so an immediate trace-fact upsert cannot overtake a source trace
that was flushed by a bridge.

`0.31.5.post14.dev11` adds `/bulk_upsert_trace_facts`, a bounded generic
write API for a page of independently idempotent trace-fact projections. It
validates the entire page before storage changes, returns one receipt per
trace, and keeps the existing per-trace identity and schema unchanged. This is
used by Posttrain's historical backfill so retained evidence can be projected
without one network round trip per trace.

`0.31.5.post14.dev12` executes a validated batch in one storage transaction
and resolves the page's trace keys in one bounded query. It retains the same
per-trace receipt and idempotence contract, but removes the connection and
commit fan-out that made a large historical page exceed the HTTP request
window.

`0.31.5.post14.dev13` adds the retained-history fast path for new source
projections: it resolves a page once, inserts components and updates scalar
facts with set-oriented statements, and falls back to the conservative
per-trace transition only for an existing or replacement projection. This
preserves safe replay while avoiding per-trace Doris RPCs for the normal
backfill case.

`0.31.5.post14.dev14` recognizes the deployed Doris representation of an
absent source projection (the empty identity as well as SQL `NULL`), ensuring
historical rows take the set-oriented path rather than falling back to
per-trace writes.

`0.31.5.post14.dev15` writes fresh scalar projections with one bounded Doris
`UPDATE ... CASE` statement per page. The component relation remains
append-only and receipt-backed; the trace rows no longer incur an individual
update RPC for every retained trace.

`0.31.5.post14.dev16` makes the compatibility resumable artifact path match
the direct multipart path's stale-receipt behavior. If a completed upload
session survives after its content-addressed blob is removed, initialization
reopens the same idempotent session and accepts the bytes again instead of
skipping deleted chunks and failing completion with HTTP 409.

`0.31.5.post14.dev17` restores the durable inbox as the normal path for native
trace metrics. The prior dev8--dev10 causal workaround made a training process
wait for synchronous Doris writes before every later reward fact, which could
exhaust the HTTP client timeout. Remote `Run.enqueue_trace_facts()` now sends
the idempotent fact update to `/enqueue_trace_facts`; the server durably writes
both native trace metrics and later facts to its mounted inbox, then imports
metrics before facts. A missing parent returns the fact fragment to the inbox
for retry; after the inbox failure-isolation change that retry is bounded by
`TRACKIO_INBOX_RETRY_MAX_AGE` and then dead-lettered. `Run.upsert_trace_facts()` and `Run.flush()` remain the explicit
synchronous read-after-write APIs for callers that truly require an immediate
receipt. The post-training adapter uses the new enqueue API, so ordinary
training never waits for Doris trace persistence.

`0.31.5.post14.dev18` extends `Run.history` with
inclusive `start_step` and `end_step` bounds. SQLite and Doris apply those
bounds before ordering and paging. When callers request metric names, Doris
uses bound JSON-path extraction for only those names instead of returning the
complete metrics object for every row. The same SQL projection applies to
requested system-metric names while preserving the existing run-wide bounded
sampling behavior. An opt-in `drop_empty` argument excludes rows where every
requested key is absent before pagination; its default preserves the existing
timestamp/step-only projection rows. Unbounded history remains an explicit
compatible operation. The client and server must be deployed together before
consumers rely on the new arguments.

The contract is implemented in `trackio/trace_facts.py`, accepted on an
initial `VerifiersTrace` write or through `Run.enqueue_trace_facts` /
`Run.upsert_trace_facts`, persisted by
both `SQLiteStorage` and `DorisStorage`, and served through
`/enqueue_trace_facts`, `/upsert_trace_facts`, `/bulk_upsert_trace_facts`, and
`/get_trace_facts`. Projection IDs are verified SHA-256 identities, so retries
are idempotent and a replacement component set cannot leave stale component
rows visible. Trackio validates generic shapes and accounting invariants;
Posttrain's Verifiers projector remains responsible for tokens, tools,
truncation, reward semantics, and model/template rules.

Apache Doris moves directly from global schema version 1 to version 2. The
candidate includes an explicit backup-gated `trackio storage migrate-doris`
command and requires coordinated server deployment; an old server is not
compatible with a migrated database. This deliberately replaces a
per-capability compatibility layer.

The migration importer defaults to exact logical-project reconciliation for a
new target. A coordinated recovery cutover may explicitly choose
`--verification-mode source-inclusion`: it proves every stopped SQLite logical
record is present while allowing an existing Doris project to retain additional
valid history. Run-bound tables are queried only for source run IDs in bounded
chunks, so this verification does not scan unrelated retained runs.

Normal remote trace-fact enrichment is queued into the same durable importer
pipeline as its native parent. The importer writes source metrics before facts
in one claimed batch and retries a fact fragment that arrives before its
parent. The old bounded causal-readiness retry remains only on the explicit
synchronous `Run.upsert_trace_facts()` API; it is not a training hot path.

No fork workflow builds or publishes releases. A maintainer builds and checks
the candidate locally, commits and pushes the exact source, creates an
immutable prerelease with its wheel, sdist, and SHA-256 receipt, then manually
dispatches the Posttrain-owned retained-asset publisher to `carbonteq/dev`.
Only after clean dev-index install and real-Doris qualification may the same
bytes be promoted by the repository-owned workflow and selected as a stable
Posttrain dependency.

## Storage engine

Turso is the default SQL metadata engine through the `pyturso` embedded driver.
It retains Trackio's SQLite-compatible database-per-project model and local-first
operation. Set `TRACKIO_DATABASE_ENGINE=sqlite` for the stdlib SQLite fallback.

Apache Doris is implemented as a first-class engine selected with
`TRACKIO_DATABASE_ENGINE=doris`. Its native provider and migration path have
passed real-Doris SDK/HTTP, clean-schema bootstrap, content-reconciled
migration, artifact, restart, concurrency, SQLite/Turso regression,
backup/restore, retained-project migration, and deployed Trackio/Observatory
checks. Metric time windows, canonical run listing, tab classification,
artifact relogging, legacy-link folding, and stable ordering match the logical
SQLite provider behavior. Doris is authoritative for run, metric,
system-metric, trace, alert, artifact-metadata, and lineage records; it is not
a downstream analytical projection. Model and media bytes remain behind
Trackio's existing server-managed artifact boundary.

This implementation is published on the CarbonTeq fork and must be consumed by
immutable commit. The current deployment is still bound to an older
source-diff and wheel-digest receipt until the corrected Trackio/Observatory
services are rebuilt and promoted. Operate one Trackio server replica until
artifact-version allocation is made safe across replicas.

The unreleased inbox-throughput repair keeps `TRACKIO_ASYNC_DORIS_WRITES` as a
durable-fragment mode, not an asyncio writer. HTTP requests append JSONL
fragments; a single scanner claims bounded batches and a bounded thread pool
groups synchronous Doris writes. Scalar metric/event fragments have a dedicated
lane ahead of large rollout-trace fragments, and server startup no longer waits
for an unbounded inbox replay. The native Verifiers trace artifact remains the
complete replay authority. This repair is not deployed or consumable until its
tests, immutable commit, wheel, and real-Doris backlog replay pass.

Raw project SQL (`query_project`) remains deliberately unavailable with Doris
because its tables are shared across projects rather than stored in one
project-local database. From `0.31.5.post14.dev29`, `project_sql` provides a
validated, project-scoped read-only query over logical tables on both engines;
see "Project SQL" above.
The first release remains single-server: the process lock and idempotent
artifact operations do not provide cross-process version allocation or a
multi-table transaction. HA requires a staged or optimistic artifact protocol
and schema-level coordination before additional Trackio writers are allowed.

Turso stores run, metric, trace, artifact-manifest, and lineage metadata. It is
not the object store: media, model bytes, and native evaluation bundles remain
under Trackio's artifact storage boundary. The server may use the local CAS or
any S3-compatible backend. With the S3 backend, clients receive short-lived
presigned multipart URLs and upload bytes directly; Trackio verifies the
completed object's SHA-256 before committing metadata. A hosted Hugging Face
Space is optional and is not required for local operation. Remote sync can be
added later without changing the Trackio SDK contract.

## Upstream baseline

| CarbonTeq release | Upstream repository | Upstream commit |
| --- | --- | --- |
| `0.31.5.post1` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post2` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post3` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post4` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post5` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post6` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post7` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post8` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post12` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post13` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev18` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev19` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev20` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev24` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev25` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev26` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev27` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev28` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev29` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev30` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev31` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev32` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev33` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |
| `0.31.5.post14.dev34` | `gradio-app/trackio` | `438cb28d2c82c7b7d42431e45d5677a8cc90eb77` |

`0.31.5.post4` adds project-scoped bulk read APIs so a client can describe every
run without one configuration request and one history request per run:

- `SQLiteStorage.get_run_lifecycles` / `DorisStorage.get_run_lifecycles` and
  shared shaping in `trackio/lifecycle.py`
- server `/get_run_lifecycles`
- client `Api.run_lifecycles` and `Api.run_configs`

`0.31.5.post4` on `carbonteq/stable` was published with distribution metadata
`post4` while `trackio._version.__version__` still said `post3`. That index is
non-volatile, so `0.31.5.post5` is the corrected release: same APIs, matching
import and distribution versions. Do not install `post4` from the index.

`0.31.5.post6` adds an authenticated, preview-first project purge API. Its
summary names the project-owned runs, artifact versions, and local artifact or
media bytes before deletion; the apply endpoint removes only that project's
server-owned storage. It is deliberately not a lineage cascade: a caller that
wants to remove jobs and their downstream consumers must construct and confirm
that closure in its job orchestration layer.

`0.31.5.post7` adds exact run purge endpoints. A caller first
previews a list of provider run ids; Trackio reports artifact consumers and
blocks the preview when an unselected run would retain a dependency. Apply is
bound to the preview's SHA-256 digest, deletes run rows and unreferenced
artifact versions, and removes only CAS blobs no longer present in a retained
manifest. The API is intentionally provider-scoped: the framework remains
responsible for cross-plane dependency closure and the user-facing dry-run
plan. The same digest binding now covers the existing project-boundary delete
endpoint, so project apply cannot race a changed inventory while retaining
backward compatibility for older callers that only inspect the post6 summary.

`0.31.5.post8` preserves the post7 purge contract and makes rejected applies
actionable over the HTTP transport. Stale run/project digests now return a
client error, and `RemoteClient` surfaces the server's obtain-a-new-preview
message instead of replacing it with a generic HTTP status exception.

Every CarbonTeq release must add a row before it is tagged. Platform consumers
should prefer the published `carbonteq-trackio` distribution once it is on the
configured index; until then they may pin an immutable CarbonTeq commit.

## Updating from upstream

```bash
git fetch upstream
git switch main
git pull --ff-only origin main
git switch -c maintenance/upstream-YYYY-MM-DD
git merge --no-ff upstream/main
uv sync --extra dev --extra spaces
uv run pytest tests/unit -q
git push -u origin maintenance/upstream-YYYY-MM-DD
```

Open a pull request into `carbonteq-ai/trackio:main`. Resolve conflicts by
keeping upstream behavior intact and reapplying only the additive Verifiers
fields. Before merging, verify both Turso and SQLite modes, standard traces,
metrics, artifacts, API queries, SQLite-compatible migrations, Parquet round
trips, and both trace UIs as well as the Verifiers tests.

The repository should keep these remotes:

```text
origin    git@github.com:carbonteq-ai/trackio.git
upstream  https://github.com/gradio-app/trackio.git
```

Rust, Tokio, and direct worker access to object-storage credentials remain
deferred. Native Doris support is additive; Trackio's existing server-managed
artifact store remains the byte-storage boundary.
