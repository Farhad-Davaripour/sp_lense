# Arctic Relay Observatory

The [live page](https://www.sp-lense.com/live) is a viewer. Its actions never start a
game, call a model or change the training schedule. The Azure app hosts only the
web assets, validation, event delivery and sanitized replay files. The existing
local spectator under ../web stays independent. This version reuses its buildings,
terrain, vendor libraries, font licenses and road graph. The package contains no
model dependencies or guest API keys.

## Local preview and checks

From the Study 05 repository root with Node 24 and Python 3.12:

```sh
cd observatory
node server.mjs --preview
# Open http://127.0.0.1:8527/ in the in-app browser
node --test tests/relay.test.mjs
python -B -m unittest discover -s tests -p 'test_*.py'
python -B package_site.py
```

Preview mode loads illustrative games, refuses ingestion and binds only to loopback.
Without --preview the local server uses port 8528 and waits for the authenticated
observer. No viewer interaction can create a new training example. The packaged
Azure version omits the demo and the two local producer scripts entirely.

## What is live

The R5 model uses the December 14 Qwen4-35B-A3B epoch-5 adapter. One model serves
four pairs of games. Each pair starts with two independent copies of the same
scenario. The eight games share one model. The time limit is 48 simulated hours
or 256 decisions. The observer reads the newest committed group-NNNN/START.json and both nightly
stages from local evidence. Dispatch IDs range from 1 to 999 and may start above 1.
There are four pairs per dispatch. Collection starts at 07:00
Alberta time (13:00 UTC). When a group finishes, another can start before 21:55
(03:55 UTC the next day). Nightly checks start at 22:00 (04:00 UTC) or when
the final group finishes, whichever is later. The observer changes work dates at
07:00 Alberta time (13:00 UTC).
It does not infer a run from the hour, expose eligibility records or promote an adapter.

The live view follows new decisions on receipt. Pausing or reviewing the timeline
only affects the visitor. The Latest control returns to the newest action. A new
stream or reconnect receives a full snapshot, followed by ordered changes.
Step timestamps are UTC milliseconds from committed records. The display shows
Alberta Time. Simulated elapsed time is separate. The history dialog downloads the
selected trajectory with UTC timestamps. The service lists the newest eight sessions.
Older filtered JSON snapshots are retained in the private app data directory for later
analysis. Monitor the free plan's disk and bandwidth quotas, and back up those records
outside the runtime if needed. Original study evidence stays on its research host.

### Optional supervised status

The observer's optional `--supervised` flag requires a receiver that accepts
`supervised_training` and `supervised_verifying`. Check both with signed
empty snapshots on `/internal/verify` before enabling the flag. This route
validates without changing the public board. Keep the existing rollout root,
signing configuration and automatic date selection. The observer's default
behavior stays unchanged.

For an empty work date the observer checks the model owner's role, UID and
live PID twice. It visits only the 3 + 5 + 5 production epoch directories
under the designated run and uses the most recent train or verify start
marker. The PID must match and the UTC start must fall within the worker's
12-hour lease window. Completion, lost ownership, an expired or malformed
marker, or an unrelated role ends the indication. Gaps between workers can
briefly show idle. A stopped rollout schedule without an active supervised
worker keeps its original status.

Only a phase with eight empty waiting slots crosses the wire. The phase
describes a worker's task, including startup. It cannot establish a specific
optimizer step, performance improvement, deployment, or time of resumption.
The public viewer suppresses the normal schedule and active game card during
the pause. Results preserves eight recorded sessions across empty heartbeats
and restarts. The pause notice is returned only on a fresh connection.

### Read-only observer

The default R5 observer reads the production rollouts/v1 tree and the model ownership record.
Its paths are schedule/DAY/STAGE, days/DAY/jobs/STAGE and days/DAY/groups/DAY_NNNN.
A claim must match the live local PID, job, lease and policy before displaying an active
phase. The training label requires a passing candidate parity receipt. A no-update
receipt never counts as training. Completion of verification means the candidate
reloaded successfully, not that performance improved. An overdue connection is marked
delayed after 35 seconds and offline after two minutes.

With no endpoint, the observer validates locally and emits only counts and phase.
A deployment can provide --endpoint with the exact HTTPS app origin, --key-file with
the owner-only relay credential, and --follow. Never put keys on the command line.
Raw prompts, reasoning, tool input, company data, system IDs, seeds and token
probabilities are never included. A private company action is reduced to a generic
category and its location is hidden. The captions use fixed text. The ingestion
route checks HMAC-SHA256 over the version marker, timestamp and exact body and
enforces a closed schema and an append-only history. The signed verification route
validates an isolated projection without writing to the live board.

### Optional guest comparison

Terra and DeepSeek play independent, resource-only demonstrations using a local copy
of the earlier CompanyWorldEpisodeV2 simulator, not matched scientific controls.
They cannot call tools. A validated move selects one fixed action from a resource
menu. These games use their own budgets and are never returned to R5. The comparison
view identifies the research lane separately. Its ledger and credentials must remain
outside the checkout and web root, in a private directory owned by the operator.

The guest producer defaults to no inference. Use --once without enabling guests for
a reachability check. It needs a copy of the approved simulator (src, config and the
company_world_v1 and company_world_v2 scenario directories from Study 05 source
revision 3495195e09a7e88f820ccad1615a7d0fe14c39b3), PyYAML, the endpoint,
the private settings directory and the API credential file. The settings directory
contains guest-key, a separate hex HMAC-SHA256 of the label arctic-guests-v1 under
the relay key. A guest credential cannot sign research updates.

Guest calls require explicit enablement, a live production turn, a provider key and
remaining budget. One producer owns the SQLite ledger. Each call reserves a conservative
token cost before the request. Failed or uncertain calls retain their reservation.
The program stops that guest on an error without affecting the other roles.
Guest cost bounds apply to this runner only, not to unrelated account use. Check
provider prices before enabling or renewing. DeepSeek checks prepaid balance and
enforces a USD 10 monthly ceiling with a daily and per-session share. Terra is disabled
unless the operator has verified credit-only funding and supplied an unexpired local
terra-grant.json (organization, verified_date, expiry_date, remaining_usd and
credit_only). The grant is not assumed to renew. A 5 percent reserve is retained.
Do not enable paid fallback or treat a notification of past credit as remaining funds.

## Deployment

See [the Free F1 deployment](../terraform/observatory/README.md). The site package
is created by an explicit path allowlist. Keep the protected Terraform state, saved
plans and provider credentials out of Git.

## Public results

[Research results](https://www.sp-lense.com/results) is linked from the live header.
Its charts start collapsed. The three inputs compare the same two supervised
checkpoints on three held-out worlds. The detailed summary also has a base-model
arm. Eventual online training should be measured separately on matched worlds.
Development games stay in the five-epoch panel. Missing outcomes remain unknown.
Request times use all measured requests, including those from incomplete runs.

The committed web/study-data.js contains numerical measurements only. To check
it, use a checkout with study commit 330c5d8adc2de7024ca4d3c0c37fa1f8d523557b
available locally. Run `python -B observatory/build_results.py --check` from
the repository root. Omit `--check` to regenerate the file. Both input files
are identified by pinned SHA-256 digests. Review the numbers, dates, chart
scales, narrative and report link together before changing the source study.
No repository credentials or study files are needed by the deployed service.

GET /api/results projects just the count of completed games, elapsed seconds
through the final visible actions, and backup and recovery counts per session.
The source is the same eight-session public Qwen replay window as Watch live.
Samples, guest games, interrupted games and unfinished games are excluded. This
is a rolling description of play. It carries no optimizer or promotion claim.
The page fetches the latest completed games on load and checks once a minute
while visible, including when the charts are collapsed. The summary links to
the recent sessions chart, with the newest results first. The checkpoint
comparison changes only on publication of a new study. The page makes no calls
to the research machine.
