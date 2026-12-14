# Arctic Relay on Azure App Service Free

This configuration owns exactly three resources in a dedicated group: a resource
group, a single Linux Free F1 App Service plan and a Node 24 web app.
The group metadata is in Canada Central. The runtime defaults to Canada East.
The sku is fixed, and there is no upgrade path in this configuration. No Azure
ML, Databricks, database, separate storage, registry, analytics or DNS change is
required. The free service has limited CPU, bandwidth and storage. There is no
uptime guarantee and it can go idle or hit quota. If the free quota is zero in
a region, select a different approved free region before provisioning.

## Prepare

Use a clean checkout of 05-online-rl-game. Install Terraform 1.9+ (tested with
1.17.3), an authenticated Azure CLI on PATH, PowerShell 7 and Python 3.12.
Use an authorized subscription with Microsoft.Web registered and an available
F1 quota. Confirm the subscription identifier before applying. Set up an
owner-only .local directory in the checkout root. Generate a new random
32–64 byte value as a hex string in .local/azure-relay-key with no extra text.
Transfer the same key privately to the trusted, read-only emitter. Never put a key,
saved plan or state in source control. Terraform records sensitive configuration
in state. Maintain a protected backup of .local/observatory.tfstate, and use
one deployment operator at a time. Do not plan a second stack from empty state.

## Deploy

Run these separately from the repository root. Set the subscription variable to the
exact authorized Azure subscription. Replace the default globally unique app name
when using another environment. Never attach to an unrelated existing app.

```powershell
$params = @{ Subscription = $approvedSubscription; KeyFile = (Resolve-Path .local/azure-relay-key).Path }
./terraform/observatory/deploy.ps1 @params -Step Plan
# Review the plan, subscription, destination, resource count and F1 SKU.
./terraform/observatory/deploy.ps1 @params -Step Apply
./terraform/observatory/deploy.ps1 @params -Step Release
```

The helper only applies a saved plan and refuses deletion or a non-F1 plan.
The package is built locally from an allowlist of code and assets, with normalized
timestamps and line endings. Release uses the Azure CLI ZIP deployment API.
No runtime dependency installation or local compute host is included in the package.
The worker uses persistent App Service storage at /home/data/observatory.

## Verify and link

Check /healthz and /api/state and open /api/stream to verify an initial snapshot.
Unauthenticated writes must fail. Send an authenticated fixture to /internal/verify
to validate its digest without creating a public game. The real observer posts
signed projections to /internal/board. Never send private trial or held-out data.

Visitors use [www.sp-lense.com/live](https://www.sp-lense.com/live). In Google
Sites, use a full-page embed with the custom path **live**. Insert the content of
[embed.html](embed.html), replacing the origin with the Terraform output if
needed. Link to the branded page in the homepage navigation. The App Service host
serves the frame, while the browser address remains on the Google Sites domain.
This requires no paid custom hostname on F1.

The app streams the initial state and subsequent changes through server-sent
events. Playback is local and can be paused and scrubbed. A disconnect triggers
automatic reconnection and a fresh snapshot. Read the live status separately
from the recording timestamps. An idle heartbeat should show Idle, not Live.

For a code rollback, build and release the previously verified package from source.
Do not destroy the service or clear the observer's local research data.

The same app also serves /results and the read-only /api/results endpoint.
Create a Google Sites full-page embed with the custom path `results` using
[results-embed.html](results-embed.html). Hide this page from the native menu
like Live. The viewer includes its own Results link and the dashboard links back
to Watch live. Check both links after publishing at
[www.sp-lense.com/results](https://www.sp-lense.com/results).
No additional Azure resource or DNS record is needed.
