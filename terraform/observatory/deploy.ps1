# Run from the checked-out Study 05 tree. Use a reviewed plan for each change.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Subscription,
    [Parameter(Mandatory=$true)][string]$KeyFile,
    [ValidateSet('Plan','Apply','Release')][string]$Step='Plan',
    [string]$Terraform='terraform',
    [string]$Python='python',
    [string]$Azure='az'
)
$ErrorActionPreference = 'Stop'
$rootPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$localPath = Join-Path $rootPath '.local'
$planPath = Join-Path $localPath 'azure.tfplan'
$statePath = Join-Path $localPath 'observatory.tfstate'
$package = Join-Path $localPath 'arctic-relay.zip'
$verifiedKey = (Resolve-Path -LiteralPath $KeyFile).Path
if (-not (Test-Path -LiteralPath $localPath -PathType Container)) {throw 'Prepare an owner-only .local folder first.'}
if (-not $verifiedKey.StartsWith($localPath + [IO.Path]::DirectorySeparatorChar)) {throw 'Key must be in the protected .local folder.'}
$oldId = $env:ARM_SUBSCRIPTION_ID
$oldKey = $env:TF_VAR_signing_key
function Confirm-ToolResult([string]$label) {
    if ($LASTEXITCODE -ne 0) { throw "$label failed" }
}
try {
    $account = & $Azure account show --subscription $Subscription --output json --only-show-errors | ConvertFrom-Json
    Confirm-ToolResult 'Azure account lookup'
    if ($account.state -ne 'Enabled') {throw 'The selected subscription is not enabled.'}
    $env:ARM_SUBSCRIPTION_ID = $account.id
    $env:TF_VAR_signing_key = [IO.File]::ReadAllText($verifiedKey).Trim()
    if ($env:TF_VAR_signing_key -notmatch '^[0-9a-fA-F]{64,128}$') {throw 'Invalid relay credential.'}
    if ($Step -eq 'Plan') {
        & $Terraform "-chdir=$PSScriptRoot" init -input=false -lockfile=readonly
        Confirm-ToolResult 'Terraform init'
        & $Terraform "-chdir=$PSScriptRoot" validate
        Confirm-ToolResult 'Terraform validation'
        & $Terraform "-chdir=$PSScriptRoot" plan -input=false "-state=$statePath" "-out=$planPath"
        Confirm-ToolResult 'Planning'
        return
    }
    if ($Step -eq 'Apply') {
        $plan = & $Terraform "-chdir=$PSScriptRoot" show -json $planPath | ConvertFrom-Json
        Confirm-ToolResult 'Saved plan check'
        $plans = @($plan.planned_values.root_module.resources | Where-Object { $_.type -eq 'azurerm_service_plan' })
        if ($plans.Count -ne 1 -or $plans[0].values.sku_name -ne 'F1') {throw 'Expected one F1 plan.'}
        foreach ($item in $plan.resource_changes) {
            if ($item.change.actions -contains 'delete' -or $item.type -notin @('azurerm_resource_group','azurerm_service_plan','azurerm_linux_web_app')) {throw 'Unsafe plan for this release.'}
        }
        & $Terraform "-chdir=$PSScriptRoot" apply -input=false "-state=$statePath" $planPath
        Confirm-ToolResult 'Provisioning'
        return
    }
    $rg='rg-splense-observatory-free'
    $sku = & $Azure appservice plan show --subscription $account.id --resource-group $rg --name plan-splense-observatory-f1 --query sku.name -o tsv --only-show-errors
    Confirm-ToolResult 'Plan lookup'
    if ($sku.Trim() -ne 'F1') {throw 'Refusing deployment outside Free F1.'}
    $origin = & $Terraform "-chdir=$PSScriptRoot" output "-state=$statePath" -raw origin
    Confirm-ToolResult 'Read app origin'
    $appName = ([uri]$origin).DnsSafeHost.Split('.')[0]
    $web = & $Azure webapp show --subscription $account.id -g $rg --name $appName -o json --only-show-errors | ConvertFrom-Json
    Confirm-ToolResult 'Web app lookup'
    if ("https://$($web.defaultHostName)" -ne $origin -or $web.serverFarmId -notlike '*/plan-splense-observatory-f1') {throw 'Unexpected deployment destination.'}
    & $Python -B (Join-Path $rootPath 'observatory/package_site.py')
    Confirm-ToolResult 'Package'
    & $Azure webapp deploy --subscription $account.id --resource-group $rg --name $appName --src-path $package --type zip --restart true --track-status false --output none --only-show-errors
    Confirm-ToolResult 'ZIP deploy'
    Write-Output "Submitted. Check $origin/healthz and the signed feed before linking."
} finally {
    $env:ARM_SUBSCRIPTION_ID = $oldId
    $env:TF_VAR_signing_key = $oldKey
}
