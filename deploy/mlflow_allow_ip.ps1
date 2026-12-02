<#
Opens the shared MLflow server (port 5000) to one team member's public IP, or removes it again.
The server has a login, but no HTTPS, so only listed IPs can reach it.

    powershell -ExecutionPolicy Bypass -File deploy\mlflow_allow_ip.ps1 -Profile ecg-project              # your current IP
    powershell -ExecutionPolicy Bypass -File deploy\mlflow_allow_ip.ps1 -Profile ecg-project -Ip 1.2.3.4 -Who sudharth
    powershell -ExecutionPolicy Bypass -File deploy\mlflow_allow_ip.ps1 -Profile ecg-project -Ip 1.2.3.4 -Remove
    powershell -ExecutionPolicy Bypass -File deploy\mlflow_allow_ip.ps1 -Profile ecg-project -List

A member can find their IP at https://checkip.amazonaws.com. Home IPs change; add the new one when it does.
Reads the security group from .ec2-instance.json (written by deploy\aws_create_ec2.ps1).
#>
param(
    [string]$Profile = $env:AWS_PROFILE,
    [string]$Ip = "",
    [string]$Who = $env:USERNAME,
    [int]$Port = 5000,
    [switch]$Remove,
    [switch]$List
)

$ErrorActionPreference = "Continue"
$aws = (Get-Command aws -ErrorAction SilentlyContinue).Source
if (-not $aws) { $aws = "C:\Program Files\Amazon\AWSCLIV2\aws.exe" }
if ($Profile) { $env:AWS_PROFILE = $Profile }

$info = Get-Content .ec2-instance.json -Raw | ConvertFrom-Json
$env:AWS_DEFAULT_REGION = $info.region
$sg = $info.security_group

if ($List) {
    & $aws ec2 describe-security-groups --group-ids $sg `
        --query "SecurityGroups[0].IpPermissions[?FromPort==``$Port``].IpRanges[].[CidrIp,Description]" --output table
    exit $LASTEXITCODE
}

if (-not $Ip) { $Ip = (Invoke-RestMethod -Uri "https://checkip.amazonaws.com").Trim() }
if ($Ip -notmatch '^\d{1,3}(\.\d{1,3}){3}$') { throw "Not an IPv4 address: $Ip" }
$cidr = "$Ip/32"

if ($Remove) {
    & $aws ec2 revoke-security-group-ingress --group-id $sg --protocol tcp --port $Port --cidr $cidr | Out-Null
    if ($LASTEXITCODE -eq 0) { Write-Host "Removed $cidr from port $Port" }
} else {
    $perm = "IpProtocol=tcp,FromPort=$Port,ToPort=$Port,IpRanges=[{CidrIp=$cidr,Description=mlflow-$Who}]"
    & $aws ec2 authorize-security-group-ingress --group-id $sg --ip-permissions $perm | Out-Null
    if ($LASTEXITCODE -eq 0) { Write-Host "Allowed $cidr ($Who) on port $Port" }
}
exit $LASTEXITCODE
