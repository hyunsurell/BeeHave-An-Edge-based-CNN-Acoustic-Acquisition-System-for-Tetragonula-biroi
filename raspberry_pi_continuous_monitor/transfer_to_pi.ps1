param(
    [string]$PiAddress = "192.168.1.121",
    [string]$PiUser = "beehave-host",
    [string]$RemoteParent = "/home/beehave-host"
)

$ErrorActionPreference = "Stop"
$local = Split-Path -Parent $MyInvocation.MyCommand.Path
$name = Split-Path -Leaf $local

Write-Host "Transferring $local to ${PiUser}@${PiAddress}:${RemoteParent}/"
& scp -r $local "${PiUser}@${PiAddress}:${RemoteParent}/"
if ($LASTEXITCODE -ne 0) {
    throw "scp failed with exit code $LASTEXITCODE"
}
Write-Host "Transferred. On the Pi:"
Write-Host "  cd ${RemoteParent}/${name}"
Write-Host "  chmod +x scripts/*.sh"
Write-Host "  ./scripts/setup_pi.sh"

