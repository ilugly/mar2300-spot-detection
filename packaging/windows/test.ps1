$ErrorActionPreference = 'Stop'
$app = "$env:LOCALAPPDATA\Programs\MAR2300"
$log = "$env:RUNNER_TEMP\install.log"
$install = Start-Process dist\mar2300-windows-x64.exe -Wait -PassThru -ArgumentList "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /LOG=`"$log`""
if ($install.ExitCode) {
    Get-Content $log -Tail 40
    throw "Installation failed"
}
$programs = [Environment]::GetFolderPath('Programs')
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut("$programs\MAR2300\MAR2300.lnk")
if ($shortcut.TargetPath -ne "$app\pythonw.exe") { throw 'Broken desktop launcher' }
$process = Start-Process $shortcut.TargetPath -ArgumentList $shortcut.Arguments -WorkingDirectory $shortcut.WorkingDirectory -PassThru
try {
    $limit = (Get-Date).AddSeconds(45)
    do {
        Start-Sleep -Milliseconds 500
        $process.Refresh()
        if ($process.HasExited) { throw 'GUI exited during startup' }
    } until ($process.MainWindowTitle.StartsWith('MAR2300 — Поиск пятен') -or (Get-Date) -gt $limit)
    if (-not $process.MainWindowTitle.StartsWith('MAR2300 — Поиск пятен')) {
        Get-Content "$env:LOCALAPPDATA\MAR2300\startup.txt" -ErrorAction SilentlyContinue
        throw "Unexpected window: $($process.MainWindowTitle)"
    }
} finally {
    if (-not $process.HasExited) { $process.Kill(); $process.WaitForExit() }
}
$python = "$app\python.exe"
& $python -I -B -c "import torch; print(torch.__version__); assert torch.__version__.endswith('+cpu')"
if ($LASTEXITCODE) { throw "Wrong PyTorch build" }
& $python -I -B -m unittest discover -s tests
if ($LASTEXITCODE) { throw "Unit tests failed" }
& $python -I -B packaging/linux/check.py
if ($LASTEXITCODE) { throw "GUI check failed" }
$remove = Start-Process "$app\unins000.exe" -Wait -PassThru -ArgumentList '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART'
if ($remove.ExitCode) { throw "Uninstall failed" }
exit 0
