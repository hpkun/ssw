$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Push-Location $root
$previousPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = if ($previousPythonPath) { "$(Join-Path $root 'src');$previousPythonPath" } else { Join-Path $root 'src' }
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    while ($true) {
        Write-Host "`n========================================"
        Write-Host '  SSW 杀伤网构建优化实验平台'
        Write-Host '========================================'
        Write-Host '当前模型：三目标离散杀伤网构建'
        Write-Host '基准实例：benchmark_v1（10 个实例）'
        Write-Host '[1] 检查运行环境'
        Write-Host '[2] 运行全部自动测试'
        Write-Host '[3] 第一阶段：生成/验证基准实例'
        Write-Host '[4] 打开最近一次实验结果'
        Write-Host '[0] 退出'
        $choice = Read-Host '请选择'
        if ($choice -eq '0') { break }
        if ($choice -in @('1','2','3')) {
            if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
                Write-Host '未找到 conda。请先安装 Conda 并创建 ssw 环境。'
                continue
            }
            if ($choice -eq '1') { & conda run --no-capture-output -n ssw python -m ssw check }
            elseif ($choice -eq '2') { & conda run --no-capture-output -n ssw python -m pytest -q }
            else {
                & conda run --no-capture-output -n ssw python -m ssw phase1
                if ($LASTEXITCODE -eq 0) {
                    $open = Read-Host '是否打开最近结果目录？(y/N)'
                    if ($open -eq 'y') {
                        $latest = Get-ChildItem -LiteralPath (Join-Path $root 'results') -Directory -Filter 'phase1_*' |
                            Sort-Object Name -Descending | Select-Object -First 1
                        if ($latest) { Start-Process explorer.exe -ArgumentList $latest.FullName }
                    }
                }
            }
            if ($LASTEXITCODE -ne 0) { Write-Host "命令失败，退出码：$LASTEXITCODE" }
            continue
        }
        if ($choice -eq '4') {
            $resultRoot = Join-Path $root 'results'
            if (-not (Test-Path -LiteralPath $resultRoot)) { Write-Host '尚无实验结果。'; continue }
            $latest = Get-ChildItem -LiteralPath $resultRoot -Directory -Filter 'phase1_*' |
                Sort-Object Name -Descending | Select-Object -First 1
            if ($latest) { Start-Process explorer.exe -ArgumentList $latest.FullName }
            else { Write-Host '尚无实验结果。' }
            continue
        }
        Write-Host '请输入 0—4。'
    }
} finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
