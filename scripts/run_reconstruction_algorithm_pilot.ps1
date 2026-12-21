param(
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$outputDir = Join-Path $projectRoot 'outputs/reconstruction_algorithm/pilot_compare_136_n40_g30_r5_v1'
$entryPoint = Join-Path $projectRoot 'examples/reconstruction_algorithm/paper_patching_experiments.py'
$configPath = Join-Path $outputDir 'pilot_run_config.json'
$parametersPath = Join-Path $outputDir 'parameters.json'
$config = [ordered]@{
    experiment = 'compare'
    nodes = 136
    network_seed = 1001
    scenario_seed = 901
    runs = 5
    population = 40
    generations = 30
    candidate_limit = 256
    horizon = 120
    conda_environment = 'ssw'
}

if (Test-Path -LiteralPath $outputDir) {
    if (-not $Resume) {
        throw "Output directory already exists: $outputDir. Use -Resume only for this same pilot."
    }
    if (-not (Test-Path -LiteralPath $parametersPath)) {
        throw "Cannot resume: parameters.json is missing from $outputDir"
    }
    if (-not (Test-Path -LiteralPath $configPath)) {
        throw "Cannot resume: pilot_run_config.json is missing from $outputDir"
    }
    $savedConfig = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
    $savedNames = @($savedConfig.PSObject.Properties.Name)
    if ($savedNames.Count -ne $config.Count) {
        throw 'Cannot resume: pilot parameter set differs from this script.'
    }
    foreach ($name in $config.Keys) {
        if ($name -notin $savedNames -or $savedConfig.$name -ne $config[$name]) {
            throw "Cannot resume: pilot parameter '$name' differs."
        }
    }
    $savedParameters = Get-Content -LiteralPath $parametersPath -Raw | ConvertFrom-Json
    foreach ($name in @('nodes', 'network_seed', 'scenario_seed', 'population',
                        'generations', 'candidate_limit', 'horizon')) {
        if ($savedParameters.context.$name -ne $config[$name]) {
            throw "Cannot resume: parameters.json field '$name' differs."
        }
    }
    if ((@($savedParameters.variants | ForEach-Object { $_[0] }) -join ',') -ne 'G,P,TM') {
        throw 'Cannot resume: existing experiment is not G/P/TM compare.'
    }
} else {
    if ($Resume) {
        throw "Cannot resume: output directory does not exist: $outputDir"
    }
    New-Item -ItemType Directory -Path $outputDir | Out-Null
    $config | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $configPath -Encoding UTF8
}

$logPath = Join-Path $outputDir ("pilot_{0}_{1}.log" -f
    (Get-Date -Format 'yyyyMMdd_HHmmss_fff'), [guid]::NewGuid().ToString('N').Substring(0, 8))
function Write-Status([string]$message) {
    $message | Tee-Object -FilePath $logPath -Append
}

try {
    Get-Command conda -ErrorAction Stop | Out-Null
    Write-Status "Pilot configuration: $configPath"
    Write-Status "Output: $outputDir"
    Write-Status "Log: $logPath"
    Push-Location $projectRoot
    try {
        # Conda selects the environment for this process; shell activation is unnecessary.
        $previousPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & conda run --no-capture-output -n ssw python $entryPoint `
                --experiment compare --nodes 136 --network-seed 1001 `
                --scenario-seed 901 --runs 5 --population 40 --generations 30 `
                --candidate-limit 256 --horizon 120 --output $outputDir 2>&1 |
                Tee-Object -FilePath $logPath -Append -ErrorAction Stop
            $pythonExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $previousPreference
        }
    } finally {
        Pop-Location
    }
    if ($pythonExitCode -ne 0) {
        throw "Python experiment failed with exit code $pythonExitCode. See $logPath"
    }

    $requiredFiles = @('parameters.json', 'case.json', 'scenario.json',
        'candidate_stats.csv', 'pareto_fronts.json', 'reference_front.json',
        'run_summary.csv', 'convergence.csv', 'metrics_summary.csv',
        'representative_solutions.json')
    foreach ($name in $requiredFiles) {
        if (-not (Test-Path -LiteralPath (Join-Path $outputDir $name) -PathType Leaf)) {
            throw "Missing required result: $name"
        }
    }
    foreach ($name in @('execution_traces', 'figures')) {
        $directory = Join-Path $outputDir $name
        if (-not (Test-Path -LiteralPath $directory -PathType Container) -or
            -not (Get-ChildItem -LiteralPath $directory -File | Select-Object -First 1)) {
            throw "Missing or empty result directory: $name"
        }
    }

    $case = Get-Content -LiteralPath (Join-Path $outputDir 'case.json') -Raw | ConvertFrom-Json
    $scenario = Get-Content -LiteralPath (Join-Path $outputDir 'scenario.json') -Raw | ConvertFrom-Json
    $fronts = Get-Content -LiteralPath (Join-Path $outputDir 'pareto_fronts.json') -Raw | ConvertFrom-Json
    $reference = Get-Content -LiteralPath (Join-Path $outputDir 'reference_front.json') -Raw | ConvertFrom-Json
    $runs = @(Import-Csv -LiteralPath (Join-Path $outputDir 'run_summary.csv'))
    $frontRecords = @($fronts.PSObject.Properties | ForEach-Object { $_.Value })
    if ($case.seed -ne 1001 -or $scenario.seed -ne 901 -or @($scenario.affected).Count -eq 0) {
        throw 'Case or D/I scenario does not match the fixed pilot configuration.'
    }
    if ($frontRecords.Count -ne 15 -or $runs.Count -ne 15) {
        throw "Expected 15 runs; found $($frontRecords.Count) Pareto records and $($runs.Count) summary rows."
    }
    if (@($reference.empirical_front).Count -eq 0) {
        throw 'The shared empirical reference front is empty.'
    }
    foreach ($algorithm in @('G', 'P', 'TM')) {
        $algorithmRuns = @($runs | Where-Object { $_.algorithm -eq $algorithm })
        $algorithmFronts = @($frontRecords | Where-Object { $_.algorithm -eq $algorithm })
        if ($algorithmRuns.Count -ne 5 -or $algorithmFronts.Count -ne 5 -or
            (@($algorithmRuns | ForEach-Object { [int]$_.repeat } | Sort-Object -Unique) -join ',') -ne '1,2,3,4,5') {
            throw "Expected five unique repeats for $algorithm."
        }
        foreach ($row in $algorithmRuns) {
            $expectedSeed = 1001 * 1000000 + 901 * 100 + [int]$row.repeat
            if ([int64]$row.algorithm_seed -ne $expectedSeed) {
                throw "Unexpected summary algorithm seed: $($row.run_id)"
            }
        }
    }
    foreach ($record in $frontRecords) {
        if (@($record.solutions).Count -eq 0) {
            throw "Empty Pareto front: $($record.run_id)"
        }
        $expectedSeed = 1001 * 1000000 + 901 * 100 + [int]$record.repeat
        if ($record.algorithm_seed -ne $expectedSeed -or
            $record.signature.algorithm_seed -ne $expectedSeed) {
            throw "Unexpected algorithm seed: $($record.run_id)"
        }
        if ((@($record.signature.failed_nodes) -join ',') -ne
            (@($scenario.failed_nodes) -join ',') -or
            (@($record.signature.failed_edges) -join ',') -ne
            (@($scenario.failed_edges) -join ',')) {
            throw "Scenario differs between algorithms: $($record.run_id)"
        }
    }
    $candidateRows = @(Import-Csv -LiteralPath (Join-Path $outputDir 'candidate_stats.csv'))
    if ($candidateRows.Count -eq 0 -or
        (@($candidateRows.algorithm | Sort-Object -Unique) -join ',') -ne 'G,P,TM') {
        throw 'Candidate statistics are missing G, P, or TM.'
    }
    foreach ($row in $candidateRows) {
        if ($row.candidate_count -notmatch '^\d+$' -or
            $row.retained_count -notmatch '^\d+$' -or
            [int]$row.retained_count -gt [int]$row.candidate_count -or
            $row.deadline_retained -notmatch '^\d+$' -or
            $row.sampled -notmatch '^(True|False)$' -or
            $row.deadline_constraint_active -notmatch '^(True|False)$' -or
            $row.deadline_exceeded -notmatch '^\d+$') {
            throw "Invalid candidate statistics for $($row.algorithm)/$($row.target_id)/$($row.loop_type)."
        }
    }
    $active = @($candidateRows | Where-Object { $_.deadline_constraint_active -eq 'True' }).Count
    $exceeded = ($candidateRows | Measure-Object -Property deadline_exceeded -Sum).Sum
    $files = @(Get-ChildItem -LiteralPath $outputDir -Recurse -File)
    $bytes = ($files | Measure-Object -Property Length -Sum).Sum
    Write-Status "Verified 15 runs: G=5, P=5, TM=5. Independent verification and plots completed."
    Write-Status "Deadline diagnostics: active rows=$active; exceeded candidates=$exceeded."
    Write-Status "Results at report time: $($files.Count) files; $bytes bytes."
    Write-Status "Pilot completed successfully."
} catch {
    $message = $_.Exception.Message
    Write-Status "Pilot failed: $message"
    throw
}
