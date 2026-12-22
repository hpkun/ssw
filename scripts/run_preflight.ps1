$ErrorActionPreference = 'Stop'
conda run --no-capture-output -n ssw python -m pytest -q
$runOutput = "outputs/run_preflight_$(Get-Date -Format yyyyMMdd_HHmmss)"
conda run --no-capture-output -n ssw python -m ssw.cli --output $runOutput --seeds 1001 --budget 10 --horizon 100
