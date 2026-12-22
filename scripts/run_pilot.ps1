$ErrorActionPreference = 'Stop'
$runOutput = "outputs/run_pilot_$(Get-Date -Format yyyyMMdd_HHmmss)"
conda run --no-capture-output -n ssw python -m ssw.cli --output $runOutput --seeds 1001 1002 1003 --budget 100 --horizon 100
