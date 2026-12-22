param(
    [Parameter(Mandatory = $true)] [int[]] $Seeds,
    [Parameter(Mandatory = $true)] [string] $Output,
    [int] $Budget = 100,
    [double] $Horizon = 100.0
)
$ErrorActionPreference = 'Stop'
conda run --no-capture-output -n ssw python -m ssw.cli --output $Output --seeds @Seeds --budget $Budget --horizon $Horizon
