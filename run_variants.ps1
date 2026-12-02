# Option (b): rerun all modelling phases WITHOUT the 'other' class, then compare.
# Usage (in Work\):   .\run_variants.ps1
$py = ".\.venv\Scripts\python.exe"
$env:THESIS_VARIANT = "no_other"
foreach ($s in "phase2_audit", "phase3_benchmark", "phase3b_cross_dataset", "phase7_8_openset", "phase6_models") {
    Write-Host "=== $s (without other) ==="
    & $py -W ignore "src\$s.py" | Out-Null
}
Remove-Item Env:THESIS_VARIANT
& $py -W ignore src\compare_variants.py
