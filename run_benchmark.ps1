param(
    [int]$Trials = 5,
    [float]$Duration = 2.0
)

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " Diff-MoveIt: Running Automated Monte Carlo Benchmark ($Trials Trials/Condition)" -ForegroundColor Green
Write-Host " [Logging results to diff_moveit_benchmark_results.csv]" -ForegroundColor Yellow
Write-Host "======================================================================" -ForegroundColor Cyan

wsl -d Ubuntu-22.04 bash -i -c "python3 /mnt/c/Users/droni/Desktop/robot/src/diff_moveit_bringup/scripts/benchmark_runner.py --trials $Trials --duration $Duration"

Write-Host "[SUCCESS] Benchmark completed. Generating publication figures..." -ForegroundColor Green
wsl -d Ubuntu-22.04 bash -i -c "python3 /mnt/c/Users/droni/Desktop/robot/scripts/generate_publication_figures.py"
Write-Host "[SUCCESS] All publication figures and CSV logs updated in paper/figures/." -ForegroundColor Cyan
