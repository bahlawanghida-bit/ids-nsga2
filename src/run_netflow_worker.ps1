param([int]$Worker)
Set-Location "D:\Documents\Ms-Degree\MASTERS\AI-Research\ids-nsga2-multidataset"
$log = "results\netflow\worker$Worker.log"
"worker $Worker started $(Get-Date -Format s)" | Tee-Object -FilePath $log
& .\.venv\Scripts\python.exe -u src\experiments_netflow.py 1 10 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
"worker $Worker finished $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
