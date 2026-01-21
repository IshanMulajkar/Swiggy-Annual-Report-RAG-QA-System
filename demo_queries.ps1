$BASE_URL = "http://localhost:5000"

Write-Host "=========================================="
Write-Host "Swiggy RAG QA - Demo Queries"
Write-Host "=========================================="

# [1] Health Check
Write-Host "`n[1] Health Check..."
Invoke-RestMethod "$BASE_URL/health" | ConvertTo-Json -Depth 10

# [2] Business Model
Write-Host "`n[2] Query: What is Swiggy's business model?"
Invoke-RestMethod "$BASE_URL/qa" -Method POST -ContentType "application/json" -Body (@{
    question = "What is Swiggy's business model?"
    top_k = 5
} | ConvertTo-Json) | ConvertTo-Json -Depth 10

# [3] Revenue
Write-Host "`n[3] Query: What was Swiggy's revenue in 2023?"
Invoke-RestMethod "$BASE_URL/qa" -Method POST -ContentType "application/json" -Body (@{
    question = "What was Swiggy's revenue in 2023?"
} | ConvertTo-Json) | ConvertTo-Json -Depth 10

# [4] Unanswerable
Write-Host "`n[4] Query: Weather (should say I don't know)"
Invoke-RestMethod "$BASE_URL/qa" -Method POST -ContentType "application/json" -Body (@{
    question = "What will be the weather tomorrow?"
} | ConvertTo-Json) | ConvertTo-Json -Depth 10

# [5] Competitors
Write-Host "`n[5] Query: Competitors"
Invoke-RestMethod "$BASE_URL/qa" -Method POST -ContentType "application/json" -Body (@{
    question = "Who are Swiggy's main competitors?"
} | ConvertTo-Json) | ConvertTo-Json -Depth 10

# [6] Stats
Write-Host "`n[6] Vector Store Stats"
Invoke-RestMethod "$BASE_URL/stats" | ConvertTo-Json -Depth 10

Write-Host "`n=========================================="
Write-Host "Demo Complete!"
Write-Host "=========================================="
