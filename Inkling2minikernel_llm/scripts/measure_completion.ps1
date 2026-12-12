param(
    [Parameter(Mandatory = $true)]
    [string]$BaseUrl,
    [string]$Prompt = "Write a short story about a robot learning to paint. Begin with: Once upon a time,",
    [int]$MaxTokens = 64,
    [double]$Temperature = 0
)

$BaseUrl = $BaseUrl.TrimEnd("/")

$body = @{
    prompt      = $Prompt
    max_tokens  = $MaxTokens
    temperature = $Temperature
} | ConvertTo-Json

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$resp = Invoke-RestMethod `
    -Uri "$BaseUrl/v1/completions" `
    -Method Post `
    -ContentType application/json `
    -Body $body `
    -TimeoutSec 600
$sw.Stop()

$seconds = $sw.Elapsed.TotalSeconds
$tokens = [int]$resp.usage.completion_tokens

[pscustomobject]@{
    Url       = $BaseUrl
    Seconds   = [math]::Round($seconds, 3)
    Tokens    = $tokens
    TokPerSec = [math]::Round($tokens / $seconds, 2)
    Text      = $resp.choices[0].text
}
