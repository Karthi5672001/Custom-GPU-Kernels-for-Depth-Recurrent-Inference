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
try {
    $resp = Invoke-RestMethod `
        -Uri "$BaseUrl/v1/completions" `
        -Method Post `
        -ContentType application/json `
        -Body $body `
        -TimeoutSec 600
} catch {
    $sw.Stop()
    Write-Error "Could not connect to $BaseUrl - is the server running and listening on that port? Details: $($_.Exception.Message)"
    exit 1
}
$sw.Stop()

if ($null -eq $resp -or $null -eq $resp.usage) {
    throw "Response from $BaseUrl has no usage object (streaming response?): $($resp | ConvertTo-Json -Depth 4 -Compress)"
}

$seconds = $sw.Elapsed.TotalSeconds
$tokens = [int]$resp.usage.completion_tokens

[pscustomobject]@{
    Url       = $BaseUrl
    Seconds   = [math]::Round($seconds, 3)
    Tokens    = $tokens
    TokPerSec = [math]::Round($tokens / $seconds, 2)
    Text      = $resp.choices[0].text
}
