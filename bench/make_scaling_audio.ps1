# make_scaling_audio.ps1 - extra English clips for bench_whisper_scaling.py: three clips that fit in
# one 10 s window with different word counts (sparse / medium / dense speech), same voice family as
# bench/audio. Output: bench/audio_scaling/<name>.wav + .txt
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$outDir = Join-Path $PSScriptRoot "audio_scaling"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$clips = @(
  @{ name = 'en_s4';  voice = 'Microsoft David Desktop'; rate = 0; text = 'The lamp is on.' },
  @{ name = 'en_m11'; voice = 'Microsoft David Desktop'; rate = 0; text = 'The committee will review the quarterly budget next Monday morning.' },
  @{ name = 'en_d27'; voice = 'Microsoft David Desktop'; rate = 3; text = 'Engineers tested the new sensor board for three weeks and found that power use dropped fifteen percent while every unit on the line stayed within tolerance.' }
)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($c in $clips) {
  $synth.SelectVoice($c.voice); $synth.Rate = $c.rate
  $synth.SetOutputToWaveFile((Join-Path $outDir ($c.name + '.wav')), $fmt)
  $synth.Speak($c.text); $synth.SetOutputToNull()
  [IO.File]::WriteAllText((Join-Path $outDir ($c.name + '.txt')), $c.text, (New-Object Text.UTF8Encoding $false))
}
$synth.Dispose()
Get-ChildItem $outDir -Filter *.wav | ForEach-Object { "built " + $_.Name + " " + $_.Length }
