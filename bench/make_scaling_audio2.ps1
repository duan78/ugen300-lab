# make_scaling_audio2.ps1 - five more one-window English clips for bench_whisper_scaling.py
# (6 to 30 words), so the decoder cost per token is fitted on eight points instead of three.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$outDir = Join-Path $PSScriptRoot "audio_scaling"
$clips = @(
  @{ name = 'en_x6';  voice = 'Microsoft Zira Desktop';  rate = 0; text = 'Please close the door behind you.' },
  @{ name = 'en_x9';  voice = 'Microsoft Zira Desktop';  rate = 0; text = 'The train to Lyon leaves from platform six.' },
  @{ name = 'en_x17'; voice = 'Microsoft David Desktop'; rate = 0; text = 'Our team met the customer on Tuesday and agreed on a new delivery schedule for the autumn.' },
  @{ name = 'en_x20'; voice = 'Microsoft Zira Desktop';  rate = 1; text = 'Despite the heavy rain, the outdoor concert went ahead and the crowd stayed until the last song of the evening.' },
  @{ name = 'en_x30'; voice = 'Microsoft David Desktop'; rate = 3; text = 'The engineers reviewed every test report twice, compared the results with last year data, and concluded that the new design was both safer and cheaper to build in large numbers.' }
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
