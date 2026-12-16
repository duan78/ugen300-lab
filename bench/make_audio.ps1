# make_audio.ps1 - builds the Whisper test set with the Windows speech synthesizer.
# Each clip is a 16 kHz mono 16-bit WAV in bench/audio, with <name>.txt (spoken text)
# and <name>.lang (ISO language) next to it.
# Usage: powershell -File make_audio.ps1
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$outDir = Join-Path $PSScriptRoot "audio"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$clips = @(
  @{ name = 'en_5s';   voice = 'Microsoft David Desktop'; lang = 'en'; text = 'The quick brown fox jumps over the lazy dog while the rain falls gently on the quiet village.' },
  @{ name = 'en_30s';  voice = 'Microsoft Zira Desktop';  lang = 'en'; text = 'Good morning everyone, and thank you for joining the project review. Over the past three weeks the engineering team has been testing the new sensor board, and the results are encouraging. Power consumption dropped by fifteen percent, which gives us two extra days of battery life in the field. The remaining issue is the calibration step, which still takes almost four minutes per unit on the production line. Manufacturing asked us to bring that under one minute before the end of the quarter. Quality assurance will start the next test campaign on Monday, and the report is expected within ten working days. If the results hold, we can move to the pilot build as planned.' },
  @{ name = 'en_60s';  voice = 'Microsoft David Desktop'; lang = 'en'; text = 'Ladies and gentlemen, welcome to the lecture this evening on the history of the railway. In 1804 the first steam locomotive pulled a load of iron along a track in South Wales, and by the middle of the century trains were carrying passengers between every major city in Europe. The engineers of that era faced problems that sound familiar today. They had to agree on a standard track gauge, they argued about safety brakes, and they worried that speeds of thirty miles an hour might be harmful to the human body. Stations became the proud gateways of their towns, and hotel chains, timetables and lunch baskets grew up around them. The telegraph lines that ran beside the tracks were the first data network, letting a dispatcher know where every train was. When the automobile arrived many branch lines closed, but high speed rail has brought the passengers back. Today a train leaves Paris and arrives in Lyon two hours later, and the same journey took most of a day a century ago.' },
  @{ name = 'fr_5s';   voice = 'Microsoft Hortense Desktop'; lang = 'fr'; text = 'Le renard brun rapide saute par-dessus le chien paresseux pendant que la pluie tombe doucement sur le village.' },
  @{ name = 'fr_30s';  voice = 'Microsoft Hortense Desktop'; lang = 'fr'; text = 'Bonjour a tous, et merci d etre presents pour la revue de projet de ce jour. Pendant les trois dernieres semaines, l equipe d ingenierie a teste la nouvelle carte de capteurs, et les resultats sont encourageants. La consommation energetique a baisse de quinze pour cent, ce qui nous donne deux jours d autonomie supplementaires sur le terrain. Le point qui reste a resoudre est l etalonnage, qui prend encore pres de quatre minutes par unite sur la chaine de production. La fabrication nous a demandes de descendre sous la minute avant la fin du trimestre. L assurance qualite lancera la prochaine campagne d essais lundi, et le rapport est attendu sous dix jours ouvrables. Si les resultats se confirment, nous pourrons passer a la phase pilote comme prevu.' },
  @{ name = 'fr_60s';  voice = 'Microsoft Hortense Desktop'; lang = 'fr'; text = 'Mesdames et messieurs, bienvenue a la conference de ce soir sur l histoire du chemin de fer. En 1804, la premiere locomotive a vapeur a tracte une charge de fonte le long d une voie au pays de Galles, et au milieu du siecle suivant les trains reliaient deja toutes les grandes villes d Europe. Les ingenieurs de cette epoque ont rencontre des problemes qui nous sont familiers. Il fallait se mettre d accord sur l ecartement des rails, on debattait des freins de securite, et certains craignaient qu une vitesse de trente milles a l heure ne soit nocive pour le corps humain. Les gares sont devenues les portes fieres de leurs villes, et les hotels, les horaires et les paniers repas se sont developpes autour d elles. Les lignes de telegraphe posees le long des voies formaient le premier reseau de donnees, qui permettait a un aiguilleur de savoir ou se trouvait chaque train. Quand l automobile est arrivee, beaucoup de lignes secondaires ont ferme, mais la grande vitesse a ramene les voyageurs. Aujourd hui un train quitte Paris et arrive a Lyon deux heures plus tard, alors que le meme voyage durait presque une journee il y a un siecle.' }
)

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($c in $clips) {
  $wav = Join-Path $outDir ($c.name + '.wav')
  $synth.SelectVoice($c.voice)
  $synth.SetOutputToWaveFile($wav, $fmt)
  $synth.Speak($c.text)
  $synth.SetOutputToNull()
  [IO.File]::WriteAllText((Join-Path $outDir ($c.name + '.txt')), $c.text, (New-Object Text.UTF8Encoding $false))
  [IO.File]::WriteAllText((Join-Path $outDir ($c.name + '.lang')), $c.lang)
  Write-Output ("built " + $c.name)
}
$synth.Dispose()
