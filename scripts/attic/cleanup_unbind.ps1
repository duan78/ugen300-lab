usbipd unbind --busid 4-2
Unregister-ScheduledTask -TaskName UGen300NightBench -Confirm:$false -ErrorAction Continue
Unregister-ScheduledTask -TaskName UGen300Runner -Confirm:$false -ErrorAction Continue
Write-Output 'ELEV DONE'
