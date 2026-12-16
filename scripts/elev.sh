#!/usr/bin/env bash
# elev.sh "<command>" - runs a command elevated through the UGen300Runner task.
cd /c/Users/Arnaud/Desktop/ugen300/elevated
rm -f OUT.txt
printf '%s' "$1" > CMD.txt
powershell.exe -NoProfile -Command "Start-ScheduledTask -TaskName 'UGen300Runner'"
for i in $(seq 1 720); do
  if [ -f OUT.txt ] && grep -q "=== exit" OUT.txt 2>/dev/null; then break; fi
  sleep 1
done
grep -v -a "HailoRT\] \[error\]" OUT.txt
