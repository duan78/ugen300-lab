---
name: monitor-long-runs-every-5-min
description: During long unattended runs (bench, flash, overnight jobs) Arnaud
  wants a status check every 5 minutes, reported each time even if all is well
metadata:
  node_type: memory
  type: feedback
  originSessionId: sess_eaddaad9-11f7-4350-a270-ce153c8b26ad
---

When a long job is running unattended on Arnaud's machine (UGen300 bench, firmware flash, overnight run), check its state every 5 minutes and report each check — including the uneventful ones (what step it is on, device present or not, processes left, task state).

**Why:** 2026-12-15, UGen300 bench evening — several runs silently sat stuck or waiting for a replug while Arnaud believed they were progressing; he explicitly asked "suis toutes les 5 min pour qu'on soit sûr que tout tourne correctement" and earlier said "il faut que tu travailles toute la nuit".

**How to apply:** launch a background `sleep 290; <status command>` so each check wakes the agent and triggers a short report; start it right after launching the job, not on request. Status = log tail of the job + device/process/task state. Related: [[verify-before-promising-unattended]], [[ugen300-usb-setup-facts]].
