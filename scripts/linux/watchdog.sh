#!/usr/bin/env bash
# watchdog.sh — surveille le dongle UGen300 et rebind le driver hailo10h s'il se fige.
# Équivalent Linux de scripts/watchdog.py (qui fait pnputil restart côté Windows).
# Usage : ./watchdog.sh [intervalle_s]   (défaut 10) — Ctrl+C pour arrêter.
set -u
INTERVAL="${1:-10}"
DRIVER=/sys/bus/usb/drivers/hailo10h_usb
# certains noyaux exposent le driver directement sous /sys/bus/usb/drivers/
[ -d "$DRIVER" ] || DRIVER=/sys/bus/usb/drivers/hailo10h

log() { echo "$(date '+%F %T') $*"; }

rebind() {
  # rebind propre : unbind puis bind de tous les périphériques 0b05:1d6f/17ab
  local bound=0
  for iface in "$DRIVER"/*; do
    [ -d "$iface" ] || continue
    local base=${iface##*/}
    local v p
    v=$(cat "$iface/idVendor" 2>/dev/null || true)
    p=$(cat "$iface/idProduct" 2>/dev/null || true)
    if [ "$v" = "0b05" ] && { [ "$p" = "1d6f" ] || [ "$p" = "17ab" ]; }; then
      log "unbind $base ($v:$p)"
      echo "$base" > "$DRIVER/unbind" 2>/dev/null && bound=1
    fi
  done
  sleep 2
  for dev in /sys/bus/usb/devices/*; do
    [ -f "$dev/idVendor" ] || continue
    local v p
    v=$(cat "$dev/idVendor" 2>/dev/null || true)
    p=$(cat "$dev/idProduct" 2>/dev/null || true)
    if [ "$v" = "0b05" ] && { [ "$p" = "1d6f" ] || [ "$p" = "17ab" ]; }; then
      local base=${dev##*/}
      log "bind $base ($v:$p)"
      echo "$base" > "$DRIVER/bind" 2>/dev/null && bound=1
    fi
  done
  [ "$bound" -eq 1 ] && log "rebind effectué" || log "aucun périphérique à rebind"
}

log "watchdog démarré (intervalle ${INTERVAL}s, driver $DRIVER)"
while true; do
  if ! ls /dev/hailo* >/dev/null 2>&1; then
    log "ALERTE: /dev/hailo* absent -> rebind"
    rebind
  fi
  sleep "$INTERVAL"
done
