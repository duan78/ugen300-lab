#!/bin/bash
# ASUS step 9 with full output kept, then the image upload and identification.
echo "=== fw-update (5.3.0) start $(date +%T)"
hailo_usb_loader fw-update > /tmp/step9.log 2>&1
echo "exit $? at $(date +%T)"
cat /tmp/step9.log
sleep 30
lsusb | grep -i -E '0b05'
echo "=== rfs-upload"
hailo_usb_loader rfs-upload 2>&1 | tail -6
sleep 20
lsusb | grep -i -E '0b05'
echo "=== identify"
hailortcli fw-control identify 2>&1 | tail -7
