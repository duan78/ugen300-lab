# stop_hailo_service.ps1 - stops the Hailo USB service for a controlled test (elevated).
Set-Service hailo_usb_service -StartupType Disabled
Stop-Service hailo_usb_service -Force
Start-Sleep -Seconds 2
Get-Service hailo_usb_service | Format-Table Name,Status -AutoSize
