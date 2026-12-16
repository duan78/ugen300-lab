cd /ugen300/custom_models && python3 tools/verify_har.py _downloads/mobilenetv4_conv_small 2>&1 | grep -v "^\[info\]\|Info\]" | tail -12
