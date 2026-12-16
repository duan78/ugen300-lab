ls -la /local/workspace/hailo_virtualenv/bin | grep -i -E "python|pip" | head -12
echo "PATH=$PATH" | cut -c1-200
which -a python3 pip pip3 2>&1
python3 -c "import sys; print(sys.executable, sys.prefix); print([p for p in sys.path if 'packages' in p])"
ls /local/workspace/hailo_virtualenv/lib/python3.10/site-packages | grep -i -E "^(torch$|torch-|hailo_sdk_client$|hailo_dataflow)" | head
ls -ld /home/hailo/.local 2>&1 | head -2
