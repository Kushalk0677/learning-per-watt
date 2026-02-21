#!/bin/bash
echo ""
echo " LpW Learning Study Tool"
echo " ------------------------"
echo ""
command -v python3 &>/dev/null || { echo "ERROR: Python 3 not found. Get it at python.org"; exit 1; }
pip3 install requests psutil pynvml -q 2>/dev/null || pip install requests psutil pynvml -q 2>/dev/null
python3 study.py
