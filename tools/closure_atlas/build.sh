#!/bin/sh
set -eu
cd "$(dirname "$0")"
${CXX:-c++} -std=c++20 -O3 -Wall -Wextra scene.cpp -o "$1" \
    -framework CoreGraphics -framework CoreText -framework CoreFoundation
