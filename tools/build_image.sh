#!/usr/bin/env bash
# Builds the image under test and keeps its build's record (FUNCTIONAL-SPECS.md, "Starting
# academia, with no drome"):
#
#     bash tools/build_image.sh <namespace> <tag> <folder>
#
# Run from the repository's root. It writes to <folder> `drome-before.txt`, what containerd's
# namespace `drome` listed before the build, and `build.log`, what build.py wrote to its standard
# output, the image's digest on its last line. It only lists the images of `drome`. CI and both
# role sessions build with it, so that BS-68 judges the same record everywhere. Its exit status
# is build.py's.
set -euo pipefail

if [ $# -ne 3 ]; then
  echo "usage: bash tools/build_image.sh <namespace> <tag> <folder>" >&2
  exit 2
fi
namespace=$1 tag=$2 folder=$3

if [ "$namespace" = drome ]; then
  echo "FAIL the namespace drome is never built into: it holds what drome's own suite runs" >&2
  exit 2
fi
if ! python3 build.py --help | grep -q -- --namespace; then
  echo "FAIL build.py takes no --namespace yet, and would build into drome: nothing is built" >&2
  exit 2
fi

mkdir -p "$folder"
ctr -n drome images ls > "$folder/drome-before.txt"
python3 build.py --namespace "$namespace" --tag "$tag" | tee "$folder/build.log"
