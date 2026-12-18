#!/usr/bin/env bash
# SUPPORT2 (Vanderbilt Biostatistics, F. Harrell; via the UCI Machine Learning Repository, dataset 880).
# Not redistributed in this repository: see the source for licensing.
set -euo pipefail
cd "$(dirname "$0")"
curl -sL -o support2.csv https://archive.ics.uci.edu/static/public/880/data.csv
echo "data/support2.csv ready ($(wc -l < support2.csv) lines)"
