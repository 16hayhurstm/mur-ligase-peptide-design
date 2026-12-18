#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: bash scripts/prepare_md_uma_reference.sh SOURCE_CIF UMA_CCD OUTPUT_DIR"
    exit 2
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python "$repo_root/python/prepare_md_ligand.py" \
    --structure "$1" \
    --ccd "$2" \
    --out-dir "$3" \
    --expected-source-sha256 dba58d35a1eeedf1440abe536c930422cedadd5763d799bfc996761710a05689 \
    --expected-ccd-sha256 1efc8757b1ffa8a82d060f6e68cf92de9e0ed345f022af4eb6566a22e1c32eaf \
    --component UMA \
    --chain E \
    --ph 7.4 \
    --deprotonate O2A O2B O20 \
    --expected-charge -3 \
    --justification \
    "Initial near-neutral-pH MD pilot: deprotonate both diphosphate OH groups and the alanine carboxyl group, giving UMA -3. Bound-site protonation remains a modelling assumption."
