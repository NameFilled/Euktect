#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 && $# -ne 3 ]]; then
    echo "Usage: render_graphlan_panel.sh annotation_directory new_output_directory [annotation_receipt.json]" >&2
    exit 2
fi

annotations=$1
output=$2
command -v graphlan_annotate.py >/dev/null
command -v graphlan.py >/dev/null
for input in unique_taxnomy.txt global.txt node.txt background.txt ring.txt; do
    [[ -s "$annotations/$input" ]] || { echo "Missing input $annotations/$input" >&2; exit 2; }
done
if [[ $# -eq 3 ]]; then
    python3 - "$annotations" "$3" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

directory, receipt = [Path(arg).absolute() for arg in sys.argv[1:]]
if receipt.resolve() != receipt or directory.resolve() != directory:
    raise SystemExit("Expected physical annotation inputs and receipt")
note = json.loads(receipt.read_bytes())
if not note.get("bound_mash_classification_sha256"):
    raise SystemExit("Annotation receipt does not bind a Methods Mash classification")
for name in ("unique_taxnomy.txt", "global.txt", "node.txt", "background.txt", "ring.txt"):
    path = directory / name
    if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != note["outputs_sha256"].get(name):
        raise SystemExit(f"GraPhlAn layer differs from its receipt: {name}")
PY
fi
mkdir -- "$output"
export MPLBACKEND=Agg
tree="$annotations/unique_taxnomy.txt"
for layer in global node background ring; do
    annotated="$output/$layer.xml"
    graphlan_annotate.py --annot "$annotations/$layer.txt" "$tree" "$annotated"
    tree=$annotated
done
graphlan.py "$tree" "$output/Fig3h_tree.pdf" --dpi 1200 --size 3.5
