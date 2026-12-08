#!/bin/sh
# Replot revised figure layers from the extracted Figshare v2 Supplementary Datasets.
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 SUPPLEMENTARY_DATASETS_DIRECTORY NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
scripts=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
data=$1
out=$2
rscript=${RSCRIPT:-Rscript}
inputs="$scripts/inputs"
python_cmd=${PYTHON:-python3}
(
    cd "$inputs"
    sha256sum -c SHA256SUMS
)
(
    cd "$data"
    sha256sum -c SHA256SUMS
)
mkdir -- "$out"
"$rscript" "$scripts/render_testset_panels.r" --paper-layout \
    "$data/Supplementary_Dataset_2/panel_scores.csv" "$out/Fig2"
"$rscript" "$scripts/render_virus_benchmark_panel.r" --supplementary-layout \
    "$data/Supplementary_Dataset_3/supplementary_fig2_scores.csv" "$out/SupplementaryFig2"
mag="$data/Supplementary_Dataset_5"
"$rscript" "$scripts/render_mag_refinement_panels.r" --paper-layout "$mag" "$mag" "$mag" "$out/Fig3"
"$rscript" "$scripts/render_ksgb_panel.r" --paper-layout \
    "$mag/top20.csv" "$mag/classified_mags.csv" "$out/Fig3/Fig3i.pdf"
food="$data/Supplementary_Dataset_4"
ibd="$data/Supplementary_Dataset_6"
"$rscript" "$scripts/render_food_and_ibd_abundance.r" --paper-layout \
    "$food" "$food/merged_proportions.csv" "$food/all_key_targets_proportion.csv" \
    "$ibd" "$scripts/food_style" "$out/Fig4"
"$rscript" "$scripts/render_ibd_rf_panels.r" --paper-layout "$ibd" "$out/Fig4RF"
"$rscript" "$scripts/render_training_panels.r" "$inputs/training_curves" "$out/Training"
"$python_cmd" "$scripts/render_binning_simulation.py" "$inputs/binning_simulation" "$out/SupplementaryFig3"
"$rscript" "$scripts/render_refinement_quality.r" --paper-layout "$inputs/mag_quality" "$out/SupplementaryFig4"
mkdir "$out/SupplementaryFig5"
"$rscript" "$scripts/render_supp5.r" "$inputs/kegg_rind/kegg_plot_points.csv" "$out/SupplementaryFig5" \
    "$inputs/kegg_rind/receipt.json"
"$rscript" "$scripts/render_fungal_phylum_panels.r" "$inputs/fungal_scores" "$out/Fig5"
"$rscript" "$scripts/render_tnf_paper_layer.r" "$inputs/tnf_4mer" "$out/Fig5/Fig5c.pdf"
"$python_cmd" "$scripts/replay_fig5d.py" "$inputs/embedding/cluster_visualization2.png" "$out/Fig5/Fig5d.pdf"
"$rscript" "$scripts/render_candida_f1.r" "$inputs/candida/fig5f_archived_f1_points.csv" "$out/Fig5/Fig5f.pdf"
"$rscript" "$scripts/render_cheese_panels.r" "$inputs/candida" "$out/Fig5Cheese"
