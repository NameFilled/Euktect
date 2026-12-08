# Reproducing the revised Euktect manuscript

Download `euk_benchmark.zip`, `model_ckpt_cfg.zip`, `all_MAG.zip` and `Euktect_supplementary_datasets_1-6.zip` from [Figshare v2](https://doi.org/10.6084/m9.figshare.29345837.v2). [Figshare v1](https://doi.org/10.6084/m9.figshare.29345837.v1) preserves the original release. The paper uses the version-specific DOI for the revised data.

## Rebuild the figure layers

The following entry point checks the SHA-256 lists for the bundled inputs and the extracted supplementary tables. It regenerates the scientific panels used in the revised manuscript. The standalone tree has its own GraPhlAn command.

Use R with `ggplot2`, `jsonlite`, and `digest`. The reference run used R 4.4.3 and ggplot2 4.0.5. Use Python 3.11 for the pinned plotting and clustering dependencies.

```sh
python3.11 -m venv .venv-plots
. .venv-plots/bin/activate
python -m pip install -r reproduction/requirements-plot.txt
PYTHON=python sh reproduction/render_public_panels.sh Euktect_supplementary_datasets_1-6 panels
```

The output directory must be new. This command writes 43 panel PDFs and intermediate tables.

- **Fig. 2a–e and Supplementary Fig. 1** use archived training curves, comparisons and four-class score summaries in `inputs/training_curves`.
- **Fig. 2g–h and Supplementary Fig. 2** use the published benchmark summaries and group-level values in Supplementary Datasets 2 and 3.
- **Fig. 3b–g/i and Supplementary Fig. 4** use Supplementary Dataset 5 and the matched MAG quality summaries in `inputs/mag_quality`.
- **Fig. 4a–f** uses the food and IBD summary tables in Supplementary Datasets 4 and 6.
- **Fig. 5a–b and Supplementary Fig. 6** use the archived confusion counts, length-stratified F1 summaries, and reference counts.
- **Fig. 5c–d** uses the revised 4-mer plot points and the archived Fig. 5d point layer, respectively. The computation below rebuilds Fig. 5c from numeric features. Fig. 5d replays the recorded raster point layer.
- **Fig. 5f–h** uses archived rank-wise F1, cheese abundance, and annotation summaries.
- **Supplementary Fig. 3** uses the frozen binning-simulation summaries. **Supplementary Fig. 5** displays the ten reported rind pathway rows. Its checksum-bound table also records the core contrast for validation of the display rule.

The schematics and manuscript page composition are outside the panel scripts. The GitHub inputs contain compact derived plotting tables, a normalized feature matrix, and the archived embedding layer. Checkpoints and large benchmark and MAG files remain on Figshare.

### Fig. 3h tree

Install [GraPhlAn at the verified revision](https://github.com/biobakery/graphlan/tree/dc97f4feb0bb0bf3fa210e2699a86c5e476a647e) and make `graphlan_annotate.py` and `graphlan.py` available on PATH. The annotation receipt binds the inputs to the 819-MAG classified cohort.

```sh
inputs=reproduction/inputs/mag_tree
bash reproduction/render_graphlan_panel.sh "$inputs" tree "$inputs/receipt.json"
```

The output is `tree/Fig3h_tree.pdf`, the tree and ring layers. Outer labels and legends are manuscript layout elements.

### Fig. 5c clustering and embedding

```sh
python reproduction/recompute_tnf.py tnf-recomputed
Rscript reproduction/render_tnf_paper_layer.r tnf-recomputed Fig5c-recomputed.pdf
```

The script fits K-means and UMAP on the frozen 1,000 × 256 normalized feature matrix. To compute the features from the exact archived 1,000-fragment notebook cohort, add `--cohort /path/to/1000_0.csv`. The script checks the source hash before feature extraction. The underlying model embedding for Fig. 5d is preserved as an archival layer. The order and identity of the original embedding cohort remain unresolved.

## Fig. 2g–h model scoring

The benchmark archive contains the species-level Test set and the taxonomic Leaveout test set. Each partition contains 500, 1000 and 1500 bp FASTAs and their fragment manifests. For example, score 1000 bp Test set fragments with the 500 bp model:

```sh
cell=euk_benchmark/test_set/1000bp
python predict.py --input "$cell/benchmark.fasta" --benchmark-fragments \
  --ckpt model_ckpt_cfg/superkingdom/euktect_500bp_inference.pt --output scores.csv
python reproduction/score_eukaryote_benchmark.py "$cell/fragment_manifest.csv" scores.csv groups.csv
```

The 500 bp model averages probabilities over nonoverlapping 500 bp chunks. The 1000 bp model averages the probabilities from the first and last 1000 bp of a 1500 bp fragment. Longer models receive shorter fragments at their actual length. Each FASTA fragment contributes one prediction. The CLI uses FP32. Supplementary Dataset 2 contains the reported score summaries, including the H100 BF16 inference runs for the longer models and the archived competitor outputs.

## Raw-input coverage

The [MAG refinement workflow](../README.md#mag-refinement) takes one input MAG through Euktect scoring and EukCC. The workflow was exercised with EukCC 2.1.2 and database 1.2 on the published `original_SRR28523193_bin.2_HQ.fa` from `all_MAG.zip`. Supplementary Dataset 5 also supplies the 427-candidate summary and final MAG catalogue. Re-running the entire candidate cohort requires the original pre-refinement FASTAs and fixed EukCC and Mash reference databases.

The Fig. 4 raw-input pipeline also needs sample assemblies, reads, annotated-gene inputs, and the reference databases. The public Supplementary Datasets supply accessions and downstream aggregate results. Independent raw-data reruns of all figures and exact historical retraining are beyond these figure replay scripts. For Fig. 5, some archived record-level predictions and the separate cheese-analysis checkpoint branch are outside the public model bundle.
