# Euktect

Euktect uses HyenaDNA to identify eukaryotic sequences in metagenomic assemblies and to support eukaryotic MAG refinement. The revised manuscript models, benchmark FASTAs, MAGs and Supplementary Datasets 1–6 are available in [Figshare v2](https://doi.org/10.6084/m9.figshare.29345837.v2). Earlier model and dataset files remain in [Figshare v1](https://doi.org/10.6084/m9.figshare.29345837.v1) and the [GitHub model releases](https://github.com/NameFilled/Euktect/releases).

## Quick start on CPU

Clone the repository and install the inference dependencies. The command-line tools use the bundled standalone implementation from [HyenaDNA](https://github.com/HazyResearch/hyena-dna/tree/d553021b483b82980aa4b868b37ec2d4332e198a). CPU inference needs neither CUDA nor a compiled Flash Attention extension.

```sh
git clone https://github.com/NameFilled/Euktect.git
cd Euktect
python -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
python -m pip install -r requirements.txt
```

For NVIDIA GPU inference, follow the [GPU installation guide](docs/gpu-installation.md) to set up a CUDA-enabled environment and verify GPU access. The [Bioconda package](https://bioconda.github.io/recipes/euktect/README.html) is the historical installation for its published command-line tools.

Download and extract `model_ckpt_cfg.zip` from [Figshare v2](https://doi.org/10.6084/m9.figshare.29345837.v2). Keep the JSON configurations next to their `*_inference.pt` files. To check the installation, generate one synthetic 500 bp fragment and score it.

```sh
python -c 'print(">example\n" + "ACGT" * 125)' > example.fasta
python predict.py --input example.fasta --output prediction.csv \
  --ckpt model_ckpt_cfg/superkingdom/euktect_500bp_inference.pt --device cpu
```

The CSV contains `sequence_id`, `label_0_probability` through `label_3_probability`, and `predict_label` for the revised superkingdom models. The class order is 0 Eukaryote, 1 Bacteria, 2 Archaea, 3 Virus. Fixed-length predictions require A/C/G/T fragments of the model's input length. Use `--benchmark-fragments` for the published cross-length benchmark protocol.

## MAG refinement

Predict contig probabilities using the three models in the extracted Figshare v2 bundle.

```sh
python predict.py --input mag.fasta --models-dir model_ckpt_cfg \
  --output mag-probabilities.csv --device cpu
```

The downstream workflow skips contigs of at most 500 bp. It routes the remaining contigs to the 500, 1000 or 1500 bp model, scores at most ten windows, and applies softmax to the mean window logits. A selected window containing an ambiguous base produces an error naming the contig. For the archived Fig. 3 MQ geometry, `--archived-mq` uses the historical 1500 bp window policy. Use it for matching MQ inputs whose eligible contigs route to the 1500 bp model.

Install [EukCC](https://github.com/Finn-Lab/EukCC) and its database, and make the executable available on `PATH` or provide `--eukcc /path/to/eukcc`. For the published runs, the reference tool version was EukCC 2.1.2. Specify the input MAG grade. LQ candidates are searched for an HQ solution first, then for an MQ solution. MQ candidates are searched for an HQ solution.

```sh
python refine.py --fasta mag.fasta --prob-file mag-probabilities.csv \
  --workdir mag-refinement --eukcc-db /path/to/eukcc-db --input-mag-quality LQ --threads 4
```

Use `--archived-search` to select the first passing point as in the archived Fig. 3 search. The default search continues toward a smaller passing threshold among visited points. Output includes the threshold CSV in `report/` and a passing FASTA in `refined_result/`, when available. Per-point EukCC logs are in `runs/`. Use a fresh work directory for a repeat of the same MAG stem.

## Historical model releases and Fig. 5

The legacy `--cfg checkpoint.yaml --ckpt checkpoint.ckpt` syntax is supported. For the tensor-only Figshare v2 Fig. 5 exports, pass the `*_inference.pt` path. The matching JSON is read automatically. Historical FASTA scoring uses the original public CLI's padding, separator token and last-position decoder. The archived panel-specific preprocessing is needed to reproduce historical Fig. 5 evaluations.

- The fungal phylum model labels follow the release order. Ascomycota, Basidiomycota, Blastocladiomycota, Chytridiomycota, Cryptomycota, Microsporidia, Mucoromycota, Olpidiomycota, Sanchytriomycota and Zoopagomycota.
- The Candida classifiers are binary at each rank. Class 0 is the target group and class 1 is the remaining group at the preceding rank. The archive calls the order-level model `Serinales_order.ckpt`, while the historical README referred to Saccharomycetales. Use the checkpoint and cohort label from the corresponding archive.

## Paper reproduction

Start with the [reproduction guide](reproduction/README.md) and download the required archives from [Figshare v2](https://doi.org/10.6084/m9.figshare.29345837.v2).

- **Regenerate figure panels.** Extract `Euktect_supplementary_datasets_1-6.zip` and follow [Rebuild the figure layers](reproduction/README.md#rebuild-the-figure-layers). The guide includes separate steps for the Fig. 3h tree and the Fig. 5c 4-mer clustering.
- **Re-run Euktect benchmark inference.** Extract `euk_benchmark.zip` and `model_ckpt_cfg.zip`, then follow [Fig. 2g–h model scoring](reproduction/README.md#fig-2gh-model-scoring) for the species-level Test set and the taxonomic Leaveout test set. Use the CPU setup above or the [GPU setup](docs/gpu-installation.md).
- **Repeat MAG refinement.** Extract `all_MAG.zip` for the published example and follow [MAG refinement](#mag-refinement). See [Raw-input coverage](reproduction/README.md#raw-input-coverage) for the inputs required to repeat the cohort analyses.

## Citation

Peng Y, Ji B, Wang Y, et al. Euktect: Enhanced Eukaryotic Sequence Detection and Classification in Metagenomes via the DNA Language Model. bioRxiv (2025). [Preprint DOI](https://doi.org/10.1101/2025.06.19.660294)
