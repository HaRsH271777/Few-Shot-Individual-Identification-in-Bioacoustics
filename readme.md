# Few-Shot Individual Identification in Bioacoustics

A research codebase for **few-shot individual identification** from bioacoustic recordings using an **embedding network** (a.k.a. `EmbeddingNet`) trained on one taxon (notably zebra finches) and evaluated for **cross-species / cross-taxa transfer**, including birds, mammals, and insects.

This repo includes:
- Core model + spectrogram dataset pipeline
- A set of evaluation scripts demonstrating cross-taxa generalization
- Pretrained weights used across evaluations

---

## Key idea

Train an embedding model for individual identity on a source dataset, then perform identification in new domains with limited examples (**few-shot**). The primary claim demonstrated by the included evaluations is strong transfer across distant taxa.

---

## Repository structure (high level)

- `src/`
  - `model.py` — **EmbeddingNet** architecture (**core**)
  - `dataset.py` — spectrogram generation + data loading (**core**)
  - evaluation scripts (multiple): cross-taxa experiments and ablations
- `models/`
  - `embedding_net_best.pth` — main pretrained model checkpoint used by evaluations (**core**)
- `results/` — outputs/plots (generated)
- `visualization_notebooks/` — notebooks for visualizing results/embeddings
- `model_architecture.ipynb` + `champion_model_architecture.png` — model documentation/diagram
- `check_gpu.py` — quick CUDA availability test

---

## Critical files for reproduction

Must-have:
1. `models/embedding_net_best.pth` — the trained zebra finch model used for transfer evaluations
2. `src/model.py` — defines `EmbeddingNet`
3. `src/dataset.py` — includes spectrogram generation used by evaluation scripts
4. Key evaluation scripts (examples below)

---

## Key evaluation scripts (highlights)

The repo contains multiple evaluation pipelines. Notable ones referenced in your original `README.txt`:

- `src/strategic_minimal_evaluation.py` — initial cross-species testing (birds)
- `src/new_datasets_evaluation.py` — mammal tests (e.g., cat / Fukushima2015)
- `src/cicadidae_evaluation.py` — cross-phylum testing (cicadas)
- `src/orthoptera_evaluation.py` — cross-phylum testing (crickets/grasshoppers)

There are also extended/optimized variants and additional diagnostics in `src/`.

---

## Setup

### 1) Create a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2) Install dependencies

This repo does not currently include a pinned `requirements.txt`. Install your dependencies based on imports used in `src/` (commonly `torch`, `numpy`, `pandas`, audio/spectrogram tooling, etc.), or create a `requirements.txt` for your environment.

If you want, I can generate a `requirements.txt` by scanning imports across the `src/` directory.

---

## GPU check (optional)

```bash
python check_gpu.py
```

---

## Running evaluations

Most experiments are run directly as scripts from the project root, e.g.:

```bash
python src/strategic_minimal_evaluation.py
```

If a script expects specific dataset paths (often under `data/external/...`), ensure the dataset folders and metadata CSVs exist as expected.

### Dataset metadata mentioned in the repo

From `README.txt`, expected metadata includes:
- `data/external/Cicadidae.csv`
- `data/external/Orthoptera.csv`
- `data/external/csv/csv/*.csv` (bird metadata in Stowell format)

---

## Important note about model filename mismatch

Your original `README.txt` notes that some evaluation scripts reference:

- `embedding_net_balanced.pth`

…but the actual included checkpoint is:

- `models/embedding_net_best.pth`

You can fix this by either:
- updating the scripts to load `embedding_net_best.pth`, or
- renaming/copying the file to match what the scripts expect.

---

## Results summary (as described in README.txt)

The included scripts collectively demonstrate a set of successful evaluations across tested species, including cross-phylum transfer (Bird → Insect), suggesting strong generality in learned bioacoustic embeddings.

(For scientific claims, please rely on your experiment logs in `results/` and the evaluation scripts’ outputs.)

---

## License

No license file is currently included. Consider adding a `LICENSE` if you plan to share or reuse this code.

---

## Citation

If you have an associated paper, preprint, or report, add a BibTeX entry here for proper attribution.
