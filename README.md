<div align="center">

# MOSAIC

### Discovering latent sub-activities from wearable sensors

Canonical activity units · Unsupervised segmentation · Semantic-attribute prediction

[Quick start](#run-mosaic-on-lara) · [Experiments](#run-the-experiments) · [Protocol](docs/protocol.md) · [Citation](#citation)

</div>

MOSAIC identifies latent sub-activities within complex human activities from multi-IMU recordings. Short activity instances provide **canonical activity units (CAUs)** for learning semantic attributes. Within longer activity intervals, change-point detection identifies segments, and the learned model predicts their semantic representations.

```mermaid
flowchart LR
    A[Multi-IMU recordings<br/>and activity intervals] --> B{Duration threshold T}
    B -->|Short instances| C[Canonical activity units]
    C --> D[Compact features<br/>and semantic targets]
    D --> E[Semantic-attribute models]
    B -->|Longer instances| F[Change-point detection]
    F --> G[Segment features<br/>and dimensionality reduction]
    G --> H[Predicted sub-activity<br/>semantic representations]
    E --> H
    classDef input fill:#e8f1fc,stroke:#3568a3,color:#18334f;
    classDef train fill:#e8f6ef,stroke:#378360,color:#174732;
    classDef infer fill:#fff3df,stroke:#b98027,color:#614216;
    class A,B input;
    class C,D,E train;
    class F,G,H infer;
```

## Run MOSAIC on LARa

The following walkthrough uses the publicly available **LARa** sensor recordings and their supplied labels. No additional manual annotations are needed for this evaluation.

### 1. Install the Python environment

Use **Python 3.13** (verified with **3.13.5**). The pinned environment is tested on macOS with Apple silicon; no GPU is required.

```bash
git clone https://github.com/stilllearningsoumya/mosaic.git
cd mosaic
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests -v
```

[requirements.txt](requirements.txt) lists the direct dependencies. [requirements-lock.txt](requirements-lock.txt) also pins their transitive dependencies. Run the commands below from the repository root with this environment active.

### 2. Download and arrange the dataset

Download **`IMU data (annotated) _ MbientLab.zip`** from the [LARa Version 2 release on Zenodo](https://zenodo.org/records/5761276). Extract the archive outside this repository, preserving its sensor CSVs and matching `_labels.csv` files. The MotionMiners, video and optical motion-capture archives are not required.

One possible arrangement is:

```text
research/
├── mosaic/                         # this repository
├── mosaic-data/
│   └── lara/
│       └── IMU data _ MbientLab/
│           ├── S07/
│           │   ├── L01_S07_R01.csv
│           │   ├── L01_S07_R01_labels.csv
│           │   └── ...
│           ├── S08/
│           └── ...                 # keep the extracted archive structure
└── mosaic-runs/                     # generated locally by the commands below
```

The loader searches recursively, so the outer extraction-folder name does not matter. Keep only one copy of each recording beneath the data path. The experiment uses subjects **S07–S14**, five accelerometer units and 11 supplied semantic attributes. Its recording choices are explicit in [mosaic/settings.py](mosaic/settings.py).

### 3. Prepare the split and run the model

```bash
python -m mosaic prepare \
  --data ../mosaic-data/lara \
  --output ../mosaic-runs/prepared-t5 \
  --threshold 5

python -m mosaic run \
  --prepared ../mosaic-runs/prepared-t5 \
  --output ../mosaic-runs/grp-t5 \
  --method grp --detector kernelcpd --penalty 50
```

This configuration selects 21 recordings and evaluates 125 longer activity instances. The preparation command constructs the CAU training data and evaluation references from the public labels. It records the input hashes; the run command checks those hashes before training fresh models.

Inspect `summary.json` for the overall and subject-level scores, and `activity_scores.csv` for individual activities. Each activity also has its segment features, predicted attributes and boundary metrics. Models, predictions and figures are generated locally **outside Git**. Raw recordings are not modified; nonempty run directories are rejected to prevent accidental mixing of experiments.

To run the fixed UMAP comparison on this same split:

```bash
python -m mosaic run \
  --prepared ../mosaic-runs/prepared-t5 \
  --output ../mosaic-runs/umap-t5 \
  --method umap --detector kernelcpd --penalty 50 \
  --projection-seed 42 --forest-seed 10
```

UMAP uses the pinned package versions and settings described in the [protocol](docs/protocol.md#transformations). To check a repeat independently, run the same command with a different empty output directory; it will train fresh models rather than reuse the first run.

## Run the experiments

[configs/paper.toml](configs/paper.toml) specifies the thresholds, methods, seeds and bootstrap settings. The suite uses explicit configurations and reuses completed runs only after verifying their configuration and saved artifacts.

```bash
python -m mosaic suite \
  --data ../mosaic-data/lara \
  --output ../mosaic-runs/experiments \
  --experiments main thresholds seeds penalties representations arm

python -m mosaic plot \
  --suite ../mosaic-runs/experiments \
  --output ../mosaic-runs/figures
```

To start with a shorter run, use `--experiments main`. Add the desired experiment names on a later invocation using the same output directory. After changing code or configuration, use a new output directory.

| Experiment | What it runs |
|:--|:--|
| `main` | GRP with two features, KernelCPD penalty 50, duration threshold 5 s |
| `thresholds` | Duration thresholds 2, 3, 4 and 5 s; a separate split for each |
| `seeds` | Three runs with seeds 0, 1 and 2; the 5 s train/test split stays fixed |
| `penalties` | KernelCPD and PELT at penalties 25, 50 and 100; fitted attribute models stay fixed |
| `representations` | Five unreduced magnitudes, GRP, PCA and UMAP |
| `arm` | A linear arm-involvement diagnostic with paired subject-bootstrap intervals |

All plots are built from the outputs of these commands. Per-subject representation/threshold plots show the mean and standard deviation across activities; the penalty and arm-diagnostic plots use subject-cluster bootstrap 95% confidence intervals. See [the protocol notes](docs/protocol.md) for the precise estimators and transformation conventions.

The archived RuLSIF segmentation baseline is available separately:

```bash
python -m mosaic rulsif \
  --prepared ../mosaic-runs/prepared-t5 \
  --output ../mosaic-runs/rulsif-t5
```

It retains the original significance-gated interval generation with explicit estimator settings and deterministic file order. `coverage.csv` reports whether each activity emitted intervals; `activity_scores.csv` contains the corresponding count and timing errors. Configuration, package versions and output hashes are saved alongside them. Run the command again with a different empty output directory to check an independent repeat. Its output is separate from the full-coverage KernelCPD/PELT evaluation; see the [protocol](docs/protocol.md#segmentation-and-scoring) for the coverage and timing conventions.

## Using Kitchen recordings

Running MOSAIC on the Kitchen dataset additionally requires **sub-activity reference annotations**, which are not included in the publicly available version of that dataset. Kitchen also uses the **Verb Attribute Embeddings CSV**, obtainable from the [verb-attributes project](https://github.com/uwnlp/verb-attributes).

The commands above provide the LARa data adapter. Applying the workflow to Kitchen requires a corresponding adapter for its sensor layout, activity intervals, verb embeddings and additional reference annotations. These dataset-specific inputs are not interchangeable with LARa's supplied motion attributes. See [the input guide](docs/inputs.md) for the required information.

## Repository guide

```text
mosaic/
├── __main__.py       # command-line entry point
├── data.py           # public-data selection and duration-based partitioning
├── features.py       # magnitude features, reduction and aggregation
├── pipeline.py       # segmentation, model fitting and attribute prediction
├── evaluation.py     # semantic and temporal-boundary metrics
├── probe.py          # arm-involvement analysis
├── analysis.py       # experiment summaries and bootstrap intervals
├── plots.py          # figures from generated outputs
├── suite.py          # configured experiment runner
├── rulsif.py         # archival segmentation baseline
└── legacy/           # retained preprocessing and RuLSIF conventions
configs/              # experiment parameters
docs/                 # input and evaluation details
tests/                # synthetic protocol checks
```

## Citation

**TBA** — the MOSAIC citation will be added here.

```bibtex
% MOSAIC citation: TBA
```

Please also cite [LARa: Creating a Dataset for Human Activity Recognition in Logistics Using Semantic Attributes](https://doi.org/10.3390/s20154083) when using the dataset. The dataset and verb attributes retain their own licenses and citation requirements.

## License

The code is available under the [GNU General Public License v3.0](LICENSE).
