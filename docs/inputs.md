# Inputs and generated files

## Public LARa inputs

Use the MbientLab IMU archive from [LARa Version 2](https://zenodo.org/records/5761276). Its archive MD5, as published by Zenodo, is `6aecb8b8d557a2b6e61c7dfe164b28e8`. Keep the original CSV names and paired labels together. A `--data` path may contain the extracted subject folders directly or their parent directory; the loader searches recursively.

Each recording has a sensor CSV such as `L01_S07_R01.csv` and a corresponding `L01_S07_R01_labels.csv`, with equal row counts. Sensor rows must contain `Time` and the X/Y/Z accelerometer columns for `LA`, `LL`, `N`, `RA` and `RL`. The label CSV must contain `Class` and the 11 columns listed in `mosaic/settings.py`.

The selected recordings are fixed in `PAPER_RECORDINGS`. The loader also checks that each selection is among the longest available recordings for that subject/scenario. Explicit choices preserve the original selection where recording lengths tie. No separate subject metadata spreadsheet or manually created reference file is needed.

The release uses five magnitude features in this order:

| Feature | Sensor prefix | Placement |
|:--|:--|:--|
| `mag1` | `LA` | Left arm |
| `mag2` | `LL` | Left leg |
| `mag3` | `N` | Neck |
| `mag4` | `RA` | Right arm |
| `mag5` | `RL` | Right leg |

The signal magnitude for a unit is `sqrt(x*x + y*y + z*z)`. Sensor order is part of the model definition and must remain the same at training and inference.

## Generated files

Keep raw data and generated outputs outside the code repository. `prepare` creates:

```text
prepared-t5/
├── prepared.json             # configuration, selected inputs and file hashes
├── lara/S07/...              # links to the external public recordings
├── lara_compute/S07/...      # derived training data and long activity instances
└── grnd_truth/S07/...        # references derived from supplied public attributes
```

Other selected subjects use the same layout. The links in `lara/` point to the original data, so keep that data in place. Neither command modifies the linked files.

A model run creates:

```text
grp-t5/
├── configuration.json
├── environment.json
├── completion.json          # hashes of the completed run's artifacts
├── summary.json
├── activity_scores.csv
├── training/<subject>/<recording>/
│   ├── reduced_samples.csv
│   ├── training.csv
│   └── models.joblib
└── activities/<subject>/<activity>/
    ├── segment_features.csv
    ├── reduced_features.csv
    ├── predictions.csv
    └── metrics.json
```

For a penalty sweep, `--models-from` reuses a locally generated completed run with the same prepared inputs, representation and seeds. Such runs record the source model path rather than creating another training directory. Only load model files generated locally by this workflow.

## Kitchen input requirements

Kitchen evaluation needs aligned IMU recordings, the high-level activity intervals, semantic targets derived from the [Verb Attribute Embeddings](https://github.com/uwnlp/verb-attributes), and additional time-stamped sub-activity reference annotations. Those sub-activity annotations are absent from the public dataset and are not distributed with this repository.

An adapter must preserve sensor order, align the recording and interval time bases, associate each CAU with its semantic target, and supply the sub-activity reference intervals used for evaluation. The LARa commands do not read Kitchen files. Downloading the verb-attribute CSV supplies semantic information; it does not supply the missing temporal references.
