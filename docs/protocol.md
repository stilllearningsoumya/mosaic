# Experiment and evaluation protocol

## Partitioning and feature construction

The experiment uses the fixed longest-recording choices for subjects S07–S14 listed in `mosaic/settings.py`. Each recording supplies its own CAU training instances and longer test activity instances. This is a within-recording protocol, not a held-out-subject experiment.

Contiguous class-labelled instances of duration at most `T` supply training data; instances longer than `T` are evaluated as complex activities. The default is `T = 5 s`. Changing `T` changes both the training data and the remaining test activities.

Training starts with five per-sample IMU magnitudes. Reduction is applied within contiguous CAU-labelled blocks, followed by the original 0.5 s aggregation. A class change also closes an aggregation window. Attribute targets use a column-wise logical OR over the samples in each emitted training window.

The retained preprocessing functions preserve the original timestamp comparisons, omission of the final sample at the end of a recording, and omission of the final unfinished training aggregation buffer. CSV serialization before training aggregation is also retained. These conventions are kept explicit because changing them changes the reproduced inputs.

For prediction, change-point detection operates on the 15 accelerometer axes within each supplied long activity interval. Each resulting segment becomes a vector of five mean magnitudes, which is then transformed before semantic-attribute prediction. High-level interval boundaries define the segmentation scope; the high-level label text is not an input to the attribute classifiers.

## Transformations

| Method | Training | Inference |
|:--|:--|:--|
| GRP | Two-dimensional Gaussian random projection, seed 42 | Same ordered features, dimension and seed give the same projection |
| PCA | Two components fitted per contiguous CAU block | Independently fitted to the activity's segment vectors |
| UMAP | Two components, 15 neighbors, seed 42 | Two components, two neighbors, seed 42 |
| None | All five magnitude features | All five magnitude features |

For PCA and UMAP, an activity with fewer than four segment vectors uses the first two magnitude features as the original fallback. GRP always applies its projection. Independently fitted PCA/UMAP coordinates and fallback coordinates need not align across training and inference. These runs describe the implemented protocols, rather than a comparison in which all methods share a single fitted training-to-inference transformation. UMAP's compatibility layout is explicitly enabled in the pinned version.

The UMAP configuration is fixed to `umap-learn==0.6.0`, with `min_dist=0.1`, `spread=1.0`, Euclidean distance, spectral initialization, automatic epoch count and learning rate 1.0. Training and inference each use `fit_transform` with their respective neighbor counts above. The original CSV round trips before training-window averaging and before inference-time UMAP are preserved; this UMAP version returns the floating input dtype, which is float64 for these inputs. Each UMAP run records these settings in `configuration.json`; dependency versions are recorded in `environment.json`. Install `requirements-lock.txt` to use the verified package set, including its Numba, llvmlite and PyNNDescent dependencies.

## Attribute models

There is one model per semantic attribute. Attributes with both classes in training use `StandardScaler` followed by an RBF `SVC(C=1, gamma="auto")`. The archival single-class branch uses a random forest with 1,000 trees, maximum depth 100, out-of-bag scoring and random state 10; its predictions are necessarily the sole training class. The three-seed analysis varies the GRP and forest seeds together through 0, 1 and 2 while retaining the split and segmentation.

## Segmentation and scoring

KernelCPD uses a linear kernel, `min_size=2`, `jump=1`. PELT uses an RBF cost, `min_size=2`, `jump=5`. The main penalty is 50. The penalty study uses 25, 50 and 100 with fixed fitted attribute models.

The LARa semantic estimator assigns each segment prediction to its sensor samples. At every sample covered by a reference interval, it applies the original micro-F1 operation to the one-dimensional 11-entry binary attribute vectors, then averages the sample/reference scores within the activity. For these one-dimensional vectors, that operation equals the fraction of matching attribute entries, including zeros. It is not the positive-class-only multilabel F1 estimator. Both reference endpoints are inclusive, so a shared reference endpoint can contribute to both adjacent intervals. Overall means give each activity equal weight.

Boundary precision and recall use maximum-cardinality one-to-one matching of internal boundaries within 0.5, 1 or 2 s. Mandatory final endpoints are excluded. The original annotation-count error and mean distance from each reference end to its nearest predicted end are also saved; the latter includes final endpoints and does not penalize extra detections.

Detector timing covers fitting and predicting the change points. Inference timing covers magnitude extraction, segment aggregation, feature transformation and batched model prediction. Training, disk I/O and evaluation are excluded. Timings depend on hardware and concurrent workload and are not numerical reproduction targets.

The separate RuLSIF command uses two adjacent 50-sample windows with a 50-sample stride, `alpha=.01`, bidirectional Pearson-divergence scores, two-standard-deviation outlier handling, two-cluster K-means and Welch-test threshold `.05`. It fixes the global NumPy seed at 42 and sorts subjects and activity filenames before processing. Dependencies are pinned to `densratio==0.3.0`, `numpy==2.3.1`, `scipy==1.16.0` and `scikit-learn==1.7.0` within the full lock file. The density estimator searches the explicit grid `10**np.linspace(-3,9,13)` for both bandwidth and regularization, with `kernel_num=100` (internally capped by the window sample count). K-means uses `init='k-means++'`, `n_init=1`, `random_state=0`, `max_iter=300`, `tol=1e-4` and `algorithm='lloyd'`, making the pinned library's effective defaults explicit.

A finite Welch p-value strictly below `.05` emits intervals. A nonsignificant or undefined test emits none; `coverage.csv` and `summary.json` identify every such activity. Adjacent intervals share endpoints and the final endpoint comes from the final scoring window. `configuration.json` records all settings and the exact file order, and `completion.json` records output hashes. Comparisons must state the number of activities for which intervals were emitted; missing outputs are not assigned zero error. The legacy MAE averages each reference end's distance to its nearest predicted end, includes the activity endpoint, and does not penalize extra detections.

## Arm-involvement diagnostic

The probe uses windows with constant exclusive left-arm or right-arm involvement. A recording-specific standardized logistic regression (`C=1`, balanced class weights, LBFGS, maximum 2,000 iterations, seed 42) decodes that label from five magnitudes or the two reduced features. Recordings lacking both training classes are excluded and reported. Segment boundaries are identical across representations.

For this diagnostic, PCA/UMAP are fitted directly to the prepared CAU blocks and averaged in memory over the same training windows. At inference they are fitted to all segment vectors of each activity containing an eligible diagnostic window, with the fewer-than-four-segments fallback described above. This reproduces the diagnostic's original calculation order; it does not reuse the semantic classifiers' serialized PCA/UMAP training features. Unreduced features use mean magnitudes, and GRP uses the corresponding fixed-projection features. Arm labels select the diagnostic windows and train the logistic regression; they are not inputs to dimensionality reduction or MOSAIC's semantic predictors.

The suite launches the arm diagnostic in a fresh Python process using the same pinned interpreter. This keeps its execution independent of earlier fitted transformations in the suite and matches the standalone diagnostic workflow. The output records all window predictions, pooled and per-subject confusion matrices, bootstrap intervals, exclusions, transformation counts, input hashes, source fingerprint and package versions. The suite rejects cached analyses from a different diagnostic implementation.

The diagnostic measures decodability of the annotated arm information in the implemented representations. It does not test sensor selection or unseen-subject generalization.

## Uncertainty and reproducibility

The penalty analysis and arm probe use 10,000 paired subject-cluster bootstrap draws. Each draw resamples eight subjects with replacement and retains all activities/windows of each selected subject; the same draws are used for every method. Models are held fixed. Percentile 95% intervals describe this subject resampling, not training-seed variability. Seeds are 20261224 for the penalty analysis and 20261205 for the arm probe.

Three-seed summaries use the sample standard deviation (`ddof=1`) of the mean activity scores. Per-subject bar plots use the population standard deviation (`ddof=0`) across activities, matching the original plotting convention.

Use the pinned Python environment, explicit recording selection and saved input hashes when comparing runs. The CLI sets numerical thread counts to one before importing the numerical libraries. Configuration, package versions, predictions and completion hashes remain available in each output directory for inspection.
