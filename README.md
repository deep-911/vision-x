# Vision-X — Diabetic Retinopathy Classification

A frozen ResNet-18 classifies retinal images into two groups using APTOS grades 0–1 as non-referable and 2–4 as referable. The interactive study compares two decisions on the same **364 internal test images**. It runs entirely in the browser using aggregate results.

![Two measured thresholds for the same model. Selected results include 125 true positives, 202 true negatives, 27 false positives and 10 false negatives.](docs/vision-x.png)

## Findings

Lowering the threshold caught **5 more referable images** and produced **11 more false positives**. Four of the extra detections were grade 2 and one was grade 4. Nine of the additional false positives were grade 1. Six of 33 grade 4 images were still missed.

| Cutoff | Sensitivity | Specificity | Accuracy | Misses | False positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default 0.5000 | 88.89% | 93.01% | 91.48% | 15 | 16 |
| Selected 0.3299 | 92.59% | 88.21% | 89.84% | 10 | 27 |

Test ROC-AUC was **0.9688**. The [threshold rule](results/thresholds_validation.csv) maximized specificity subject to at least 95% sensitivity on validation, breaking ties by higher sensitivity. The full cutoff in the [test results](results/thresholds_test.csv) is 0.32987257838249207. Validation sensitivity reached 96.03%, while test sensitivity fell short of the experimental target.

**Limits.** The default test result was already known when the thresholds were compared. Only validation scores entered threshold selection. Exact-file deduplication leaves near-duplicates and patient overlap unresolved. The findings are exploratory. No independent clinical validation has been performed.

## Run the study website

Run `python build.py` with Python 3.11+ and open `dist/index.html`. The build uses the Python standard library and the checked-in [aggregate tables](results/). No model, dataset or inference service is required. The retinal illustration is an original drawing. The site makes no prediction requests.

For HTTP preview, run `python -m http.server 8000 --bind 127.0.0.1 --directory dist`. [Netlify configuration](netlify.toml) builds with `python3 build.py` and publishes only `dist/`.

## Reproduce the experiment

1. Obtain authorized access to the [pre-split APTOS 2019 collection](https://www.kaggle.com/datasets/mariaherrerot/aptos2019) and check [the source competition terms](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules). The hosted copy lists its license as unknown. No redistribution rights are assumed. Keep images, row-level metadata, saved notebook outputs and checkpoints private.
2. Place the three CSVs (`train_1.csv`, `valid.csv`, `test.csv`) and their `train_images`, `val_images` and `test_images` directories in `private/aptos2019/`, or set `APTOS_ROOT` to that dataset directory. The loader supports nested image folders.
3. In a separate Python environment install `python -m pip install -r notebooks/requirements.txt`. Start Jupyter with that environment and run the notebooks from the [notebooks directory](notebooks/). The first training run downloads ImageNet weights. Training writes to the ignored `private/` directory. Set `VISION_X_WORK` to a fresh folder for each run to preserve earlier checkpoints.
4. Run [data exploration](notebooks/01_data_exploration.ipynb), [training](notebooks/02_model_training.ipynb) and [evaluation](notebooks/03_model_evaluation.ipynb) in order. Evaluation writes fresh tables under the working directory without replacing the reference results. Hardware and package versions can affect new runs.

The audit found 46 duplicate groups spanning splits. Six groups with conflicting binary labels were excluded. One copy per remaining hash was retained, prioritizing test, then validation, then training. The cleaned counts were 2,802 / 362 / 364. RGB inputs were resized with padding to 224 × 224 and normalized using ImageNet statistics. Only the linear layer's 513 parameters were trained. The [five-epoch run](results/history.csv) used a Tesla T4, batch size 8, seed 42, Adam at 0.001 and binary cross-entropy with logits. Epoch 5 had the lowest validation loss.

## Checks

- `python -m unittest discover -s tests` checks the build, tables and notebook hygiene.
- For browser tests, install `python -m pip install playwright`, run `python -m playwright install chromium`, then run `python tests/browser.py` after building. The tests start a temporary local server.
