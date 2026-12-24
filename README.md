# Image Gender Classifier

[![Tests](https://github.com/servetbadem/image-gender-classifier/actions/workflows/test.yml/badge.svg)](https://github.com/servetbadem/image-gender-classifier/actions/workflows/test.yml)
**Python 3.12** · TensorFlow / Keras · Streamlit · Turkish interface

A hands-on lab for exploring how a binary image classifier makes decisions. Start with a landscape drawn from three shapes. There is no person in the picture, yet the network produces a score of **0.99636**.

![Synthetic landscape, three transformations and a signed Grad-CAM overlay from the bundled network](docs/experiment.png)

The network has a single sigmoid output. It always returns a number, even when the question makes no sense for the input. There is no face detector, abstention mechanism or verified calibration.

> A person's gender identity cannot be inferred reliably from appearance. The labels here reproduce the original app's convention. Use this repository to study model behavior and failure cases. Avoid using it to classify or make decisions about people.

[Run locally](#run-locally) · [Guided experiment](#guided-experiment) · [Model card](docs/MODEL_CARD.md) · [Implementation plan](docs/PLAN.md)

## Run locally

Use 64-bit Python 3.12. The trained artifact is included in the repository. The first dependency installation downloads TensorFlow and can take several minutes.

```bash
git clone https://github.com/servetbadem/image-gender-classifier.git
cd image-gender-classifier
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Leave the upload field empty to reproduce the landscape experiment. If TensorFlow reports missing MSVCP140 DLLs on Windows, install the Microsoft Visual C++ x64 Redistributable and reopen the terminal.

## Guided experiment

1. **Hold the threshold at 0.50.** All four images receive the same label. Looking at the labels alone hides the effect of reflection.
2. **Move the threshold to 0.95.** The mirrored and grayscale inputs cross the decision boundary. The model weights and scores stay fixed.
3. **Compare the overlay.** The target stays tied to the default 0.50 decision. Orange and violet show positive and negative contributions in a signed variant of Grad-CAM. The landscape produces only negative values here. Standard Grad-CAM would clip them to zero. Spatially averaged gradients can miss evidence that the final dense layers use at specific positions.
4. **Export the JSON report.** It includes the artifact hash, source type, scores, labels, threshold and explanation target. The file contains no image bytes or original filename.

| Input | Sigmoid score | Change from original | Label at 0.95 |
| --- | ---: | ---: | --- |
| Original | 0.99636 | 0 | Erkek |
| Horizontal reflection | 0.93391 | −0.06245 | Kadın |
| Grayscale | 0.94425 | −0.05211 | Kadın |
| Gaussian blur, radius 3 | 0.99997 | +0.00361 | Erkek |

Measured on Windows CPU using the bundled model. Last digits may vary across platforms. These values describe a single synthetic control. They provide no estimate of accuracy.

## Follow one image through the code

| Stage | What to inspect | Source |
| --- | --- | --- |
| Decode | JPEG/PNG, 8 MiB and 12 MP limits, EXIF orientation, white alpha background | [images.py](lab/images.py) |
| Transform | Resize to 250 × 250, construct four RGB variants, scale to [0, 1] | [images.py](lab/images.py) |
| Infer | Verify SHA-256, run five convolution blocks and a dense head with 1,097,473 total parameters | [model.py](lab/model.py) |
| Explain | Differentiate the signed logit against 128 feature maps on an 11 × 11 grid | [model.py](lab/model.py) |
| Inspect | Compare scores, change the threshold and export a report | [app.py](app.py) |

Only the network is cached by the app. Uploaded images are processed on the Streamlit server. Run locally for private experiments and only use images you have permission to process.

## Verify and reproduce

```bash
python -m pip check
python -m unittest discover -s tests -v
python -m lab.preview
```

The [tests](tests/test_lab.py) cover invalid inputs, transparency, normalization, threshold ties, empty heatmaps, agreement with the original Keras network and a Streamlit interaction. [GitHub Actions](.github/workflows/test.yml) runs the checks on pushes and pull requests. The last command regenerates the figure above from the actual network.

If the artifact hash check fails, compare your file with the [model card](docs/MODEL_CARD.md) before loading it. Training data, class indices and held-out metrics were unavailable in the original repository. The model card explains what would be needed for a defensible evaluation.
