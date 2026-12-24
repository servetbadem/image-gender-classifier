# Model card · image-gender-classifier

## Intended use

An educational artifact for examining the behavior of a fixed binary CNN. Use synthetic inputs or images you have permission to process. A person's gender identity cannot be established from their appearance. Avoid decisions about people, profiling and surveillance.

## Evidence and unknowns

| Question | What the repository establishes |
| --- | --- |
| What produced the file? | Archive metadata records Keras 3.6.0 and a save date of 2024-12-09. |
| What is the input? | RGB, 250 × 250, float32, scaled by 1/255 in the original app. Resizing stretches non-square images. |
| What is the output? | A single sigmoid value s. The original app maps s > 0.5 to Erkek and the remainder to Kadın. Training label order has not been independently verified. |
| What data was used? | Dataset, consent, demographics, licenses, split strategy and training code are unavailable here. |
| How reliable is it? | No verified test set, subgroup metrics or calibration study. Accuracy and fairness are unknown. |

Artifact SHA-256

```text
05572bb7f6609453815a7f5f9d037f2089941c936a0d2b7369821e3e553b0430
```

The checksum detects accidental changes against this revision. Only load artifacts from sources you trust.

## Anatomy of a forward pass

Each block uses a valid 3 × 3 convolution with ReLU followed by 2 × 2 max pooling. For example, 250 becomes 248 and then 124. Spatial resolution decreases while the number of learned filters grows.

| Block | Channels | After convolution | After pooling |
| --- | ---: | ---: | ---: |
| 1 | 32 | 248 | 124 |
| 2 | 64 | 122 | 61 |
| 3 | 64 | 59 | 29 |
| 4 | 128 | 27 | 13 |
| 5 | 128 | 11 | 5 |

The classifier flattens 5 × 5 × 128 into 3,200 features, applies a 256-unit ReLU layer, then a sigmoid. The first dense layer alone contains 3,200 × 256 + 256 = 819,456 parameters.

## Interpreting Grad-CAM

Let z be the final logit. Use z for the original positive decision and −z for the negative one. Working before the sigmoid avoids a near-zero derivative caused by saturation. Average each channel's gradients over the 11 × 11 grid, weight its activation by that average, sum across channels, and keep both signs instead of applying the usual final ReLU. Orange represents positive evidence and violet represents negative evidence in this local approximation. Divide by the largest absolute value in each map. A zero map stays zero.

Interpolation makes an 11 × 11 grid appear smooth. Fine boundaries are unreliable. Color intensity cannot be compared across runs. A highlighted background is a reason to test a hypothesis by changing that background.

## Before reporting performance

Recover the training label schema and usage rights. Establish an independent consented evaluation set, separate identities across splits, and fix thresholds on validation data. Report class counts, confusion matrices, uncertainty intervals and calibration on held-out data. Document failure cases and the effects of lighting, cropping and image quality. These steps remain outstanding.
