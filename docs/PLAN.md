# Implementation plan

Preserve the saved network and the original decision rule. Make each step observable and reproducible.

1. **Baseline** — Inspect the Keras archive, record the hash, input shape, output activation and label assumptions. Isolate the Python runtime. Verify that the network loads without training state.
2. **Input pipeline** — Bound encoded size and decoded pixels, reject invalid and animated files, orient before resizing, convert to RGB and normalize. Check shape, range and failure paths.
3. **Inference** — Separate the decision rule from TensorFlow. Validate the artifact and output. Compare original, reflected, grayscale and blurred inputs in a batch. Explain the original class with Grad-CAM and handle zero gradients.
4. **Interactive lab** — Provide a local synthetic example, upload flow, score breakdown, adjustable decision threshold, spatial explanation, and a downloadable numerical report. Show limitations before upload.
5. **Verification** — Run deterministic unit tests, a real-model smoke test and a Streamlit session test. Reproduce these checks in CI. Confirm predictions against the original preprocessing on standard RGB input.
6. **Documentation** — Write a model card, explain the experiments with measured examples, include setup, troubleshooting and architecture in the README. State which questions require training records or a labeled evaluation set.
7. **Release** — Review tracked files, check the original model hash, confirm the remote branch and local working tree, commit, push and verify the remote revision.
