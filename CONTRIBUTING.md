# Contributing

## GitHub Desktop workflow

1. Accept your repository invitation and clone the repository.
2. Click **Fetch origin**, then pull available changes from `main`.
3. Create a branch such as `eda/initial-exploration` or `model/random-forest`.
4. Make a focused change. Avoid editing the same notebook simultaneously with another teammate.
5. Review the changed files, enter a clear commit summary, and commit to your branch.
6. Publish or push your branch and open a pull request against `main`.
7. Ask a teammate to review. Merge after review, then return to `main` and pull updates.

This review workflow is a team convention; branch protection is not configured.

## Before opening a pull request

- Clear notebook outputs so transaction records and large embedded outputs are not uploaded.
- Keep raw/processed datasets, trained models, credentials, and `.env` files out of Git.
- Explain the change and how you checked it. For experiments, include feature choices, split boundaries, random seed, and metrics.
- Fit transformations and resampling only on training data. Do not tune on the test set.
- Keep dependencies in `requirements.txt` and record exact versions when reporting an experiment.

## Suggested first tasks

Create GitHub Issues for data inspection, preprocessing and temporal splits, supervised baselines, anomaly detection, and final evaluation. Assign ownership before starting.
