# Replication guide

**When Names Mislead: The Impact of Misleading Identifiers on LLM-Based Program Repair**  
Davide Frova · Neural Code Analysis · USI, Fall 2026

## Reproduce the report from saved records

From the repository or extracted archive root, use Python 3.12:

```sh
cd project/codebase
python3 verify_replication.py
python3 verify_luna_comparison.py
python3 report_intervals.py
python3 -m unittest discover -s tests -v
```

These checks need neither credentials, a GPU, network access nor Docker. They
validate the matched inputs and raw-response hashes, recompute the saved
evaluation summaries, reproduce the report's task-paired intervals, and derive
the same-line split from the actual mutation and the exact renamed identifier.
They read the **saved** test decisions, not newly executed patches.

Expected: 46 tasks, 276 trials per reviewer; initially test-passing code flagged
with descriptive vs. misleading names: Qwen **9/46 vs. 24/46**, Luna
**22/46 vs. 22/46**. Test-passing patches on deliberately buggy inputs:
**96/138** (Qwen) and **134/138** (Luna). Same-line split: **22 overlapping,
24 separate**. Qwen's descriptive-to-misleading paired difference is **+32.6 pp**
(95% interval **+17.4 to +47.8**); Luna's is **0.0 pp** (**−13.0 to +13.0**).
An unavailable verdict is not a negative verdict.

## Where the records live

| Stage | Saved files (relative to this directory) |
| --- | --- |
| Starting-code generation and screening | `runs/full_batch_numpy/` |
| Name suggestions and case validation | `suggestions/names_full_pool_v1/`, `runs/names_full_pool_v1/`, `prepared/names_full_pool_v1/` |
| Matched requests, manifests, per-trial grades | `reviews/full_pool_v1/` and `reviews/luna_full_dec15/` |
| Raw reviewer output and settings | `runs/full_pool_review_v1/` and `runs/luna_full_dec15/` |
| Reused 36-trial Luna pilot, not counted twice | `reviews/second_reviewer_pilot_dec15/`, `runs/luna_pilot_dec15/` |
| Archived runner versions and implementation | `provenance/`, top-level Python scripts, prompt text files and `Dockerfile.tests` |

The repository includes earlier development runs. The standalone ZIP includes
the runs needed for the final analysis, not every exploratory run, the report PDF,
or local tooling. After extraction, use `shasum -a 256 -c SHA256SUMS.txt`
(or `sha256sum -c SHA256SUMS.txt` on Linux) at the archive root.

## Optionally regrade saved replacements

Use Docker on a supported host. The original grading image ID and 20-second
timeout are recorded in each `evaluation/config.json`. To try regrading with a
locally rebuilt image, build with the archived Dockerfile. A rebuild may have a
different image ID; use fresh output directories and compare results rather
than overwriting evidence.

```sh
docker build -f Dockerfile.tests -t nca-python-tests:numpy1.26.4 .
out=$(mktemp -d)
python3 analyse_reviews.py --prepared reviews/full_pool_v1 \
  --responses runs/full_pool_review_v1 --output "$out/qwen"
python3 analyse_reviews.py --prepared reviews/luna_full_dec15 \
  --responses runs/luna_full_dec15 --output "$out/luna"
```

The runner uses network-disabled containers with no host mounts or forwarded
credentials. The supplied test suites are functional checks, not a proof of
semantic correctness. Fresh model inference is unnecessary for replication;
it requires separate model access and may produce different outputs.
See [implementation notes](README.md) for environments and collection steps.
Keep API keys outside the archive and repository.

## Data attribution

Task descriptions and tests come from [McEval-Hard](https://huggingface.co/datasets/Devy1/mceval-hard)
(Python split, revision `cd68f995c9fe6635642eb1fa80cee4ae8c2b5052`),
derived from [McEval](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/McEval)
by Shen et al. The reproduced/adapted benchmark material is under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The benchmark is used here for review and repair; names and mutants were
constructed for this study. Model generations and evaluation records are
identified separately.
