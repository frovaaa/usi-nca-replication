# Neural Code Analysis project

Python experiments on identifier names and LLM code review. Work through the
project with Davide; explain any server command and wait for his go-ahead before
executing it remotely. The server performs inference; the Mac evaluates code in
restricted Docker containers.

## Current results

- Starting-code preparation: 227 Qwen generations, 129 supplied-test passes with
  NumPy available. Passing tests is an operational label, not proof of correctness.
- Final naming preparation: all 129 passing baselines screened, 62 unsupported
  cases logged, 67 naming requests, 46 structurally/test-valid six-variant cases.
- Full review run: 276 responses, 264 parsed and 12 malformed. All 146 returned
  replacements were tested: 135 passed and 11 failed by assertion.
- Initially passing code flagged as buggy: descriptive 9/46 parsed verdicts,
  neutral 13/45, misleading 24/46. Test-passing repairs of buggy inputs: 31/46,
  30/46 and 35/46 total requests respectively. Two replacements broke initially
  passing code, both under misleading names. Missing verdicts remain explicit.

Read [the full results](reviews/full_pool_v1/evaluation/RESULTS.md), the
[project notes](../notes/progress.md) and the [midway report](../report/report.pdf).
The older manual three-task pilot is separate: it used two renamed variables;
the full run uses one. Semantic name quality/specification alignment was not
audited before the full run. Findings are exploratory and mixed, not a claim
that misleading names worsen every outcome.

## Main files

- `main.ipynb`: exploration and manual pilot construction.
- `harness.py`: starting-code generation and local Docker testing.
- `suggest.py`, `preparation_prompt.txt`: one-variable naming suggestions, alone
  or batched. Output is original/descriptive/misleading names, or null.
- `prepare_variants.py`: assign neutral names, apply checked renamings and try
  deterministic mutations until all three buggy variants fail by assertion.
- `review.py`, `review_prompt.txt`: prepare blinded requests and collect reviews.
- `analyse_reviews.py`: verify frozen reviews and test returned replacements.

The current runner fixes result detection after test output with no newline.
Prior runner/collector versions are preserved in `provenance/`; batch software
snapshots and hashes distinguish versions. Do not resume an older frozen run
with changed software/settings or overwrite earlier evaluations.

## Local environment and tests

The local analysis/test commands need standard-library Python and Docker.
Docker Desktop must be running; build the test image when its tag is absent:

```bash
docker build -f Dockerfile.tests -t nca-python-tests:numpy1.26.4 .
python3 -m unittest discover -s tests -v
```

Containers have no network, GPU, host mounts or forwarded credentials, and use
an unprivileged user, read-only root and resource limits. They are functional
test containers, not an adversarial anti-cheating grader. Infrastructure failures
stop evaluation instead of counting as model failures.

## Server environment

The tested USI environment is Python 3.12.16, torch 2.5.1+cu121, transformers
4.46.3, accelerate 1.1.1 and numpy 1.26.4. Dataset loading used datasets 3.1.0,
pyarrow 18.1.0, pandas 2.2.3 and huggingface-hub >=0.23.2,<1.0. Model and dataset
revisions are pinned in scripts/configs. Qwen2.5-Coder-7B-Instruct runs in FP32,
eager attention and greedy decoding because FP16 produced nonfinite scores.
No model was trained or fine-tuned.

## Completed batch commands (reference)

These commands show the workflow already executed. Preserve the existing outputs;
use a new folder for a new policy or evaluation. Generation records attempts
without automatically retrying failures or interruptions.

```bash
# Mac: prepare naming inputs; tests remain in local manifests.
python3 suggest.py prepare-batch --source runs/full_batch_numpy --after -1 --limit 129 --output suggestions/names_full_pool_v1
# Server: after transferring only the collector and test-free request bundle.
python suggest.py generate-batch --requests batch_requests.json --output runs/names_full_pool_v1
# Mac: after downloading the server responses.
python3 prepare_variants.py --input suggestions/names_full_pool_v1/task_* --responses runs/names_full_pool_v1 --output prepared/names_full_pool_v1
python3 review.py prepare-batch --cases prepared/names_full_pool_v1 --output reviews/full_pool_v1
# Server: upload review.py and the review requests, keeping manifests on the Mac.
python review.py generate --requests full_pool_review_requests.json --output runs/full_pool_review_v1
# Mac: after downloading reviews; matching settings resume without retesting patches.
python3 analyse_reviews.py --prepared reviews/full_pool_v1 --responses runs/full_pool_review_v1 --output reviews/full_pool_v1/evaluation
```

The naming model supplies semantic names; Python supplies `value_1` and mutations.
Mutation ordering and a 20-attempt cap are fixed. Unsupported scopes, collisions,
invalid suggestions and mutations without qualifying assertion failures are logged.
Code/tests remain unchanged apart from approved name edits and the selected mutation.
Structural and test checks cannot establish semantic name quality or full correctness.

## Saved evidence

- `runs/full_batch/`: original base-image evaluation (128 passes, one dependency
  failure). `runs/full_batch_numpy/`: same 227 generations with NumPy (129 passes).
  Only task 109 changed; provenance records preserve original hashes.
- `suggestions/names_full_pool_v1/`: screening, frozen inputs and software snapshots.
- `prepared/names_full_pool_v1/`: cases, mutation attempts and validation outcomes.
- `reviews/full_pool_v1/`: frozen review inputs, local labels/tests and run plan.
- `runs/full_pool_review_v1/`: actual raw responses and generation configuration.
- `reviews/full_pool_v1/evaluation/`: per-trial analysis, test results and summaries.

Earlier prompt-development batches, failures and pilot runs are preserved as
history. Their yields are not independent samples and are not pooled with the
final batch. Some run-plan snapshots correctly say "prepared_not_run" because
that was their state when frozen; later responses/results establish completion.

## Dataset provenance

Saved prompts/tests come from [McEval Hard](https://huggingface.co/datasets/Devy1/mceval-hard),
revision `cd68f995c9fe6635642eb1fa80cee4ae8c2b5052`, derived from
[McEval](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/McEval).
The dataset is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
That license applies to reproduced dataset material and our adaptations of it;
generated responses are identified separately. We do not claim authorship of
source tasks/tests. See the report bibliography for the papers.

## Final report: matched GPT-6 Luna comparison

The 276-response Luna collection is in `runs/luna_full_dec15/`. It reuses
the 36 original pilot answers byte for byte and adds 240 matched trials.
See [comparison results](reviews/luna_full_dec15/evaluation/COMPARISON.md)
and the [final-report build notes](../final-report/README.md).
Run these commands here to check the saved comparison and report intervals
without making API calls:

```sh
python3 verify_luna_comparison.py
python3 report_intervals.py
```

Results and reviewer configurations are preserved beside the raw responses.
Do not include `.env` or credentials in a reproducibility package.
