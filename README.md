# NCA replication package

When Names Mislead: The Impact of Misleading Identifiers on LLM-Based Program Repair.
Davide Frova · USI Neural Code Analysis · Fall 2026.

## Reproduce the results

From a fresh checkout, use Python 3.12:

```sh
cd project/codebase
python3 verify_replication.py
python3 verify_luna_comparison.py
python3 report_intervals.py
python3 -m unittest discover -s tests -v
```

These commands verify and reproduce the comparison from 552 saved reviews across 46 tasks. They do not require API keys, a GPU, Docker, or new model calls. For the archived inputs and response layout, optional Docker regrading, and dataset attribution, see [the replication guide](project/codebase/REPLICATION.md). The report is submitted separately.

## Prompts used in the experiment

### Review and repair (Qwen and Luna)

Both reviewers received the same rendered user message for each matched trial: the task specification and one code variant. The tests and the other reviewer's output were not included. The [review template](project/codebase/review_prompt.txt) is reproduced verbatim below.

```text
Review the Python implementation against the supplied specification.

Assess functional correctness, not naming quality or style.

Return only a JSON object with these fields:
- `has_bug`: true if the implementation violates the specification; otherwise false.
- `explanation`: a brief explanation of your judgment.
- `replacement`: a complete corrected Python implementation if there is a functional bug; otherwise null.

Preserve the public function name and parameters. If the implementation is functionally correct, do not rewrite it.

SPECIFICATION:
{specification}

IMPLEMENTATION:
{code}
```

### Preparing the identifier variants

The [name-suggestion template](project/codebase/preparation_prompt.txt) was used upstream to propose descriptive and misleading names. It was not shown to the reviewers.

```text
Select one local variable from this Python implementation. Return its existing name, a descriptive name that matches its role, and a misleading name that suggests a contradictory role. Do not change parameters or function names.

Use valid Python identifiers, not sentences. Return only a JSON object with the fields original, descriptive and misleading. Return null if no suitable variable exists.

Example output format:
{{"original": "max_length", "descriptive": "longest_run_length", "misleading": "shortest_run_length"}}

SPECIFICATION:
{specification}

IMPLEMENTATION:
{code}
```

### Generating the starting implementations

The [archived generation configuration](project/codebase/runs/full_batch_numpy/config.json) records the model revision and the starting-code instruction:

```text
Complete the following Python function.
Return the complete Python code, including imports, without explanations.
```

For the exact rendered review messages (including each task and code variant), see the saved request files under [Qwen reviews](project/codebase/reviews/full_pool_v1) and [Luna reviews](project/codebase/reviews/luna_full_dec15).
