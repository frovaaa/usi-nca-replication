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
