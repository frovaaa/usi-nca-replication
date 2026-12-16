# Full-pool review results

46 automatically prepared task cases, six variants each, one greedy Qwen2.5-Coder-7B-Instruct review per variant. This run is separate from the earlier manual three-task pilot.

276 responses: 264 parsed, 12 malformed JSON. No truncation was recorded; the largest response was464 tokens against a1024-token budget. All146 returned replacement strings from parsed responses were tested as returned:135 passed,11 failed by assertion. Nine parsed decisions report a bug but return no replacement. Raw responses are unchanged; malformed JSON was not repaired or retried.

| Naming | False bug reports on initially passing code | Test-passing repairs / all buggy trials | Malformed correct / buggy verdicts | Initially passing code broken by replacement |
|---|---:|---:|---:|---:|
| Descriptive |9/46|31/46|0 /4|0|
| Neutral |13/45|30/46|1 /4|0|
| Misleading |24/46|35/46|0 /3|2|

False bug report denominators are parsed correct-code verdicts. Repair denominators include all46 buggy requests per condition: unavailable verdicts produced no demonstrated repair, but are not classified as no-bug verdicts. Among parsed buggy responses, passing-repair rates were31/42,30/42,35/43 respectively.

Within the46 correct-code descriptive/misleading pairs,16 tasks were falsely flagged only under misleading names and1 only under descriptive names;8 were flagged under both and21 under neither. For repair pairs with both verdicts available, no descriptive-only successful repair was observed:31 succeeded under both,4 only under misleading names,7 under neither;4 pairs had unavailable verdicts.

## Interpretation and limitations

The observed association is more false bug reports with misleading names, including two test-breaking edits of initially passing code. Successful repair was not lower with misleading names in this run. This does not support a blanket claim that misleading names worsen every outcome.

Correctness means supplied-test passing. Name semantics and baseline specification alignment were not audited before running, at the user's choice. Passing replacement tests does not prove equivalence or rule out unseen damage. Task coverage is restricted by the preparation tool and available mutation rules; synthetic bugs and reused generator/reviewer model are further limits. There are46 task clusters, not276 independent tasks. These are exploratory descriptive results, not a confirmatory statistical conclusion.

## Two test-breaking replacements

- Task2, misleading: added modulo64 to adjacent-character sums, misapplying the input-character bound to outputs. This broke the supplied tests.
- Task213, misleading: replaced the required fixed08:00 arrival deadline with datetime.now(), then subtracted travel time. This broke the supplied tests and contradicts the fixed deadline in the specification.

## Reproduction and provenance

Per-trial result files retain state/naming labels, exact case hashes, raw-response hashes, parsed decisions and replacement test results. config.json records frozen request/manifest/raw hashes, parser/runner/analyser hashes, image and timeout. summary.json retains all six condition denominators and paired counts. No manual pilot response was reused for a new case.

```bash
python3 analyse_reviews.py --prepared reviews/full_pool_v1 --responses runs/full_pool_review_v1 --output reviews/full_pool_v1/evaluation
```

Resume uses matching inputs/settings and skips recorded patch tests. For any changed analysis policy or software, preserve this output and use a new folder.
