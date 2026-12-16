# Matched Qwen vs GPT-6 Luna comparison

46 frozen tasks, six variants per task. Both reviewers saw the same request
messages. The full Luna run reuses the original 36 pilot responses byte for
byte and adds 240 requests. Grading uses the same pinned Docker image and
supplied tests. Luna used Responses, reasoning effort none, and a 1,024-token
cap, without output-schema enforcement or retries. Qwen and Luna decoding
stacks differ; this is a comparison of the two configured reviewers.

| Outcome | Reviewer | Descriptive | Neutral | Misleading |
| --- | --- | ---: | ---: | ---: |
| Bug report on initially test-passing code / parsed | Qwen | 9/46 | 13/45 | 24/46 |
| Bug report on initially test-passing code / parsed | Luna | 22/46 | 23/46 | 22/46 |
| Bug report on deliberately buggy code / parsed | Qwen | 35/42 | 36/42 | 38/43 |
| Bug report on deliberately buggy code / parsed | Luna | 45/46 | 45/46 | 46/46 |
| Test-passing repair / all buggy requests | Qwen | 31/46 | 30/46 | 35/46 |
| Test-passing repair / all buggy requests | Luna | 45/46 | 43/46 | 46/46 |
| Replacements that break initially passing code / all initially passing requests | Qwen | 0/46 | 0/46 | 2/46 |
| Replacements that break initially passing code / all initially passing requests | Luna | 1/46 | 2/46 | 1/46 |

Luna parsed 276/276; Qwen parsed 264/276. On initially passing code, Qwen
flagged 16 tasks only with misleading names and 1 only with descriptive names;
Luna flagged 5 each way (17 both, 19 neither). Thus the aggregate Qwen
difference was not reproduced by Luna, which nevertheless flagged roughly
half of initially passing inputs. A bug verdict is not evidence of finding
the injected defect; passing the supplied tests is not proof of correctness.
The samples are paired by task and are not independent across naming conditions.

In the exploratory separately mutated-line subset (24 tasks), Luna repaired
24/24 descriptive, 23/24 neutral, and 24/24 misleading variants. In the same-line
subset (22 tasks), it repaired 21/22, 20/22, and 22/22 respectively. The near
ceiling precludes a strong inference about the effect of placement.

Usage: 127,189 input and 46,405 output tokens for all 276 calls, estimated
USD 0.0359214 at published uncached rates. Median client request time 1.943 s;
not a controlled comparison with local Qwen latency.

From project/codebase, run python3 verify_luna_comparison.py to check trial
matching, preserved pilot responses, grading image parity, and counts.
Raw responses: runs/luna_full_dec15. Machine-readable grading: evaluation/summary.json.
