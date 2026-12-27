# Test a shorter prompt on fresh cases

Choose cases and checks before you inspect any scores. Development cases determine which blocks to remove. Verification cases test **one frozen proposal** against the original. If the proposal fails, keep the original. After learning from a failure, reserve new verification cases for the next attempt.

## Replay a saved run

From a checkout, create a new project and replay the routing example. Both commands run offline. Use a new directory and new output paths.

```sh
python -m contributionbench lab --init routing
python -m contributionbench optimize routing/blocks.json --tests routing/cases.jsonl \
    --observations routing/gpt-6.3-astra.json --json results.json \
    --markdown review.md --trace used.json
```

On the eight development tickets, the example alone matches the full prompt on all 16 answers. The optimizer freezes mask `01`, dropping the rule. On 12 held-out tickets the original passes 24 of 24 checks and the candidate passes only 10 of 24. The proposed change is rejected.

The example includes all four masks on both splits. The optimizer uses only the full and frozen masks on verification, so `used.json` contains 112 of the 160 recorded observations. Repeat the second command with `--observations used.json` and fresh output paths to replay exactly that subset. The trace fingerprint binds the block manifest and case definitions. Edits to either require new observations. Replaying another threshold on the same cases does not provide a fresh test.

For your own project, [review the blocks](blocks.md), define the cases below and [preview a hosted run](hosted.md) or use a Python callback.

## Prepare the cases

Put fixed instructions in the template and changing inputs in a UTF-8 JSON array. Save the following as `cases.json` to run the Python example below. The CLI also accepts one object per line in a `.jsonl` or `.ndjson` file.

```json
[
  {"id":"d1", "split":"dev", "input":"Deadline 4h. Code R7.",
   "expected":{"route":"Van","code":"R7"}},
  {"id":"d2", "split":"dev", "input":"Deadline 5h. Code S8.",
   "expected":{"route":"Van","code":"S8"}},
  {"id":"v1", "split":"verify", "input":"Deadline 7h. Code T9.",
   "expected":{"route":"Bike","code":"T9"}}
]
```

- Give each case a unique ID. Use the same check IDs in the same order on every case. IDs must match `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}`. Reports include these IDs.
- Use at least one case per split. The validator rejects identical inputs across splits after trimming outer whitespace. Group related cases, such as paraphrases of the same ticket, on one side of the split. The validator cannot detect those relationships.
- Supply one nonblank line per expected answer. The CLI appends one newline and the input to each template. It keeps the key local. The grader trims the reply, splits it into lines, trims each line and compares in order with case-sensitive equality. A wrong line count fails every check.
- Every check is protected by default. To protect only the route on a particular case, add `"protected":["route"]` to that object. Use `"protected":[]` for a case with no hard checks. All checks still contribute to the score.

## Run an offline example in Python

This toy planner defaults to the van. It can pick the cheaper bike for a long deadline only if the template includes the travel times. The second optional block is a reminder.

```python
from pathlib import Path
from contributionbench.cases import parse_json
from contributionbench import grade, optimize

cases = parse_json(Path("cases.json").read_text(encoding="utf-8"))

def planner(case, mask, repeat):
    deadline, code = case["input"].split(". Code ")
    hours = int(deadline.split()[1][:-1])
    route = "Bike" if mask[0] == "1" and hours >= 6 else "Van"
    answer = route + "\n" + code.rstrip(".")
    return grade(answer, case["expected"])

result = optimize(["travel_times", "reminder"], cases, planner)
assert result["mask"] == "00"
assert result["dev"]["score"] == 1.0
assert result["status"] == "rejected"
assert result["verify"]["score"] == 0.5
print(result["verify"]["protected_failures"])
```

Both short deadlines make the van correct. Development therefore selects the cheapest tested version, dropping both fields. On `v1`, removing the travel times loses the route check. The optimizer reports that loss and stops. Looking for a second winner on `v1` would turn it into another development case.

For an application, pass `evaluate(case, mask, repeat)` to `optimize`. Call your system with the rendered prompt and input only. Use `expected` locally to grade its reply. A custom grader must return every check ID with a binary score. A callback can send data elsewhere or raise errors containing sensitive text. Review it before use.

## Understand the choice

For each mask the score is the fraction of passed checks across all cases and repeats in the split. Each case has the same number of checks and repeats. The signed change is the candidate score minus the original score.

1. Measure the original and every planned candidate on development cases. A protected check that passed on the original must still pass for the same case and repeat index. A check that already failed earns zero on both versions if it still fails.
2. Also require the mean change to be at least `-max_drop`. The default is zero. A value of `0.02` allows a two percentage point decrease. A gain on one case can offset an unprotected loss on another. Inspect individual losses even when the mean rises.
3. Minimize cost among the eligible masks. Ties favor a higher score, then fewer omitted blocks, then the lexicographically smaller mask. The CLI counts Unicode characters in the selected template, including locked text. The Python default counts included optional fields. For a different cost, pass `costs` mapping each planned mask to a nonnegative integer below `2**63`.
4. Call the optional Python hook `on_freeze(mask)` once. Only then evaluate the original and the frozen mask on verification cases. If the original won, evaluate it once per case and repeat. Apply the same protection and mean rules. No verification outcome changes the proposal.

| Status | Meaning |
| --- | --- |
| `verified` | The frozen change met both rules on the verification set. |
| `rejected` | The change failed at least one rule. The reported mask identifies the rejected proposal. |
| `unchanged` | Development selected the original. |

The CLI option `--check` returns exit code 1 for a rejected proposal. `--write-prompt` writes only a verified, shorter template. Keep this file private. The numeric report includes IDs, masks, outcomes and sizes. Inspect them before sharing.

## Check an offline trace

A saved suite trace is one JSON object. Keep its six keys exactly as exported. The model name records the source, and `custom` identifies external grading. A fingerprint checks for a mismatch with the current project. It cannot authenticate the scores or conceal predictable input text.

| Key | Value |
| --- | --- |
| `schema` | `contributionbench.suite.v1` |
| `fingerprint` | Fingerprint of the block manifest and ordered cases, including checks and protections |
| `model` | Supported model ID or `custom` |
| `repeats` | Number of repetitions recorded |
| `max_masks` | Budget used to generate the saved plan |
| `rows` | Array of observations, one per case, mask and repeat |

For example, a row in a two-check trace can look like this.

```json
{"id":"d1","mask":"01","repeat":1,"scores":{"route":1,"code":0}}
```

Use only integers 0 or 1, or JSON booleans, for the checks. Every development case needs every planned mask and repeat. Every verification case needs the same set of recorded masks, including the original, and all repeats. Replaying requires measurements for the chosen mask. A smaller replay cannot hide duplicate or missing rows in the saved plan. Keep a separate record of generation settings.

## Read the diagnostics

- `dev` and `verify` contain the original and candidate scores. Each row in `cases` lists lost and gained checks with repeat numbers. `regressed` lists cases whose mean fell. A check swap can leave a mean unchanged. `protected_failures` records every newly failed protected check, even on a tied or improved case.
- `unstable` lists cases where either version produced different check outcomes across repeats. With one repeat there is no evidence about repeatability. Matching by repeat number supports a conservative check for lost passes. Two independent model calls with the same index can still differ by chance. Use fresh requests, fixed settings and independent sessions.
- `ci95` is a paired 95% percentile bootstrap interval for the mean change. Resample entire cases with replacement, keeping both versions, all checks and all repeats together. The implementation uses 2,000 draws with seed 42 and reports sorted ranks 50 and 1,950. One case gives `null`. Identical differences yield a zero-width interval. Small or related samples can give misleading bounds. The interval conditions on the observed replies and excludes fresh model sampling and selection uncertainty. It plays no role in eligibility.
- `candidates` summarizes every development mask. `interactions` flags combinations that failed even though removing each constituent alone was eligible. Accumulated small losses can also trigger this warning. An untested combination has no measured outcome.

A verified result describes the tested inputs and checks. If a mandatory rule is absent from the suite, protect it by locking its block. For another scored example, see the [registration cases](../examples/registration/cases.json) and their [block manifest](../examples/registration/blocks.json).

## Plan the work

`plan_masks(n, max_masks=32)` returns the full prompt first, then single omissions from left to right. If space remains it adds the all-omitted mask, then pairs, triples and larger cuts in field order. A `1` keeps the corresponding optional field. Locked blocks consume no bits. The budget must cover the original and every single omission. When `complete` is false, the result covers only the tested masks.

The CLI accepts 1 to 20 optional blocks. The Python engine accepts 1 to 128. Before calling an evaluator it reserves at most `repeats * (development_cases * planned_masks + 2 * verification_cases)` evaluations. The limits are 65,536 evaluations and 1,048,576 check values. `evaluations` records the actual count. Repeat numbers start at 1. Set `workers` from 1 to 32 and use thread-safe callbacks when running concurrently. Every development worker finishes before verification begins.
