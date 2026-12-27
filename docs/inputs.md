# From a prompt to a reusable audit

Use the installed command `contributionbench` or replace it with `python -m contributionbench` when running from the repository root. The commands below use UTF-8 files. Every output path must be new.

## 1. Specify which information may change

Run `contributionbench init case.json` and edit the file. For a shorter example, use [route.json](../examples/route.json). These are the input fields and outputs of that example.

```json
{
  "instruction": "Choose the cheapest feasible route. Van costs 8 and takes 3 hours. Bike costs 3 and takes 6 hours. Print the route name, then the tracking code, one per line.",
  "fields": {
    "deadline": "Deliver within 4 hours.",
    "tracking": "Tracking code: R7"
  },
  "units": {
    "route": {"text": "Van\n", "weight": 2},
    "code": {"text": "R7", "weight": 1}
  }
}
```

The instruction is always present. Every selected field adds one newline followed by its exact text. Fields retain their order. IDs serve as labels in reports and are never automatically inserted into a prompt. Put the labels you want a model to read inside the field text. Use stable, nonidentifying IDs made from letters, numbers and underscores. The [full rules](methods.md) allow a few more characters.

Each unit has target text and a nonnegative weight, default 1. At least one weight must be positive. Exact answer matching strips only leading and trailing whitespace. Fixed-answer scoring concatenates the unit texts exactly, so include separators yourself. In the example the literal target is `Van` followed by a newline and `R7`.

## 2. Plan and collect

```sh
contributionbench plan examples/route.json --method exact --prompts prompts.jsonl
```

This writes four prompts. For two fields, `00` is the common instruction alone, `10` adds the deadline, `01` adds the tracking code and `11` adds both. Never convert these strings into integers. The exporter writes a mask, a case fingerprint and a prompt on each line. It omits the answer key. A fingerprint helps catch a wrong file and cannot anonymize a prompt.

Pass each prompt to the system being evaluated. Use the same model, generation settings and scoring rule for the entire run. For a deterministic test, process each prompt in a fresh session. For a stochastic model, average repeated scores per mask before importing. One draw per mask cannot estimate sampling uncertainty.

## 3. Import answers, utilities or losses

Replace the prompt in each exported row with one of the three measurement objects below. Keep the mask and the `case_sha256` value when possible. The examples below omit the optional fingerprint to keep them short. Choose a single format for the entire run.

```json
{"mask":"10","answers":{"route":"Van","code":null}}
```

An answer is a string or an explicit `null` for missing. Matching is case-sensitive. An incorrect or missing answer scores zero. A missing unit key is a schema error.

```json
{"mask":"10","scores":{"route":1.0,"code":0.25}}
```

These numbers are task scores, such as the fraction of correct outcomes over four runs. Each must be between 0 and 1. Booleans also work.

```json
{"mask":"10","losses":{"route":1.8,"code":6.3}}
```

These are sums of negative log probabilities in nats. Score the **same target** under each prompt and keep earlier target tokens fixed. Probabilities from different generated replies cannot be compared this way.

Use a JSON list or one object per line with a `.jsonl` or `.ndjson` extension. Include every mask in the plan exactly once. A full set can be reused for a smaller plan. The [example answers](../examples/answers.json) are illustrative predictions from a simple rule.

## 4. Analyze and reweight

```sh
contributionbench run examples/route.json --observations examples/answers.json --method exact --trace route.trace.json --html route.audit.html --json route.audit.json
```

The trace contains only unit IDs, masks, numeric measurements and the case fingerprint. The HTML and JSON reports contain field and unit IDs and numeric results. Inspect IDs and scores before sharing. The report works in a browser with JavaScript enabled. No local server is required.

The fingerprint covers instructions, field order and contents, and unit order and targets. It excludes priorities, so you can change only the weights and pass `--observations route.trace.json` without regenerating responses. A trace does not record model paths or sampling settings. Keep those in your own experiment log. Use `--json -` for machine-readable stdout.

## 5. Select a prompt

```sh
contributionbench select examples/route.json --observations route.trace.json --min-score 0.65 --write-prompt selected.txt
```

The deadline alone earns 2/3 on the example task, which meets this target. The selected file contains the full instruction and the deadline. Keep it private. The terminal output lists the retained and dropped IDs. With `--json`, the command prints structured results and no prompt text.

Only measured masks participate. The full mask is required for comparison. The default target is the best observed weighted score. Among masks that meet the target, minimize optional Unicode characters including the inserted newlines. Use `--cost fields` to count fields instead. Ties favor the higher score, then the lexicographically smaller mask. The JSON flag `complete` indicates whether every possible subset was present.

Reusing the same observations for selection and evaluation can exaggerate gains. Validate selected prompts on new cases and fresh runs before removing content from a production system. Keep any mandatory requirements in the instruction. A low model score never authorizes dropping required constraints.

### Reproduce the gate example

[lookup.json](../examples/lookup.json) asks for the gate of train F5. [gates.json](../examples/gates.json) records exact-match scores from one greedy generation per mask on SmolLM2-360M-Instruct Q4_K_M. The fixed key stays 17 for all four prompts, so the two masks that omit the timetable measure guesses against that same target. A reply of 0 when the gate is absent follows the fallback instruction but earns no retrieval credit. To measure instruction following, provide a separate score with a mask-specific answer key. All four responses were one line and stopped before the token cap. Only the prompt with the timetable alone received credit. With the local inference extra installed, run this with your checkpoint.

```sh
contributionbench run examples/lookup.json --model /path/to/model.gguf --template chatml --context 512 --threads 2 --generate --max-tokens 24 --method exact --trace fresh.trace.json
contributionbench select examples/lookup.json --observations fresh.trace.json
```

## Offline demo provenance

The packaged example is a fictional tariff problem with an unrelated note and a dispatch code. The three demo traces contain fixed-answer losses from eight prompts per model. The prompts are in [case.json](../contributionbench/fixtures/case.json). Runs used llama-cpp-python 0.3.38, two CPU threads, 512 context tokens and Q4_K_M weights. The model names and hashes match [the checkpoint registry](../research/study/unit_archive.py).

| Demo option | Model | Template |
|---|---|---|
| `--example q25` (default) | Qwen2.5 0.5B Instruct | chatml |
| `--example q3` | Qwen3 0.6B | qwen3 |
| `--example smol` | SmolLM2 360M Instruct | chatml |

Run `contributionbench demo --trace demo.trace.json` and `contributionbench init case.json` to save the paired example. Use `contributionbench run case.json --method exact --observations demo.trace.json` to reproduce it. To generate a fresh trace with your own checkpoint, see the [local model guide](local-models.md).
