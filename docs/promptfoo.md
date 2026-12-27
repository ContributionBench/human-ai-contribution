# Reuse Promptfoo equality tests

If each test has one input and one literal expected line, import the test cases directly. Keep your development and verification sets in separate files. Group closely related examples on the same side of the split. Choose fresh verification cases if you have already used existing ones to tune the prompt.

## Try it offline

From the repository root, choose a new output path and run the following commands. The first writes a private file with four cases. The second previews at most eight requests without submitting any.

```sh
python -m contributionbench import-promptfoo \
    --dev examples/promptfoo/dev.csv \
    --verify examples/promptfoo/verify.json \
    --out cases.jsonl
python -m contributionbench optimize examples/promptfoo/prompt.md \
    --tests cases.jsonl --model gpt-6-luna --budget 1 --json -
```

The [sample prompt](../examples/promptfoo/prompt.md) has one locked instruction and one removable reminder. The two development cases each use both versions. The two verification cases each use at most two versions.

## Prepare the source files

Use UTF-8. Each file may use a different supported format. Pass `--input-var question` if both files name the input `question`. This option selects a name for the sole variable. It cannot combine or discard variables.

- **CSV** needs exactly the input column and `__expected`, in either order. See [dev.csv](../examples/promptfoo/dev.csv). Use `equals: TEXT` for a literal answer, especially if it contains punctuation or resembles an assertion. Simple bare labels such as `BILLING` are accepted. Quote fields containing commas.
- **JSON** needs an array of test objects, as in [verify.json](../examples/promptfoo/verify.json). **JSONL** and **NDJSON** need one test object per line. Each test has exactly `vars` and `assert`. Supply one string variable and one assertion with `type` set to `equals` and a string `value`.

For example, this standalone JSON array uses `--input-var question`.

```json
[
  {
    "vars": {"question": "Can I get a receipt?"},
    "assert": [{"type": "equals", "value": "BILLING"}]
  }
]
```

The importer rejects additional fields, options, assertions, template markers, file references and YAML. It reads only the two local test files. It never loads a Promptfoo configuration, renders a template or executes a grader. If your project depends on other variables, defaults, transformations or grading logic, keep them in your own [Python evaluator](suites.md#run-an-offline-example-in-python). See the [Promptfoo test case reference](https://www.promptfoo.dev/docs/configuration/test-cases/) for the broader source format.

## Review the converted cases

The first CSV record in the example becomes the following line.

```json
{"id":"dev0001","split":"dev","input":"I need to update my delivery address.","expected":{"answer":"SHIPPING"}}
```

IDs follow source position within each split, starting at `dev0001` and `verify0001`. Reordering the source changes those assignments. Both splits must be nonempty. Duplicate inputs after trimming outer whitespace are rejected. The output contains the original inputs and trimmed answers. Store it privately.

Check the input and grading rules before spending money. ContributionBench appends one newline and the input after the [fixed prompt](blocks.md). The local grader compares one trimmed line, case-sensitively. These rules can differ from an existing Promptfoo run. Review the [verification policy](suites.md) and [hosted run guide](hosted.md) before running a live test.
