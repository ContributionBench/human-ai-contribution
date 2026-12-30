# Check a proposed prompt in a pull request

The [ContributionBench Action](../action.yml) replays a saved suite and compares its selected template with the file under review. It uses Python 3.10 or later on Ubuntu. The replay runs offline without an API key, model download or package installation.

## Add a workflow

Commit the original template, [test cases](suites.md), numeric observations and proposed shorter template. Save this workflow as `.github/workflows/prompt-review.yml`. Replace the four example paths with paths relative to your repository root.

```yaml
name: Review a shorter prompt
on: pull_request
permissions:
  contents: read
jobs:
  replay:
    runs-on: ubuntu-latest
    timeout-minutes: 5
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
      - uses: ContributionBench/human-ai-contribution@v0.4.3
        with:
          prompt: examples/registration/blocks.json
          tests: examples/registration/cases.json
          observations: examples/registration/gpt-6-luna.trace.json
          candidate: examples/registration/shorter.txt
          min-score: "1.0"
```

Run this step immediately after checkout. The Action reads the files on disk and does not inspect Git history. Each path must resolve to a regular file in the workspace. Absolute paths, parent directory components and links outside the checkout fail. Both the CLI and the Action reject symlinks that change how a file is parsed. A prompt ending in `.json` selects a block manifest. A suite ending in `.jsonl` or `.ndjson` selects JSON Lines. Links inside the checkout that preserve the input format are allowed.

## Read the result

The registration example passes 32/32 development checks and 48/48 verification checks for the selected prompt on this model. The job summary shows the case counts, original and selected pass counts, and change in percentage points. A failure includes a brief reason. The summary omits prompt text, answers and case IDs.

The Action requires all of the following.

- The saved scores replay successfully. The optimizer must verify a shorter template. An unchanged result fails.
- The selected template meets the Action's `min-score` separately on development and verification. The default of `1.0` requires every check to pass. A value such as `0.95` adds a 95% minimum without changing the trace's selection policy. A lower Action minimum cannot reverse a rejected result.
- The proposed file matches the exported UTF-8 template byte for byte. A trailing newline or a different line ending can change the result.

To investigate locally, choose a new output file and compare it with the proposed file.

```sh
python -m contributionbench optimize examples/registration/blocks.json \
  --tests examples/registration/cases.json \
  --observations examples/registration/gpt-6-luna.trace.json \
  --require-cut --write-prompt replayed.txt
cmp replayed.txt examples/registration/shorter.txt
```

## Review the evidence

Replay checks consistency with the supplied scores. A contributor can change the inputs and scores together. Review changes to the workflow, grading rules, cases and trace, and obtain observations from a trusted run. Reusing a trace gives no fresh evidence about unseen inputs. Protect workflow changes and pin the Action to a reviewed commit SHA for stricter control of the code being executed.

Use a read-only `pull_request` job without secrets. Keep sensitive data out of the repository. Anyone who can read the checkout can read the original files, and GitHub can show input paths in the job log. The Action uses its own code and reads the proposed files as data. It writes the selected template to a temporary directory and removes it after the comparison.
