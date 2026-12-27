# Review prompt blocks before optimization

Start with the text reused across cases. Keep each case's input in the test file. The optimizer adds one newline and the input after the selected template. Any trailing newline in your template counts too.

## Split a template

Save this example as `prompt.md` in UTF-8, with one final newline.

```markdown
Classify the request.

Read the message twice. Check the date.

## Output format
Return a single label.
```

Run this from the repository root and choose a new output path.

```sh
python -m contributionbench split prompt.md --json blocks.json
```

The command runs locally. Keep `blocks.json` private because it contains the entire template. Its three blocks look like this.

```json
{
  "blocks": [
    {"id": "b01", "text": "Classify the request.", "locked": true},
    {"id": "b02", "text": "\n\nRead the message twice. Check the date.", "locked": false},
    {"id": "b03", "text": "\n\n## Output format\nReturn a single label.\n", "locked": true}
  ]
}
```

The first block stays locked. A locked block appears in its original position in every candidate. An unlocked block can be removed during testing.

## Review boundaries and locks

The splitter looks for blank lines between plain paragraphs. Once Markdown headings appear, each heading from `#` through `######` starts a section with its entire body. Consecutive indented code lines stay together across blank lines. Backtick and tilde fences of at least three characters keep their contents together, including any headings inside. An unclosed fence extends to the end of the template.

The splitter suggests locks using a small set of English and Chinese cues. For example, it locks sections headed "Output format" and paragraphs containing "must". A heading such as "Requirements" also locks its subsections. Quoted examples can trigger a lock. Indirect instructions, unfamiliar headings and complex Markdown can escape detection. **Review every block before running a search.** Lock anything that must survive, including dependencies between a heading and its examples. Keep related fragments together when removing either would make the other confusing.

- To lock an optional block, set `locked` to `true`. To allow removal, set it to `false`. Use JSON booleans.
- To split a block, replace it with adjacent entries whose text concatenates to the original. Give each a unique ID. Preserve the separator at the start of the following entry.
- To merge adjacent blocks, concatenate their text in order and choose one ID. Keep the merged block locked when any part is mandatory.

For example, replace the middle entry above with these two entries to test each suggestion independently.

```json
[
  {"id": "reread", "text": "\n\nRead the message twice.", "locked": false},
  {"id": "date", "text": " Check the date.", "locked": false}
]
```

Insert the two objects directly into the existing `blocks` array. The mask `10` keeps only the first suggestion. The mask `01` keeps only the second, with its leading space. Inspect shorter candidates and choose boundaries that still read well. For example, put each suggestion in a separate paragraph in the original template if both should start on new lines.

IDs must match `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}`. Use IDs you can safely show in reports. Every block needs nonblank text and an explicit lock. A split inside a fenced code region or a CRLF pair is rejected. Edits that could join two non-whitespace characters across a deletion are also rejected.

## Check the edited template

The following check compares all selected blocks with the source, then prints the template with all optional text removed. Run it locally where the text is safe to display.

```python
from pathlib import Path
from contributionbench.blocks import PromptBlocks

source = Path("prompt.md").read_bytes().decode("utf-8")
blocks = PromptBlocks.from_json(Path("blocks.json").read_text(encoding="utf-8"))
assert blocks.prompt("1" * len(blocks.fields)) == source
print(blocks.fields, blocks.costs)
print(blocks.prompt("0" * len(blocks.fields)))
```

Character costs count Unicode code points, including every space and line ending. A CRLF pair counts as two. The optimizer measures the entire selected template, including locks. The case input is constant across candidates and excluded from that length. Token usage and API cost can change by different amounts.

The splitter keeps all text even when there are no optional blocks or many of them. The CLI accepts 1 to 20 optional blocks for optimization. Merge or lock entries deliberately to fit that range. See [test cases and scoring](suites.md) or run `python -m contributionbench optimize --help` for the available options. Supply the reviewed `blocks.json` as the prompt argument. Editing text, order, IDs or locks changes the fingerprint and invalidates prior observations.
