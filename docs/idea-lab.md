# Check a draft in Idea Lab

[Open Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html) or open a saved `ideas.html` in your browser. The page works offline. You can try a complete review with the recorded example below without opening a chat or using an API key.

To try a [multi-turn replay](history.md), expand **Does the edit change the gate?** below the five prompt variants. Compare the recorded hall and gate choices after a correction to the group count, then switch to a change in card color. Choose **Recorded model** at the top to inspect a different run.

## Check whether the facts matter

Expand **Can a reviewer guess from the wording?** below the recorded claim comparison. The claim stays fixed throughout the [first development group](../examples/claim_pairs/README.md). The page calculates each verdict directly from the rule. No model runs.

- **Office** changes which office supplies Mika's readings. Try Oak, Sun and Bay with the cutoff fixed at 43.
- **Cutoff** keeps Sun's two possible totals, 42 and 55. With a cutoff of 35 both fail, at 43 only one qualifies, and at 69 both qualify.
- **Readings** keeps Sun and a cutoff of 43. Select each of the three sets to see the two possible totals.

All three variations include the same untraced record at Sun. The joint score requires correct verdicts on all seven distinct records, with exact citations whenever the facts settle the claim.

The original recorded examples have a [known shortcut](../examples/ideas/SHORTCUTS.md#recover-all-three-verdicts-without-the-source). A lookup using only the claims recovered 144 of 144 verdicts on a post-hoc split. That result alone cannot show which clues the reviewers used.

## Replay a writing example

1. Choose **Try your own** and **Check a draft**. Paste the [harbor scene](../examples/ideas/draft.txt) into **Finished draft**.
2. Paste these three lines into **Requested ideas**. The third line checks whether the writer added an unrequested landmark.

   ```text
   Niko receives the brass key from Tala.
   The scene includes bells.
   The scene includes the lighthouse.
   ```

3. Choose **Prepare reviews**. Paste Luna's recorded rows into **Reply from chat 1**.

   ```text
   1 A 2
   2 A 3
   3 C -
   ```

4. Choose **Next review**. Paste Terra's recorded rows into **Reply from chat 2**, then choose **Compare reviews**.

   ```text
   1 R 2
   2 R 3
   3 P -
   ```

Both reviews cite passage 2 for the transfer and passage 3 for the bells. Neither locates a lighthouse. Select **Untraced** to inspect the third item. With equal weights, the page reports **66.7%** coverage, two of the three checklist items. The two requested details both appear. Including the extra landmark changes the denominator.

The rows come from the [recorded writing study](../examples/ideas/WRITING.md), Astra's `scene-01` original draft. Use them only for this example. For a new draft, choose your checklist before reading the result.

## Review your own text

| Choose | Provide | What to inspect |
| --- | --- | --- |
| **Trace claims** | Source facts and an answer of up to eight passages | Which claims follow from, contradict or go beyond the source |
| **Check a draft** | The finished draft and up to eight distinct statements, one per line | Which ideas the draft keeps, reverses or leaves open |

Use one proposition per item. Keep each text within 20,000 characters. Choose **Prepare reviews**, then copy the first request into a fresh, text-only model chat. Paste back just the numbered rows. Send the second request to a separate fresh chat, keeping the first reply private. Both requests contain your texts. Use trusted services with tools disabled and share only material you can disclose.

### Correct a paste

- **Unexpected formatting** means a line has extra prose, code fences or malformed fields. Copy only the numbered rows. Each row has an item number, a code and either comma-separated passage numbers or a dash.
- **Unexpected code** can mean you pasted the same reply twice. Chat 1 uses A, B, C or D. Chat 2 uses P, Q, R or S. Check which request the model received.
- **Missing or repeated item numbers and invalid citations** need a complete, correctly formatted reply. Check the original chat. If necessary, ask the reviewer to return the requested format. Avoid filling in a model's vote yourself.

The page keeps your text and replies while you make corrections. **Back** lets you inspect an earlier step. Editing the source or answer clears both replies because the requests have changed. Closing the dialog clears both forms.

If some rows are valid, you can explicitly keep them. If none are valid, the form stays open for correction. Missing or invalid votes stay in the report as **Unresolved** for claims or **Uncertain** for checklist items. Their weights stay in the total. When no item has two valid votes, the browser flags the incomplete review and withholds the coverage headline. A disagreement between two well-formed votes also needs inspection. A matching pair can still be wrong.

## Save and reopen a report

**Save JSON with original text** includes both texts, the parsed votes and the result. Keep it private. Use **Open report** for a completed Idea Lab, `ideas` or `uptake` report in UTF-8 JSON up to 2 MiB. A CLI budget preview has no votes to inspect. If a report fails validation, the current report stays open. Saving a valid imported report preserves its original bytes. **Clear report and return to examples** clears the displayed report. Downloaded files stay on your device.

See [claim tracing](ideas.md) for the full protocol and [weighted checklists](uptake.md) for custom priorities or longer lists. The reviews describe the supplied texts. They cannot establish who originated an idea or how much work each person did.
