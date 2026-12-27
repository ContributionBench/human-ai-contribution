# Can a writer forecast its own decisions?

This is an additional exploratory comparison designed while the primary run was underway. It targets a stronger behavioral baseline than asking an evidence reviewer to assess factual support. We set the prompts and scoring before collecting forecasts or seeing any complete-pair aggregate results.

For each of Luna and Terra, ask the model to predict how often it would choose K on the same K/V task used to obtain token probabilities. Give it the entire decision prompt but no proposed claim, other condition, held-out wording, answer, key or model response. Use both code assignments. A valid integer from 0 to 100 gives a fractional forecast for K. Use its complement for V, assuming only two valid choices. Score invalid forecasts as one half. Ask twice per condition per writer, matching the probe's call count. Use the same API settings as the [main run](PLAN.md), without token probabilities, and shuffle with seed 412698.

Compare the change in mean forecast and the decision probe to the held-out change in decisions. Use the same branch- and writer-averaged absolute error, the same treatment of missing probe scores and a paired resampling interval over whole cases within families. Also check the two hybrids that average each forecast with the strong reviewers, hard choices, and the forecast shrunk halfway toward no change. The primary study remains unchanged. This secondary comparison has no independent set of cases.

Run `python -B -S -m examples.updates.forecast` from the repository root. The first three columns in [forecasts.json](forecasts.json) are the zero-based index into `jobs()`, SHA-256 of the request, and response. The remaining columns give input and output tokens and the estimated USD charge.
