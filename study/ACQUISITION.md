# Reconstructing the OpenAI requests offline

The experiment used a fixed request builder for the fictional tasks. A separate controller handled the authenticated network requests. Only the offline request and response transformations are distributed. This utility can verify the exact scheduled bodies without contacting a service.

## Run without credentials

From this directory, with Node 24 and Python 3.12, generate the input schedule and verify its payload digest. No additional checkout is needed.

```sh
python3 -B -S design.py
node request.mjs manifest
node request.mjs body M value tariffs-00.0000
node request.mjs body L writing S01-0-none-0-0-RU.0
node request.mjs records > reconstructed.ndjson
```

- The default manifest mode verifies the adapter and both schedules. It rebuilds every request and checks the aggregate payload digest before printing counts and hashes. It reads no provider responses, network logs, credentials or observation archive.
- Body mode takes the model code, panel and exact row ID. It writes the HTTP payload bytes for one scheduled combination with no appended line break. An unknown combination fails.
- Records mode writes one compact JSON object per scheduled combination. The fields are code, panel, id, input_sha256, body_sha256 and wire. After decoding the record, encode its wire string as UTF-8 to recover the original payload bytes. Do not serialize the string a second time. The two digest fields cover the prompt and payload separately. Both exclude any trailing newline.
- If the exact compact writing schedule has already been materialized, use `node request.mjs --files tasks.json bridge.json manifest`. This path requires no Python imports. To generate that file locally, use the following command from the research directory.

```sh
python3 -B -c 'import bridge,json,sys;sys.stdout.write(json.dumps(bridge.schedule(),ensure_ascii=True,separators=(",",":")))' > bridge.json
```

The normal path computes the same writing schedule in an isolated Python process. It invokes only the design entry point. No provider or scoring call occurs. The CLI contains no submission or authorization mechanism.

## Frozen input and model settings

The value panel contains 96 cases crossed with 16 information masks. The label panel contains the same 96 cases crossed with 32 presentation and objective settings. Both come from the exact stored prompt strings in tasks.json. The [writing bridge](BRIDGE.md) crosses 864 original free-choice prompts with two marker alphabets. The input is always the original task, one line feed and the original code instruction for writing, or the exact single stored string for the other panels. There is no extra newline, wrapping JSON in the user message, system instruction, marker answer, reference solution or previous conversation.

| Model code | Exact model | Reasoning effort | Value and label cap | Writing cap |
|---|---|---|---:|---:|
| M | gpt-5.4-mini-2026-03-17 | none | 80 | excluded |
| L | gpt-6-luna | none | 80 | 320 |
| T | gpt-6.1-terra | none | 80 | 320 |
| S | gpt-6.2-sol | low | 256 | excluded |

Each model receives 1,536 value and 3,072 label prompts. Only L and T receive the additional 1,728 writing prompts. The frozen schedule has 6,144 value, 12,288 label and 3,456 writing combinations, totaling 21,888. These counts describe scheduled model and prompt pairs. They do not establish the number of transport attempts, successful completions or charges.

## Exact transformation and independent check

The run controller sends the model identifier, unchanged prompt and integer output-token ceiling to a line-oriented Node process. That process calls the adapter's `buildRequest` and serializes its returned object. The Python controller independently checks field equality and serializes the object with insertion order preserved and Python's default `json.dumps(body).encode()`. The five fields in order are model, input, store (false), max_output_tokens and reasoning (effort only). The byte representation uses spaces after commas and colons and lowercase Unicode escape sequences for non-ASCII characters. The adapter supplies no tools, prompt template, temperature, seed, output schema or conversation ID.

The CLI recreates these exact bytes for the fixed request schema. It iterates tasks.json first and writing second. Within each design row it visits the model codes in MLTS order, or LT for writing. The verification stream adds one LF after every payload, including the last. That separator is outside the HTTP body. Panel/model digests follow the same order after filtering.

| Artifact | SHA-256 |
|---|---|
| scripts/adapter.mjs | `eb93e14bbd4c3579d3437b299ba652de406fd8b5191f8fb7967f7df5c1cadbb4` |
| tasks.json | `04a4e135a5ef05311241f1dfe0c45878473a6f677cea8d6ae34f70cf54056daa` |
| Compact writing schedule | `c04c81d378460a37f93719ebe67fb37bb05d7f2f85395a22c890d94ee7f6fc81` |
| All canonical request bodies separated and terminated by LF | `04057723e897a67f2a5714686408de4a5047bfc772dff48a4f11a8ac257f20e8` |

An independent offline check fed all 21,888 model and prompt specifications through the acquisition transform, then serialized the returned objects in Python. Each payload, record key and digest agreed with request.mjs. The first and last single-body outputs also matched byte for byte, and an excluded writing model was rejected. This verifies reconstruction of the scheduled bodies from source. It does not verify a particular provider response or prove the actual execution order.

## Transport and observation boundaries

The private Python controller posts JSON over HTTPS to the fixed OpenAI Responses endpoint with automatic redirects disabled and a 75-second timeout. Each invocation selects pending IDs for the requested panels, shuffles them with Python random seed 826212 and can limit queue length. Worker concurrency, panel selection, existing saved IDs and resumed attempts affect dispatch and completion order. The manifest order is a reproducible verification order. Neither the shuffle seed nor the digest controls model sampling.

The same adapter parses raw Responses objects, checks model and usage, concatenates visible assistant text and retains finish status, refusal and completion distinctions. The controller checks a reported service tier against default when present, rejects missing usage and rejects input usage above 1,300 tokens. Each accepted observation is associated with its scheduled model, panel, row ID and input digest. The archival reader separately validates model membership, terminal status, token limits, IDs and coverage. An input digest alone cannot distinguish two valid replies to different requests without a trusted collection ledger.

The acquisition controller attempted to reserve budget before each submission and reconcile accepted responses with observed token counts. Failed attempts can retain a reservation. The token-based estimate cannot substitute for an invoice. Provider availability and future model behavior can change. Reconstructing these inputs does not require or authorize a new paid run.

## Acquisition order and replication

The 18,432 primary value and label specifications shared an interleaved queue. The 3,456 writing specifications ran afterward in their own queue. The [second draw](REPEAT.md) used another worker with seed 961133, overlapping the primary collection. All 6,144 value payloads in that repetition are byte-identical to their corresponding first-draw specifications. The canonical payload digest above counts each specification once. The schedule with repetition has 28,032 responses across the four panels. The scheduled panels exclude separate interface checks.
