# CONTRACTS: Quasar data and tool formats

> **Status: v1.1 (2026-12-09).** v1.1 adds the `Current local time` and optional `User location` lines to the system
> message and the ask-for-location rule (§3). `max_seq_len` is decided by a memory probe on the GCP L4 (§7). Anything built
> against these formats uses them exactly. Changes need a version bump here and a line in `DECISIONS.md`.

This file fixes the formats that several people build against at once:

1. the **SFT conversation format** (`sft_v1`, used by both models),
2. the **tool definitions** (`tools_v1`) and **tool outputs**,
3. how conversations are **rendered for training**, which tokens get loss, and the **token budget**.

Every format choice was checked by rendering through **Qwen3.5's own chat template** (`Qwen/Qwen3.5-0.8B`,
`chat_template.jinja`; the 2B template is byte-identical), with transformers 5.27.0. The raw rendered text is at the
end of this file.

---

## 1. Facts from the real template (verified, not assumed)

| # | Fact | Consequence for us |
|---|---|---|
| F1 | Tool calls render in an **XML format**: `<tool_call>` → `<function=NAME>` → one `<parameter=ARG>` block per argument | This is the "native XML tool-call format". llama.cpp parses it with `--jinja` |
| F2 | `tool_calls[].function.arguments` must be a **JSON object (dict)**. A JSON *string* (the OpenAI wire format) crashes the template: `TypeError: Can only get item pairs from a mapping` | We store arguments as objects, never as strings |
| F3 | A `tool` message renders **inside a user turn**: `<|im_start|>user\n<tool_response>\n…\n</tool_response><|im_end|>`. Consecutive tool messages share one user turn | Tool results never get loss (they are not assistant tokens) |
| F4 | Tool definitions go into the system turn, then 202 tokens of fixed Qwen instructions, then **our system prompt** | Our system prompt and RAG context come after the tool block |
| F5 | Every assistant turn **after the last user message** gets an empty `<think>\n\n</think>\n\n` prefix; earlier assistant turns don't | Matches inference with thinking off: the generation prompt ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n` |
| F6 | The `tools_v1` block costs **625 tokens** per example (202 fixed Qwen text + 420 for our four definitions); the time line 31 and the location line 20. Example 1 renders to 917 tokens, example 2 to 1,165 | Budget in §7 |
| F7 | `Qwen/Qwen3.5-0.8B` and `-2B` are **vision-language models** (`Qwen3_5ForConditionalGeneration`, `image-text-to-text`, Apache-2.0). Unsloth mirrors: `unsloth/Qwen3.5-0.8B`, `unsloth/Qwen3.5-2B` | We train the language layers only; the vision tower stays frozen. GGUF export needs only the text path |

---

## 2. SFT record format (`sft_v1`)

One JSON object per line in `v1/train.jsonl` and `v1/val.jsonl` (HF dataset `AryanKulkarni1104/quasar-sft`).

```json
{
  "id": "sft-v1-000123",
  "type": "grounded_qa | tool_call | multi_turn | idk | general_chat",
  "messages": [ ...see §3... ],
  "source": {"doc_ids": ["wikipedia-46524bf0f026c9e2"], "chunk_ids": ["wikipedia-46524bf0f026c9e2#c3"]},
  "meta": {
    "generator": "teacher model id + version",
    "seed_reading_level": "beginner | intermediate | research",
    "seed_topic_bucket": "observing_sky",
    "decontam_pass": true,
    "smoke": false
  }
}
```

| Field | Rule |
|---|---|
| `id` | Unique. `sft-v1-` prefix for real data, **`smoke-` prefix for smoke data** |
| `type` | One of the five values; matches the mix in Plan.md §5 Step 3 |
| `messages` | Qwen chat format, §3 |
| `source` | Corpus doc ids (and chunk ids once the RAG index exists) the example was generated from; `null` for `general_chat` and pure tool examples |
| `meta.decontam_pass` | Must be `true`: the example was checked against `eval_fingerprints.json` (CLAUDE.md rule 2) |
| `meta.smoke` | `true` only in the smoke file. Training code refuses to mix `smoke: true` with real data |

**Tools are not stored per record.** Every example, including `general_chat`, is rendered with the full `tools_v1`
list (§4), exactly as the app sends it at inference, so the model also learns when *not* to call a tool.

---

## 3. Message rules

| Role | Shape | Notes |
|---|---|---|
| `system` | Built by `system_message(now, location, passages)` in `training/sft_checks.py`; shape below | Always first. Context passages only when the example uses retrieval |
| `user` | `{"role": "user", "content": "..."}` | Plain text |
| `assistant` (answer) | `{"role": "assistant", "content": "..."}` | No `<think>` text; thinking stays off |
| `assistant` (tool call) | `{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "sky_now", "arguments": {"lat": 18.52, "lon": 73.86}}}]}` | `arguments` is an **object** (F2). Optional short reasoning may go in `content` before the call; nothing after |
| `tool` | `{"role": "tool", "name": "sky_now", "content": "<compact JSON string of the tool output>"}` | Output exactly as the real tool returns it (§5), serialised with `separators=(",", ":")` |

**Multiple tool calls in one turn** are allowed (several entries in `tool_calls`, one `tool` message per call, same
order) but rare: **≤ 5% of tool examples**. Parsing them is tested (§11).

**System message** (v1.1). The fixed prompt, a blank line, the time line, the optional location line, then the
optional context block:

```text
You are Quasar, a friendly astronomy assistant for beginners. Explain things simply and accurately. Use the context passages when they are relevant and cite them like [1]. Use a tool for anything that must be calculated (sky positions, telescope maths, object lookups). If you are not sure, say so.

Current local time: 2026-03-14T21:30:00+05:30
User location: Pune, 18.52, 73.86

# Context
[1] (wikipedia: Orion Nebula) <chunk text>
...
```

| Line | Rule |
|---|---|
| Prompt v1 | The fixed text above, frozen; changing it is a contract change |
| `Current local time: <ISO 8601 with UTC offset>` | **Always present.** The app sends the device's local time; training data varies dates across the whole year (sky questions at evening and night times) |
| `User location: <city>, <lat>, <lon>` | **Optional**: only when the app knows it (permission granted or set by the user). Coordinates in decimal degrees, north/east positive |

**Behaviour rules for sky questions** (`sky_now`, `identify`):

1. Location: use the `User location` line; else a location the user gives in the conversation (coordinates, or a
   major city); **else ask for the location. Never guess it.**
2. Time: "tonight at 9 pm" → `datetime` = that time on the date from `Current local time`, with the same offset.
   "Now" / "right now" → omit `datetime` (the tool uses the current time).
3. A coordinates-only reply is answered as "your area"; the model does not name a city the user never mentioned.

**RAG context block**, appended to the system message when retrieval is used. The **same shape in training and at
inference**: `k = 3` passages.

```text
# Context
[1] (wikipedia: Orion Nebula) <chunk text>
[2] (nasa: Jupiter) <chunk text>
[3] (orbit: <title or "web">) <chunk text>
```

Format per passage: `[n] (<source>: <title>) <text>`. Answers cite with `[n]`; the app maps `[n]` back to
`chunks.jsonl` for the sources panel. "I don't know" examples have context that does **not** contain the answer, and
the answer says so (e.g. "I'm not sure…").

---

## 4. `tools_v1` (frozen)

**Rule: training and inference use the exact same tool definitions.** The single copy is
[`contracts/tools_v1.json`](contracts/tools_v1.json). The training notebook, SFT generation and the app
(llama-server requests) all load that file and check its checksum before use:

```text
sha256(json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)) =
013f112c12324d612fe605551082010ed4fc9c0920cd09c28f62287b24381468
```

(The checksum is over canonical JSON, so git line-ending conversion doesn't change it.) Passed as `tools=` to
`apply_chat_template` and as `tools` in llama-server requests, always all four, in this order:

```json
[
  {
    "type": "function",
    "function": {
      "name": "sky_now",
      "description": "What is in the sky at a place and time: Sun, Moon, planets, bright stars.",
      "parameters": {
        "type": "object",
        "properties": {
          "lat": {
            "type": "number"
          },
          "lon": {
            "type": "number"
          },
          "datetime": {
            "type": "string",
            "description": "ISO 8601 with UTC offset; omit for now"
          }
        },
        "required": [
          "lat",
          "lon"
        ]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "scope_calc",
      "description": "Telescope and camera maths: magnification, field of view, exit pupil, limiting magnitude, 500 rule.",
      "parameters": {
        "type": "object",
        "properties": {
          "aperture_mm": {
            "type": "number"
          },
          "focal_length_mm": {
            "type": "number"
          },
          "eyepiece_mm": {
            "type": "number"
          },
          "crop_factor": {
            "type": "number"
          }
        },
        "required": [
          "aperture_mm",
          "focal_length_mm"
        ]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "catalog",
      "description": "Deep-sky object or named star facts, e.g. M42, Betelgeuse. Not planets.",
      "parameters": {
        "type": "object",
        "properties": {
          "name": {
            "type": "string"
          }
        },
        "required": [
          "name"
        ]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "identify",
      "description": "What is near where the user points now: Moon, planets, stars, deep-sky objects.",
      "parameters": {
        "type": "object",
        "properties": {
          "alt_deg": {
            "type": "number"
          },
          "az_deg": {
            "type": "number",
            "description": "0 = north, 90 = east"
          },
          "lat": {
            "type": "number"
          },
          "lon": {
            "type": "number"
          }
        },
        "required": [
          "alt_deg",
          "az_deg",
          "lat",
          "lon"
        ]
      }
    }
  }
]
```

Conventions: units in parameter names (`_mm`, `_deg`); latitude north-positive, longitude east-positive; azimuth
0 = north, 90 = east; `datetime` is ISO 8601 **with UTC offset**, omitted = now. Defaults that are not parameters:
eyepiece apparent field of view 50°, `crop_factor` 1.0, `identify` search radius 10° and time = now.

---

## 5. Tool outputs

Tools are deterministic (Plan.md Step 2) and return one JSON object. On bad input they return
`{"error": "<message>"}` and nothing else.

**`sky_now`**
```json
{"datetime": "2026-12-09T20:00:00+05:30", "location": {"lat": 18.52, "lon": 73.86},
 "sun": {"alt_deg": -24.1, "is_up": false}, "is_dark": true,
 "moon": {"phase_name": "waning crescent", "illumination_pct": 21, "alt_deg": -38.0, "az_deg": 62.4, "is_up": false},
 "planets": [{"name": "Jupiter", "alt_deg": 31.5, "az_deg": 75.2, "direction": "ENE", "mag": -2.6, "visible": true}],
 "bright_stars": [{"name": "Capella", "alt_deg": 32.0, "az_deg": 40.1, "mag": 0.08}]}
```
`visible` = above the horizon and the sky is dark enough for that magnitude. `direction` = 16-point compass.
`is_dark` = Sun below −12°.

**`scope_calc`** (inputs: `aperture_mm` 100, `focal_length_mm` 760, `eyepiece_mm` 15.2)
```json
{"magnification": 50.0, "true_fov_deg": 1.0, "exit_pupil_mm": 2.0, "focal_ratio": 7.6,
 "max_useful_magnification": 200, "limiting_magnitude": 12.7, "dawes_limit_arcsec": 1.16,
 "rule_500_exposure_s": 0.66}
```
Formulas: magnification = focal length / eyepiece; true FOV = 50° / magnification; exit pupil = aperture /
magnification; max useful = 2 × aperture (mm); limiting magnitude = 7.7 + 5·log10(aperture cm); Dawes = 116 /
aperture (mm); 500 rule = 500 / (focal length × crop factor). Fields that need a missing input (e.g. `magnification`
without `eyepiece_mm`) are `null`.

**`catalog`** (deep-sky objects and named stars only; planets go to `sky_now`)
```json
{"found": true, "name": "NGC1976", "messier": "M42", "common_names": ["Great Orion Nebula", "Orion Nebula"],
 "type": "Cl+N", "constellation": "Ori", "ra_deg": 83.8187, "dec_deg": -5.3897, "mag": 4.0, "mag_band": "V",
 "size_arcmin": [90.0, 60.0], "source": "OpenNGC"}
```
Values above are the real M42 row of `deep_sky.csv` (`type` uses OpenNGC codes, e.g. `Cl+N` = cluster with nebula).
Not found → `{"found": false, "name": "<query>"}`. Data: `deep_sky.csv` (OpenNGC) and `bright_stars.csv` (HYG).

**`identify`** (covers the **Moon, planets, bright stars and deep-sky objects**; Point & Ask needs the Moon and
planets most, which come from Skyfield + de421)
```json
{"datetime": "2026-12-12T22:00:00+05:30",
 "matches": [{"name": "Jupiter", "type": "planet", "alt_deg": 31.5, "az_deg": 75.2, "separation_deg": 2.1, "mag": -2.6},
             {"name": "Moon", "type": "moon", "alt_deg": 28.0, "az_deg": 80.3, "separation_deg": 6.0, "mag": -9.1}]}
```
`type` ∈ `moon | planet | star | deep_sky`. Sorted by `separation_deg`, at most 5 matches within 10°; empty list if
nothing bright is there.

The `sky_now` and `identify` values above show the shape only (the tools don't exist yet); real training examples
must use real tool outputs.

---

## 6. Training render and loss mask

- Render each record with `tokenizer.apply_chat_template(messages, tools=TOOLS_V1, tokenize=False)`; the full
  conversation, no generation prompt.
- **Loss on assistant tokens only**: everything after each `<|im_start|>assistant\n` up to and including its
  `<|im_end|>`. That covers the answer text, `<tool_call>` blocks and the empty think prefix (F5). System, user and
  tool-response tokens are masked (`-100`). Masking keys on the strings `<|im_start|>user\n` (instruction part) and
  `<|im_start|>assistant\n` (response part); tool responses start with `<|im_start|>user\n<tool_response>` (F3), so
  they are masked by the same rule.
- Examples longer than `max_seq_len` are **dropped and counted**, never truncated: a truncated tool call or answer
  teaches a broken format.

---

## 7. Token budget and `max_seq_len` (decided by a memory probe)

Measured with the Qwen3.5 tokenizer. Chunk lengths come from chunking every `corpus_clean.jsonl` doc at the given
size with 64-token overlap. Question/answer lengths come from the 1,000 smol-smoltalk chats in release v1 (first user
and first assistant turn), as a stand-in until `sft_v1` exists; the eval sets were not used.

| Part | Tokens (p50 / p90) |
|---|---|
| `tools_v1` block (incl. 202 fixed Qwen tokens) | 625 |
| System prompt v1 (incl. turn wrapper) | 67 |
| `Current local time` line | 31 |
| `User location` line (when present) | 20 |
| `# Context` line + 3 passage headers | 40 |
| RAG context, k=3, **512-token chunks** | 1,536 / 1,536 (mean 1,287; 63% of chunks are full size) |
| RAG context, k=3, **350-token chunks** | 1,050 / 1,050 (mean 940; 74% full size) |
| Question | 58 / 193 |
| Answer | 229 / 385 |
| Turn framing (incl. empty think) | 14 |
| **Total, (a) 512-token chunks** (with location line) | **2,620 / 2,911** |
| **Total, (b) 350-token chunks** (with location line) | **2,134 / 2,425** |

Simulated share of single-turn grounded examples that would not fit (100,000 samples of real chunk and Q/A lengths,
seed 42; time and location lines included):

| Option | Mean length | Over 2,048 | Over 3,072 |
|---|---|---|---|
| (a) 512-token chunks, k=3 | 2,502 | 90.1% | **2.3%** |
| (b) 350-token chunks, k=3 | 2,151 | **53.7%** | 1.3% |
| (b) 350-token chunks, k=3, answers ≤ 250 tokens | 2,110 | **47.4%** | 1.3% |
| 250-token chunks, k=3, answers ≤ 250 tokens | p50 1,790 | 3.8% | |
| 350-token chunks, **k=2**, answers ≤ 250 tokens | p50 1,716 | 2.8% | |

- **(b) as first stated doesn't hold:** with 2048 and 350-token chunks at k=3, about half of grounded examples would
  have to be dropped (truncation is not allowed, §6). A 2048 setup that fits needs **≤ 250-token chunks at k=3** or
  **≤ 350-token chunks at k=2**.
- **(a) fits:** with 3072, about 2% of grounded examples are dropped. Tool examples (~1,100–1,400 tokens) fit either
  way. Multi-turn examples with context must stay at ≤ 3 turns with beginner-length answers to fit.
- **Training time:** compute scales with the real tokens per example, not with `max_seq_len` (batch size 1, no
  padding). (a) has ~17% more tokens per grounded example than (b) (2,451 vs 2,100); across the expected mix
  (70% context examples, 10% multi-turn, 20% tool) that is **~14% more tokens per epoch, so roughly +15–20% training
  time** including attention's extra cost at longer lengths. About 15M tokens per epoch for 6,500 examples under (a)
  vs 13M under (b). Absolute hours are projected by the memory probe and measured on the first full run.
- **Memory:** both models train in bf16 (DECISIONS D36). The 2B runs on the L4 (24 GB); the 0.8B on the local RTX 3050
  measured 2.37 GB reserved of 4.29 GB at 3072 tokens (full-length worst case, runs.md).

**Decision rule (team, 2026-12-09; GPU updated 2026-12-10):** run the memory probe on the 2B's training GPU, the
**GCP L4 (24 GB, bf16)**: `training/gcp/run_train.sh --model 2b --mode probe` (Qwen3.5-2B, 3072-token sequences,
3 optimizer steps of 16 sequences each). If the L4's peak reserved memory leaves **≥ ~2 GB headroom**, use
**3072 for both models** with 512-token chunks, k=3. If not, use **2048 for both** with the chunking that fits
(above). One config value (`MAX_SEQ_LEN`) in the notebook; the result is recorded here, in CLAUDE.md and in
DECISIONS.md (D34).

---

## 8. Smoke data (until `sft_v1` exists)

- File: `smoke/sft_smoke.jsonl` (locally `astro-data/data/sft/smoke/`), built by `training/make_smoke_data.py`.
  54 conversations, every `id` starts with `smoke-`, every record has `meta.smoke: true`.
- Same format as real data (§2–§3), including tool calls and tool results, so the training notebook exercises the
  real code paths.
- Nothing in it is invented: passages and chat rows come from release v1, `catalog` outputs are real catalog rows,
  `scope_calc` uses the §5 formulas, and `sky_now` / `identify` outputs are computed with Skyfield + de421 by a
  prototype in the generator (not the `tools_v1` implementation), as `meta.generator` says. Answers are extracted or
  templated, not teacher output. Smoke data is **never** used for a real run or mixed into `sft_v1`.

---

## 9. Install versions

Source: Unsloth's Qwen3.5 fine-tuning guide, https://unsloth.ai/docs/models/qwen3.5/fine-tune (read 2026-12-09; no
last-updated date shown).

- Install: `pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo`. **No transformers or trl
  version is pinned**; the page says Qwen3.5 needs **transformers v5** and older versions won't work, and that
  Unsloth uses v5 by default "except for Colab environments".
- Their SFT example: `FastLanguageModel.from_pretrained(..., max_seq_length=2048, load_in_4bit=False,
  load_in_16bit=True, full_finetuning=False)`; `get_peft_model(r=16, lora_alpha=16, lora_dropout=0, bias="none",
  use_gradient_checkpointing="unsloth")` on q/k/v/o/gate/up/down, matching our shared settings.
- Their 0.8B and 2B notebooks are the **Vision** notebooks (F7); the guide has no separate text-only recipe for
  these sizes. Plan: load as in their SFT example and train **language layers only**, vision frozen; the smoke run
  confirms this works.
- VRAM for bf16 LoRA: 0.8B ≈ 3 GB, 2B ≈ 5 GB. QLoRA not recommended. Slow first steps while Triton kernels compile
  ("especially on T4 GPUs"; T4 is only our fallback).
- Export: `save_pretrained_gguf(dir, tokenizer, quantization_method="q4_k_m")` (also `"q8_0"`),
  `push_to_hub_gguf(...)`, `save_pretrained_merged(..., save_method="merged_16bit")`.
- **Version freeze:** the resolved versions are frozen in `training/requirements-train.txt`, and **both models install
  from that exact file** (GCP VM via `run_train.sh`, Kaggle fallback via the notebook). Every install keeps the machine
  image's own torch/torchvision/torchaudio (as constraints; uv on the VM, pip on Kaggle) and fails if CUDA is missing,
  torch changed or got installed inside the venv.

---

## 10. Decisions taken on this contract

| # | Decision |
|---|---|
| Q1 | All four tools on every example; definitions shortened and frozen as `tools_v1` (625 tokens; the 202-token Qwen instruction block is fixed, so going below 600 would mean dropping working parameters such as `sky_now.datetime`). Training and inference use the identical file (§4) |
| Q2 | Planets go to `sky_now`; `catalog` = deep-sky objects + named stars; `identify` covers Moon, planets, stars and deep-sky objects |
| Q3 | Citations as `[n]` in the answer text |
| Q4 | General-chat rows are rendered with tools present |
| Q5 | Multiple tool calls in one turn allowed, ≤ 5% of tool examples; llama-server parsing is tested (§11) |
| Q6 | v1.1: `Current local time` always in the system message, `User location` when known; sky questions without a known location ask for it (§3) |
| Pending | `max_seq_len` (§7): decided by the memory probe on the GCP L4 |

---

## 11. Tests this contract requires

| Test | Pass condition | Status |
|---|---|---|
| Render check | Every `sft_v1` record renders with `tools=TOOLS_V1` without error, and the `tools_v1` checksum matches | runs in the training notebook |
| Arguments are objects | No `tool_calls[].function.arguments` is a string | runs in the training notebook |
| **llama-server two-call parse** | `llama-server --jinja --reasoning off` with the fine-tuned GGUF: a response containing two `<tool_call>` blocks comes back as **two entries in `tool_calls`**, with arguments parsed into objects matching `tools_v1` | to do after the first GGUF export (needs a model that emits two calls; until then, also check with the base model's GGUF and a prompt asking for two lookups) |
| Tool outputs match §5 | Unit tests for each tool's output keys and types | tools team |
| System message shape | `parse_system_message` accepts every record's system message (time line present and valid, location line well-formed) | runs in the training notebook |
| Ask for location | Sanity chat: a sky question with no location line and no location in the message gets a question back, not a tool call | runs in the training notebook (sanity cell) |

---

## 12. Rendered examples (raw output of Qwen3.5's chat template)

Produced by `apply_chat_template(messages, tools=TOOLS_V1, tokenize=False)` with `Qwen/Qwen3.5-0.8B`, transformers
5.27.0. Text between the fences is exactly what the model is trained on.

### Example 1: grounded Q&A, no location line (917 tokens)

Record:
```json
{
  "id": "contract-example-1",
  "type": "grounded_qa",
  "messages": [
    {
      "role": "system",
      "content": "You are Quasar, a friendly astronomy assistant for beginners. Explain things simply and accurately. Use the context passages when they are relevant and cite them like [1]. Use a tool for anything that must be calculated (sky positions, telescope maths, object lookups). If you are not sure, say so.\n\nCurrent local time: 2026-03-14T19:45:00+05:30\n\n# Context\n[1] (wikipedia: Orion Nebula) The Orion Nebula (M42) is a diffuse nebula in the Milky Way, south of Orion's Belt. It is one of the brightest nebulae and is visible to the naked eye in the night sky. It is about 1,344 light-years away and is the closest region of massive star formation to Earth."
    },
    {
      "role": "user",
      "content": "What is the Orion Nebula?"
    },
    {
      "role": "assistant",
      "content": "The Orion Nebula (also called M42) is a huge cloud of gas and dust where new stars are being born. It sits just below the three stars of Orion's Belt, and it's bright enough to see without a telescope on a dark night: look for a small fuzzy patch in Orion's \"sword\". It's about 1,344 light-years away, which makes it the closest big star-forming region to us [1]."
    }
  ]
}
```

Rendered:
```text
<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "sky_now", "description": "What is in the sky at a place and time: Sun, Moon, planets, bright stars.", "parameters": {"type": "object", "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}, "datetime": {"type": "string", "description": "ISO 8601 with UTC offset; omit for now"}}, "required": ["lat", "lon"]}}}
{"type": "function", "function": {"name": "scope_calc", "description": "Telescope and camera maths: magnification, field of view, exit pupil, limiting magnitude, 500 rule.", "parameters": {"type": "object", "properties": {"aperture_mm": {"type": "number"}, "focal_length_mm": {"type": "number"}, "eyepiece_mm": {"type": "number"}, "crop_factor": {"type": "number"}}, "required": ["aperture_mm", "focal_length_mm"]}}}
{"type": "function", "function": {"name": "catalog", "description": "Deep-sky object or named star facts, e.g. M42, Betelgeuse. Not planets.", "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
{"type": "function", "function": {"name": "identify", "description": "What is near where the user points now: Moon, planets, stars, deep-sky objects.", "parameters": {"type": "object", "properties": {"alt_deg": {"type": "number"}, "az_deg": {"type": "number", "description": "0 = north, 90 = east"}, "lat": {"type": "number"}, "lon": {"type": "number"}}, "required": ["alt_deg", "az_deg", "lat", "lon"]}}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>

You are Quasar, a friendly astronomy assistant for beginners. Explain things simply and accurately. Use the context passages when they are relevant and cite them like [1]. Use a tool for anything that must be calculated (sky positions, telescope maths, object lookups). If you are not sure, say so.

Current local time: 2026-03-14T19:45:00+05:30

# Context
[1] (wikipedia: Orion Nebula) The Orion Nebula (M42) is a diffuse nebula in the Milky Way, south of Orion's Belt. It is one of the brightest nebulae and is visible to the naked eye in the night sky. It is about 1,344 light-years away and is the closest region of massive star formation to Earth.<|im_end|>
<|im_start|>user
What is the Orion Nebula?<|im_end|>
<|im_start|>assistant
<think>

</think>

The Orion Nebula (also called M42) is a huge cloud of gas and dust where new stars are being born. It sits just below the three stars of Orion's Belt, and it's bright enough to see without a telescope on a dark night: look for a small fuzzy patch in Orion's "sword". It's about 1,344 light-years away, which makes it the closest big star-forming region to us [1].<|im_end|>
```

### Example 2: tool call + tool result, location from the system line (1,165 tokens)

Record:
```json
{
  "id": "contract-example-2",
  "type": "tool_call",
  "messages": [
    {
      "role": "system",
      "content": "You are Quasar, a friendly astronomy assistant for beginners. Explain things simply and accurately. Use the context passages when they are relevant and cite them like [1]. Use a tool for anything that must be calculated (sky positions, telescope maths, object lookups). If you are not sure, say so.\n\nCurrent local time: 2026-12-09T18:20:00+05:30\nUser location: Pune, 18.52, 73.86"
    },
    {
      "role": "user",
      "content": "Which planets can I see tonight at 8 pm?"
    },
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        {
          "type": "function",
          "function": {
            "name": "sky_now",
            "arguments": {
              "lat": 18.52,
              "lon": 73.86,
              "datetime": "2026-12-09T20:00:00+05:30"
            }
          }
        }
      ]
    },
    {
      "role": "tool",
      "name": "sky_now",
      "content": "{\"datetime\":\"2026-12-09T20:00:00+05:30\",\"location\":{\"lat\":18.52,\"lon\":73.86},\"sun\":{\"alt_deg\":-24.1,\"is_up\":false},\"is_dark\":true,\"moon\":{\"phase_name\":\"waning crescent\",\"illumination_pct\":21,\"alt_deg\":-38.0,\"az_deg\":62.4,\"is_up\":false},\"planets\":[{\"name\":\"Jupiter\",\"alt_deg\":31.5,\"az_deg\":75.2,\"direction\":\"ENE\",\"mag\":-2.6,\"visible\":true},{\"name\":\"Saturn\",\"alt_deg\":48.9,\"az_deg\":205.3,\"direction\":\"SSW\",\"mag\":0.9,\"visible\":true}],\"bright_stars\":[{\"name\":\"Capella\",\"alt_deg\":32.0,\"az_deg\":40.1,\"mag\":0.08}]}"
    },
    {
      "role": "assistant",
      "content": "Good news: at 8 pm tonight in Pune two planets are up.\n\n- **Jupiter**: low in the east-northeast, about a third of the way up the sky. It's the brightest \"star\" there and hard to miss.\n- **Saturn**: high in the south-southwest, steady and yellowish.\n\nThe Moon won't be up yet, so the sky will be nice and dark."
    }
  ]
}
```

Rendered:
```text
<|im_start|>system
# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "sky_now", "description": "What is in the sky at a place and time: Sun, Moon, planets, bright stars.", "parameters": {"type": "object", "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}, "datetime": {"type": "string", "description": "ISO 8601 with UTC offset; omit for now"}}, "required": ["lat", "lon"]}}}
{"type": "function", "function": {"name": "scope_calc", "description": "Telescope and camera maths: magnification, field of view, exit pupil, limiting magnitude, 500 rule.", "parameters": {"type": "object", "properties": {"aperture_mm": {"type": "number"}, "focal_length_mm": {"type": "number"}, "eyepiece_mm": {"type": "number"}, "crop_factor": {"type": "number"}}, "required": ["aperture_mm", "focal_length_mm"]}}}
{"type": "function", "function": {"name": "catalog", "description": "Deep-sky object or named star facts, e.g. M42, Betelgeuse. Not planets.", "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
{"type": "function", "function": {"name": "identify", "description": "What is near where the user points now: Moon, planets, stars, deep-sky objects.", "parameters": {"type": "object", "properties": {"alt_deg": {"type": "number"}, "az_deg": {"type": "number", "description": "0 = north, 90 = east"}, "lat": {"type": "number"}, "lon": {"type": "number"}}, "required": ["alt_deg", "az_deg", "lat", "lon"]}}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>

You are Quasar, a friendly astronomy assistant for beginners. Explain things simply and accurately. Use the context passages when they are relevant and cite them like [1]. Use a tool for anything that must be calculated (sky positions, telescope maths, object lookups). If you are not sure, say so.

Current local time: 2026-12-09T18:20:00+05:30
User location: Pune, 18.52, 73.86<|im_end|>
<|im_start|>user
Which planets can I see tonight at 8 pm?<|im_end|>
<|im_start|>assistant
<think>

</think>

<tool_call>
<function=sky_now>
<parameter=lat>
18.52
</parameter>
<parameter=lon>
73.86
</parameter>
<parameter=datetime>
2026-12-09T20:00:00+05:30
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{"datetime":"2026-12-09T20:00:00+05:30","location":{"lat":18.52,"lon":73.86},"sun":{"alt_deg":-24.1,"is_up":false},"is_dark":true,"moon":{"phase_name":"waning crescent","illumination_pct":21,"alt_deg":-38.0,"az_deg":62.4,"is_up":false},"planets":[{"name":"Jupiter","alt_deg":31.5,"az_deg":75.2,"direction":"ENE","mag":-2.6,"visible":true},{"name":"Saturn","alt_deg":48.9,"az_deg":205.3,"direction":"SSW","mag":0.9,"visible":true}],"bright_stars":[{"name":"Capella","alt_deg":32.0,"az_deg":40.1,"mag":0.08}]}
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>

Good news: at 8 pm tonight in Pune two planets are up.

- **Jupiter**: low in the east-northeast, about a third of the way up the sky. It's the brightest "star" there and hard to miss.
- **Saturn**: high in the south-southwest, steady and yellowish.

The Moon won't be up yet, so the sky will be nice and dark.<|im_end|>
```

---

## Appendix A. Backend and tool interfaces as implemented on the `2b` branch

> Merged from the `2b` branch. This describes what the FastAPI backend (`quasar/`) returns today. Where it differs from
> sections 3-5 above (for example `sky_now` returns `datetime_utc` / `observer` instead of `datetime` / `location`),
> the models were trained on the sections above, so those shapes are what they expect.


Fixed schemas shared by `quasar/tools/`, `quasar/rag/`, `quasar/sft/`, `quasar/eval/`, `quasar/backend/`, and `frontend/`.

---

### A.1. Retrieval Interface (`quasar/rag/retriever.py`)

```python
retrieve(query: str, k: int = 5) -> list[dict]
```

Each returned chunk dict contains:
```json
{
  "chunk_id": "wikipedia-3db2991a3bd1f2ca#0",
  "doc_id": "wikipedia-3db2991a3bd1f2ca",
  "source": "wikipedia",
  "title": "Orion Nebula",
  "url": "https://en.wikipedia.org/wiki/Orion_Nebula",
  "license": "CC BY-SA 4.0",
  "attribution": "Wikipedia contributors...",
  "reading_level": "intermediate",
  "topic_bucket": "stars",
  "text": "...",
  "score": 0.8124
}
```

---

### A.2. Deterministic Astronomy Tools (`quasar/tools/`)

All tools return JSON-serializable `dict` objects and never raise on bad user inputs (return `{"error": "..."}` or `{"found": false, ...}`).

#### 2.1 `sky_now`
Compute visible planets, Moon phase, twilight status, brightest visible stars, and bright Messier/NGC targets for an observer.

**Input:**
```json
{
  "lat": 18.5204,
  "lon": 73.8567,
  "datetime": "2026-12-09T20:00:00+05:30"
}
```
- `datetime` is optional (ISO-8601 string; defaults to current UTC time).

**Output:**
```json
{
  "datetime_utc": "2026-12-09T14:30:00Z",
  "observer": {"lat": 18.5204, "lon": 73.8567},
  "sun": {"alt_deg": -24.1, "az_deg": 251.3, "is_daylight": false, "twilight_phase": "astronomical_night"},
  "moon": {"phase_name": "New Moon", "illumination_pct": 1.2, "alt_deg": -10.5, "az_deg": 244.0, "visible": false},
  "planets": [
    {"name": "Jupiter", "alt_deg": 42.3, "az_deg": 112.1, "direction": "ESE", "visible": true}
  ],
  "bright_stars": [
    {"name": "Sirius", "bayer": "Alp", "con": "CMa", "mag": -1.44, "alt_deg": 28.4, "az_deg": 124.0, "direction": "SE"}
  ],
  "deep_sky_highlights": [
    {"name": "NGC1976", "messier": "M42", "common_names": "Great Orion Nebula", "type": "HII", "mag": 4.0, "alt_deg": 35.1, "az_deg": 108.4, "direction": "ESE"}
  ]
}
```

#### 2.2 `scope_calc`
Compute optical and astrophotography metrics from telescope / eyepiece / camera parameters.

**Input:**
```json
{
  "aperture_mm": 200,
  "focal_length_mm": 1200,
  "eyepiece_mm": 25,
  "eyepiece_afov_deg": 52.0,
  "barlow": 1.0,
  "sensor_focal_mm": 50.0,
  "crop_factor": 1.5
}
```
- Required: `aperture_mm > 0`, `focal_length_mm > 0`.
- Optional: `eyepiece_mm` (for visual metrics), `eyepiece_afov_deg` (default `52.0`), `barlow` (default `1.0`), `sensor_focal_mm` (defaults to `focal_length_mm * barlow` for 500-rule if omitted), `crop_factor` (default `1.0`).

**Output:**
```json
{
  "aperture_mm": 200.0,
  "focal_length_mm": 1200.0,
  "focal_ratio": 6.0,
  "dawes_limit_arcsec": 0.58,
  "light_gathering_vs_eye": 816.3,
  "limiting_magnitude": 13.28,
  "min_useful_magnification": 28.6,
  "max_useful_magnification": 400.0,
  "magnification": 48.0,
  "true_fov_deg": 1.08,
  "exit_pupil_mm": 4.17,
  "rule_500_max_exposure_s": 6.67
}
```
Formulas:
- `dawes_limit_arcsec = 116 / aperture_mm`
- `light_gathering_vs_eye = (aperture_mm / 7.0) ** 2` (7 mm dark-adapted pupil)
- `limiting_magnitude = 6.0 + 5 * log10(aperture_mm / 7.0)`
- `max_useful_magnification = 2.0 * aperture_mm`, `min_useful_magnification = aperture_mm / 7.0`
- `magnification = (focal_length_mm * barlow) / eyepiece_mm`
- `true_fov_deg = eyepiece_afov_deg / magnification`
- `exit_pupil_mm = aperture_mm / magnification`
- `rule_500_max_exposure_s = 500.0 / (effective_focal_mm * crop_factor)`

#### 2.3 `catalog`
Look up a planet, bright star (`bright_stars.csv`), or deep-sky object (`deep_sky.csv`).

**Input:**
```json
{"name": "M42"}
```
**Output:**
```json
{
  "found": true,
  "query": "M42",
  "kind": "deep_sky",
  "canonical_name": "NGC1976",
  "messier": "M42",
  "common_names": "Great Orion Nebula, Orion Nebula",
  "object_type": "HII",
  "constellation": "Ori",
  "ra_hms": "05:35:16.48",
  "dec_dms": "-05:23:22.8",
  "ra_deg": 83.8187,
  "dec_deg": -5.3897,
  "magnitude": 4.0,
  "mag_band": "V",
  "maj_axis_arcmin": 90.0,
  "min_axis_arcmin": 60.0,
  "distance_pc": null,
  "notes": null,
  "matches": []
}
```
- `M101` resolves to `NGC5457` (prefers non-`Dup` canonical entry over OpenNGC's `M102` duplicate row).
- `M102` returns `found: true, kind: "ambiguous"` explaining the OpenNGC `Dup` cross-reference to `M101` (Pinwheel Galaxy) / historical NGC 5866 ambiguity.

#### 2.4 `identify`
Point & Ask: identify the closest bright planets, Moon, bright stars, and Messier objects near a sky pointing `(alt_deg, az_deg)` (also accepts `alt`, `az`).

**Input:**
```json
{
  "alt_deg": 35.0,
  "az_deg": 120.0,
  "lat": 18.5204,
  "lon": 73.8567,
  "datetime": "2026-12-09T20:00:00+05:30",
  "radius_deg": 15.0,
  "limit": 5
}
```
**Output:**
```json
{
  "pointing": {"alt_deg": 35.0, "az_deg": 120.0, "direction": "ESE", "lat": 18.5204, "lon": 73.8567, "datetime_utc": "2026-12-09T14:30:00Z"},
  "best_match": {
    "name": "Sirius",
    "kind": "star",
    "angular_separation_deg": 3.42,
    "alt_deg": 32.1,
    "az_deg": 122.4,
    "magnitude": -1.44,
    "constellation": "CMa"
  },
  "matches": []
}
```

---

### A.3. Qwen3.5 Tool-Call Format (Training + `llama-server --jinja --reasoning off`)

Used consistently across `sft_v1`, `eval/`, and `backend/`:
```xml
<tool_call>
<function=catalog>
<parameter=name>
M42
</parameter>
</function>
</tool_call>
```
And OpenAI-compatible JSON tool schemas are supplied to `llama-server` so `--jinja --reasoning off` parses both formats cleanly.

---

### A.4. Backend HTTP / SSE API (`quasar/backend/`)

- `GET /api/health` → `{"status": "ok", "model": "...", "rag_chunks": 120000, "llm_reachable": true}`
- `POST /api/chat`
  - Request:
    ```json
    {
      "messages": [{"role": "user", "content": "What is the Orion Nebula?"}],
      "location": {"lat": 18.52, "lon": 73.85},
      "use_rag": true,
      "use_tools": true
    }
    ```
  - SSE events (`text/event-stream`):
    - `event: status` → `{"stage": "retrieving" | "tool_call" | "generating", "detail": "..."}`
    - `event: tool_result` → `{"tool": "catalog", "args": {...}, "result": {...}}`
    - `event: sources` → `{"sources": [...]}`
    - `event: token` → `{"text": "..."}`
    - `event: done` → `{"answer": "...", "sources": [...], "tool_calls": [...], "claims": [{"text": "...", "grounded": true, "badge": "verified" | "caution"}]}`
    - `event: error` → `{"message": "..."}`
- `POST /api/identify`
  - Request: `{"alt_deg": 35.0, "az_deg": 120.0, "lat": 18.52, "lon": 73.85, "datetime": null, "explain": true}`
  - Response: `{"identification": {...}, "explanation": "...", "sources": [...]}`
