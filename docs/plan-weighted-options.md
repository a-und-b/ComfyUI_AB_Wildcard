# Plan: context-aware option weights (decide model + rated wildcards)

Status: planned 2026-12-11, nothing built. One feature with two sources of
weight: a local decide model (how well an option fits this prompt) and, later,
ratings (how well an option did in past images). Replaces the open planning of
`docs/idea-rated-wildcards.md`, which stays as the record of that idea.

Background: the research report
https://claude.ai/artifact/44Xi4LThPEq1d1ThjYnGc4, section "Decide-Modell".
A decide model takes a question and a fixed list of options and returns one
probability per option. Jev itself is proprietary; the LLM-as-Jev paper
(arXiv 2610.02076) gets the same from an ordinary LLM by reading the logprobs
of numbered or lettered options.

## Goal

A wildcard pick is drawn by the seed as today, but from a distribution that
favours options which fit the rest of the prompt (or a reference image, or a
briefing). Same seed and same model answer give the same prompt. Every option
keeps a chance.

Use cases, ranked by Holger (2026-12-11):

1. Weights over a large wildcard file by fit to the rest of the prompt, the
   seed draws weighted. **Core.**
2. A reference image (AB Image from Folder) decides, via a vision model.
3. Yes/no contradiction check with reroll.
4. LoRA pick by style, for AB LoRA Loader.
5. A briefing text as preference.
6. The model as prior for rated wildcards; ratings correct it later.

## Non-goals

- A model, an HTTP client or a network call in AB Wildcard. The README promise
  ("loads no models, makes no network calls and needs nothing but PyYAML")
  stays true. The call lives in AB Simple Ollama.
- The model choosing the option. It only weights; the seed chooses.
- Weighting sequences (`{~…}`, `{@…}`, `{!…}`, `__~file__`): they step by seed
  and stay deterministic.
- Text rewriting (`spin`, `fit`, …): that stays with the existing Prep/Apply
  operations.
- OpenJev or any other non-commercial (CC BY-NC) model.

**Supersedes a non-goal of `plan-llm-ops.md`**: "LLM-based wildcard picking:
it drifts to safe entries and kills batch diversity". That holds when the
model picks. Here the model only shifts weights, the seed still draws, and
every option keeps a floor of `(1−λ)/n` (see decision 3), so a batch stays
varied. The batch-diversity check in stage 1 is what keeps this claim honest.

## Verified (2026-12-11)

- **Ollama returns per-token logprobs.** `/api/chat` and `/api/generate` take
  `logprobs: true` and `top_logprobs: 0–20` (server rejects more with HTTP
  400); the response carries `logprobs[i].top_logprobs[{token, logprob}]`
  (source: `ollama/ollama` `api/types.go`). Checked live on dd-machine, Ollama
  0.35.1 (systemd service, `OLLAMA_HOST=0.0.0.0:1337`), model
  `hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_0`, `think: false`, temperature 0:
  "medieval knight resting in a stone chapel at night, which lighting fits?"
  over six lettered options gave candle light 0.80, moonlight 0.08, neon 0.06,
  fluorescent 0.04, golden hour 0.02, laser beams 0.01. 3.9 s including model
  load with `keep_alive: 0`; 1.9 s on the second call.
- An assistant prefill ("Best answer: ") also works on `/api/chat`, but is not
  needed: with a system line "Answer with the letter of the best option only."
  the first token is the letter.
- **Limit that shapes the design:** `top_logprobs` ≤ 20, so one call ranks at
  most 20 options (letters A–T). Qwen tokenizers split numbers into single
  digits, so letters, not numbers, label the options.
- Not checked: logprobs with an image attached (`images` on `/api/chat`),
  position bias (option A favoured), embedding quality for "fits".

## Decisions (Holger, 2026-12-11)

1. **Where the call lives.** `pick` markers are pure text work in AB LLM Prep
   and AB LLM Apply (AB Wildcard). The model call is a new node **AB Ollama
   Decide** in AB Simple Ollama, from the first stage, because weights are the
   core and only a logprob call gives them. A plain text generator between
   Prep and Apply is not a supported pick path (Apply falls back to uniform).
2. **Syntax: `[gen pick (question): …]`**, in the existing marker grammar.
   - `[gen pick: __lighting__]`, a wildcard file as option list
   - `[gen pick: candle light | moonlight | torches]`, inline options
   - `[gen pick (which light suits the scene?): __lighting__]`, the hint is
     the question; without one Prep asks "which option fits best".
   AB Wildcard leaves pick markers unresolved (today wildcards inside a
   marker resolve first, which is right for `fit` but would hide the options
   here). Apply expands the drawn line afterwards, so nested `__x__` and
   `{a|b}` in an option still work.
3. **Probabilities → seeded weights: one knob.** Apply gets a `seed` input and
   a `model influence` λ (0–1, default 0.8):
   `w_i = λ·p_i + (1−λ)/n`, drawn with `random.Random(f"{seed}|{marker index}")`
   by inverse CDF over the options in file order. `p_i` is rounded to 3
   decimals first, so tiny numeric noise between GPUs cannot flip a pick
   unless the draw lands right on a boundary. λ = 0 is today's uniform pick.
   Fallback: a missing or unparseable answer for a marker → uniform draw, the
   report says so. Ollama unreachable or the model missing → AB Ollama Decide
   raises (loud, not a silent uniform run).
4. **Large files (> 20 options): embedding prefilter, then decide.** AB Ollama
   Decide embeds the context and every option (`/api/embed`), keeps the 20
   most similar, and runs the logprob call on those. Options outside the top
   20 get `p = 0`, so they keep only the floor `(1−λ)/n`. Option embeddings
   are cached per (embedding model, option text), so a file is embedded once;
   per run only the context is embedded.

Assumed, not decided (correct at stage start if wrong):
- One Ollama on dd-machine serves both machines; the Mac's ComfyUI points AB
  Ollama Decide at it over Tailscale (the node's URL field), no Ollama install
  on the Mac.
- Models: decide `Qwen3.5-2B` (present on dd-machine, verified above); vision
  `qwen3-vl:8b` class (a variant is present); embedding `qwen3-embedding:0.6b`
  (Apache-2.0, needs one `ollama pull`). Check the licence of `kev-4b` before
  considering it.

## Design

```
AB Wildcard ─text─► AB LLM Prep (markers: pick) ─prompt (JSON request)─► AB Ollama Decide ─answer─► AB LLM Apply ─text─► CLIP Text Encode
   seed ──┐              │   context (briefing) ┄┄►      ▲ image (optional)                    ▲  ▲ seed, λ
          │              └────────────────────────── plan ──────────────────────────────────────┘  │
          └────────────────────────────────────────────────────────────────────────────────────────┘
```

**AB Wildcard** — protects `[gen pick…]` markers from expansion (as it already
protects `__#` and LoRA hashes), so they reach the output verbatim. Known limit
inherited: the comment stripper still cuts `#` and `//` inside a marker.

**AB LLM Prep** — new combo `markers`: `rewrite` (today's behaviour: every
operation except `pick`; pick markers pass through untouched, so existing
graphs don't change) · `pick` (only pick markers). A prompt with both kinds runs
two Prep/Apply pairs in series. For `pick`:
- resolves the options: `__file__` via the existing `TagLoader.load_tags`
  (reading files is no network), inline options by `|`;
- builds one decide request per marker: question, context (scope `full` = rest
  of the prompt with the marker removed, `input` = the `context` input, e.g. a
  briefing), options. LoRA tags stay visible in the option text (use case 4:
  the tag name is often the only hint to the style).
- `prompt` output is a JSON string `{"ab_decide": 1, "requests": [...]}`: a
  plain string, so the two packs share no custom type.

**AB Ollama Decide** (AB Simple Ollama) — inputs: URL, decide model, optional
embedding model, optional image, `prompt` (the JSON request). Per request:
prefilter if more than 20 options, letter the options, one `/api/chat` with
`logprobs`, `top_logprobs: 20`, `think: false`, `temperature: 0`, softmax over
the letters found. Output: one line per request, `N: A=0.80 B=0.08 …`, mapped
back to the original option indices (`N: 12=0.80 40=0.08 …`). Reuses
`_normalize_ollama_url` / `_allowed_hosts` and the image encoding of
`SimpleOllamaNode`.

**AB LLM Apply** — new inputs `seed` and `model influence`. Parses the answer
lines, computes the weights (decision 3), draws, expands the drawn line with
the AB Wildcard engine (same seed), splices it in. Report per marker: the
drawn option, its weight, the top three, or "uniform: <why>". Limit: `$variables`
set in the original prompt are not visible to that second expansion.

**Rated wildcards (stage 5)** multiply into the same formula:
`w_i ∝ (λ·p_i + (1−λ)/n) · r_i`, with `r_i` from the ratings ledger and a floor
above zero. Without a decide model (plain `__file__` picks) `w_i ∝ r_i`. The
idea doc's points stay: a trace of picks, a ledger, a minimal rating UI in
ComfyUI, a "use ratings" switch.

## Stages

Ordered by dependency; each ends releasable.

0. **Spike** (no shipped code): position bias (same options in two orders,
   compare), logprobs with an image on the vision model, embedding top-20 on a
   real 100+ line file (does the right option land in the top 20?).
1. **pick for ≤ 20 options** (use cases 1 small, 5): AB Wildcard marker
   protection; Prep `markers: pick`; AB Ollama Decide without prefilter;
   Apply weights, seed, fallback, report; example workflow; README section
   (and the README promise checked word for word).
2. **Large files** (use case 1 complete): embedding prefilter and cache in
   AB Ollama Decide.
3. **Image and LoRA** (use cases 2, 4): image input on Decide, tested with AB
   Image from Folder; a LoRA wildcard file picked by style and loaded by AB
   LoRA Loader.
4. **Contradiction check with reroll** (use case 3). Open design: a graph has
   no loop, so "reroll" is likely k candidate expansions and a decide over
   "which is most coherent". Settle at stage start.
5. **Rated wildcards** (use case 6): trace output on AB Wildcard, ledger,
   rating UI, ratings in the weight formula. The idea doc's open questions
   (storage, scale, UI place, option identity, team use on dd-machine) are
   decided at stage start.

## Checks

- pytest (AB Wildcard): pick markers survive expansion verbatim, other
  markers unchanged; Prep `rewrite` ignores pick markers (old graphs give the
  same output), `pick` builds the JSON request; Apply: weight formula, λ = 0
  equals uniform, same seed + same answer → same pick, missing/garbled answer →
  uniform with report, drawn line is expanded.
- pytest (AB Simple Ollama): Decide against a mocked `/api/chat` and
  `/api/embed`: letter mapping, prefilter keeps 20, index mapping back,
  unreachable host raises, allowlist respected.
- **Batch diversity** (the non-goal this plan reverses): 20 seeds over the
  knight/chapel lighting example with λ = 0.8 yield at least 3 distinct
  options, and the most likely one most often.
- Live on dd-machine: the chain runs from the API and the frontend; a saved
  graph reloads with every widget value (frontend 1.58/1.59 misload widgets
  next to seed widgets and DynamicCombos).
- Mac: the same graph against dd-machine's Ollama over Tailscale.
