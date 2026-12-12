# Plan: context-aware option weights (decide model + rated wildcards)

Status: planned 2026-12-11; stage 0 spike and extended series done 2026-12-12, decisions 5–10 taken; nothing built in the pack. One feature with two sources of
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
every candidate keeps a floor (decisions 3 and 7), so a batch stays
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

## Spike results (stage 0, 2026-12-12)

Report: https://claude.ai/artifact/D2yMWnxEbjgRhVPFNPBiXF. Lab code outside
the repo (`~/dev/comfy/ab_decide_lab/`: `decide_core.py`, `spike.py`, a lab
node "AB Decide Lab (spike)" installed on dd-machine as
`custom_nodes/ab_decide_lab`, not part of any pack). Models: Qwen3.5-2B
(`hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_0`), Qwen3-VL-8B
(`huihui_ai/qwen3-vl-abliterated:8b-instruct`), `qwen3-embedding:0.6b`.

- **All six use cases carry**, with the right model per purpose:
  - 1 (large file): 90 backgrounds, prefilter to 20 then decide: 4/5 plausible
    on 2B, 5/5 on 8B; 0.06 s per pick on 2B once the file is embedded (first
    embedding of the file 9.3 s).
  - 2 (image): mood 4/4 on 8B, 2/4 on 2B (Qwen3.5-2B takes images too);
    LoRA from an image only 2/4 on both. 8B 18 s per image including a caption
    for the prefilter.
  - 3 (contradiction): 8B separates 12/12 (P(yes) 0.00 vs ≥ 0.996); 2B only
    narrowly (≤ 0.54 vs ≥ 0.61). Reroll with seed+1 works when the check sits
    in the node that expands the template.
  - 4 (LoRA by style): with LoRA Manager sidecars (`<lora>.metadata.json`:
    `model_name`, `tags`, trained words, description, `base_model`; 890 of
    895 LoRAs on dd-machine have one), `[gen pick: loras: MiniMax H3]` lists
    all 87 LoRAs of that base model; the prefilter kept the right one in the
    top 20 in 12 of 12 runs, 8B picks it 6/6 (0.8–0.9 s), 2B 4/6. The full
    description distracts the 2B (one hit gained, one lost); name, tags and
    trigger words are enough.
  - 5 (briefing): plausible on both.
  - 6 (ratings): only the arithmetic checked, no real ratings.
- **Speed:** 0.04 s per decide call on 2B, 0.09 s on 8B, model loaded.
- **Position bias (2B):** the favourite flips in 2 of 6 questions when the
  options are reversed; asking in both orders and averaging gives 6/6. Make
  both orders the default (two calls).
- **The 8B is near-binary:** top option ≥ 0.98 in 24 of 30 answers. With the
  one-knob formula, weighting then degrades to "model favourite or floor";
  20 seeds at λ = 1 give 3 distinct lighting options on 8B vs 4 on 2B.
- **Embedding queries need the instruction prefix** of qwen3-embedding
  (`Instruct: … Query: …`): "castle courtyard" for a knight moves from rank 5
  to rank 1.

Extended series (same day, `series.py`, `series_f.py`; test wildcards in
`wildcards/decide-lab/` on dd-machine: 8 worlds, 24 characters, 176 options,
every line belongs to one world, so "fits" is countable):
- **8B everywhere.** Favourite fits the character's world in 84 % of 96
  questions over 48 options (2B 66 %, uniform 12.5 %); 0.12 s per pick on 8B
  vs 0.14 s on 2B with both models loaded. The 4.2 s of the first run was a
  model swap in VRAM. The 2B's favourite flips on reversed order in 67 % of
  questions (8B 32 %).
- **No second knob.** `spread` 2 leaves the 8B unchanged (67 % → 66 % fitting
  draws at λ 0.8) and costs the 2B (42 % → 31 %). λ trades fit against variety:
  8B at λ 0.8 gives 67 % fitting draws and 2.4 distinct fitting options over
  50 seeds; at λ 1 84 % but nearly always the same one.
- **Floor over the prefiltered 20** raises fitting draws slightly (67 % → 70 %).
- **Picks must not see each other's draws.** In a chain where each pick reads
  the earlier ones, one misfit pulls the next ones along (knight → tweed
  deerstalker → pocket watch → London daylight); 2.15 of 4 parts fit on 8B.
- **The base-model filter is required for LoRAs.** Over all 890 LoRAs the
  prefilter still finds the right one 13/13, but the 8B picks it only 6/13:
  the misses are the same style trained for another base model. With the
  filter 13/13 (2B 9/13).
- **Image → LoRA is limited by the prefilter:** a LoRA's own preview image as
  reference puts that LoRA in the prefiltered 20 only 9/16 times (caption
  query); 8B ranks it first 6/16.
- **Per-option yes/no scoring is worse** than the letter softmax: fitting
  options 0.80, others 0.45, 36 % fitting draws.
- **Subtle contradictions** (one part from another world) only at AUC 0.81
  (8B); the check catches outliers, not fine mismatches.

Decisions 5–7 below settle the questions the spike left open.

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
   `w_i = λ·p_i + (1−λ)/n`, drawn with
   `random.Random(f"{seed}|{marker text}|{occurrence}")` by inverse CDF over
   the options in file order. The salt is the marker's own text (plus its
   count among identical markers in the prompt), not its position: the lab
   used the index, and the MOSS showcase on 2026-12-12 showed two Apply nodes
   with different templates landing in the floor at the same slot because
   their 4th markers shared a salt. With the text as salt, reordering a
   template does not change a pick, and the same marker in two branches
   (λ 0 vs λ 0.8) still shares its noise, which is what a side-by-side
   comparison wants. `p_i` is rounded to 3
   decimals first, so tiny numeric noise between GPUs cannot flip a pick
   unless the draw lands right on a boundary. λ = 0 is today's uniform pick.
   Fallback: a missing or unparseable answer for a marker → uniform draw, the
   report says so. Ollama unreachable or the model missing → AB Ollama Decide
   raises (loud, not a silent uniform run).
4. **Large files (> 20 options): embedding prefilter, then decide.** AB Ollama
   Decide embeds the context and every option (`/api/embed`), keeps the 20
   most similar, and runs the logprob call on those. Options outside the top
   20 get weight 0 (decision 7). Option embeddings
   are cached per (embedding model, option text), so a file is embedded once;
   per run only the context is embedded.

## Decisions after the spike (Holger, 2026-12-12)

Taken as recommended in the spike report, on the extended series' numbers
(see "Spike results").

5. **One model for everything: the 8B** (`qwen3-vl:8b` class) decides
   weights, images and the check. It fits better than the 2B (84 % vs 66 %)
   with less position bias and the same speed once loaded. The model stays an
   input on AB Ollama Decide, so a machine without room for the 8B can set the
   2B.
   Confirmed the same day by a comparison of eleven local models
   (`bench.py`, report section "Modellvergleich"): Qwen3.8-27B, Qwen3.6-35B-A3B
   and Gemma-4-26B-A4B weight no better (85–88 % vs 85 %) at 18–24 GB and
   2–5× the time. The official `qwen3.5:9b` is an equal alternative (82 %,
   better check and image → LoRA). `qwen3.5:4b` weights as well (85 %) but
   cannot check (AUC 0.68), so on a small machine it replaces the 2B for
   weights only. Finetunes (Satyr-4B, a "heretic" Qwen3-VL-8B) fail; use
   official or cleanly abliterated models. A large model improves only the
   contradiction check (AUC up to 0.89 vs 0.81).
6. **No second knob.** λ is the only one; `spread` had no effect on the 8B.
   The lab's `spread` does not go into the pack.
7. **The floor covers the candidates only.** For lists over 20 the candidates
   are the 20 prefiltered options: `w_i = λ·p_i + (1−λ)/k` for them (k = 20),
   0 for the rest. Lists of up to 20 are unchanged (k = n). Decide's answer
   names the candidates so Apply can spread the floor; a missing answer still
   draws uniformly over all options (decision 3's fallback).
8. **Separate nodes, shipped with a subgraph.** Prep, Decide and Apply stay
   single nodes in their packs (decision 1). Stage 1's example workflow wraps
   them with one shared seed in a subgraph "AB Decide Pick", so a user wires
   one block instead of four nodes. Considered and set aside on 2026-12-12: a
   new combined pack ("AB Prompt Lab") with fewer, larger nodes. It would mean
   maintaining old and new packs side by side (the Registry cannot deprecate
   single nodes, and existing workflows must keep loading), and a network
   node inside AB Wildcard risks the Registry's network-call flag. Revisit
   only from user tasks, not from the pack layout. Architecture page:
   https://claude.ai/artifact/Xvg45ZN8LbCsLB4o6gaDyq.
9. **Mixed prompts: pick first, then rewrite.** A prompt with pick and
   rewrite markers runs the pick pair (Prep `pick` → Decide → Apply) before
   the rewrite pair (Prep `rewrite` → text generator → Apply), so `[gen fit]`
   and the other rewrite operations see the drawn options. The example
   workflow for mixed markers shows this order.
10. **Stage 4 is planned after a lab test.** Before the stage is planned, the
    lab measures "which of k variants is coherent" as a pick over whole
    prompts (k expansions with seed, seed+1, …) against the yes/no check
    (8B: AUC 0.81 on subtle mixes). The stage's design follows that result.

Assumed, not decided (correct at stage start if wrong):
- One Ollama on dd-machine serves both machines; the Mac's ComfyUI points AB
  Ollama Decide at it over Tailscale (the node's URL field), no Ollama install
  on the Mac.
- Models: decide and vision `qwen3-vl:8b` class (decision 5; a variant is
  present on dd-machine); embedding `qwen3-embedding:0.6b`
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
two Prep/Apply pairs in series, the pick pair first (decision 9). For `pick`:
- resolves the options: `__file__` via the existing `TagLoader.load_tags`
  (reading files is no network), inline options by `|`;
- builds one decide request per marker: question, context (scope `full` = rest
  of the prompt with every pick marker removed, so no pick sees another's
  draw, `input` = the `context` input, e.g. a
  briefing), options. LoRA tags stay visible in the option text, followed by
  what the LoRA's sidecar says (name, tags, trigger words); the model reads
  that text, the drawn option stays the tag as written. A source
  `loras: <base model>` lists every LoRA whose sidecar `base_model` matches,
  so a pick never offers a LoRA for another model family.
- `prompt` output is a JSON string `{"ab_decide": 1, "requests": [...]}`: a
  plain string, so the two packs share no custom type.

**AB Ollama Decide** (AB Simple Ollama) — inputs: URL, decide model, optional
embedding model, optional image, `prompt` (the JSON request). Per request:
prefilter if more than 20 options, letter the options, `/api/chat` with
`logprobs`, `top_logprobs: 20`, `think: false`, `temperature: 0`, softmax over
the letters found; asked twice, options forward and reversed, and averaged
(position bias, see the spike). Output: one line per request, mapped back to
the original option indices and listing every candidate, zeros included, so
Apply knows where the floor goes (decision 7): `N: 12=0.80 40=0.08 3=0.00 …`. Reuses
`_normalize_ollama_url` / `_allowed_hosts` and the image encoding of
`SimpleOllamaNode`.

**AB LLM Apply** — new inputs `seed` and `model influence`. Parses the answer
lines, computes the weights (decision 3), draws, expands the drawn line with
the AB Wildcard engine (same seed), splices it in. Report per marker: the
drawn option, its weight, the top three, or "uniform: <why>". Limit: `$variables`
set in the original prompt are not visible to that second expansion.

**Rated wildcards (stage 5)** multiply into the same formula:
`w_i ∝ (λ·p_i + (1−λ)/k) · r_i` (k candidates, decision 7), with `r_i` from the ratings ledger and a floor
above zero. Without a decide model (plain `__file__` picks) `w_i ∝ r_i`. The
idea doc's points stay: a trace of picks, a ledger, a minimal rating UI in
ComfyUI, a "use ratings" switch.

## Stages

Ordered by dependency; each ends releasable.

0. **Spike** (no shipped code): done 2026-12-12, see "Spike results" above.
1. **pick for ≤ 20 options** (use cases 1 small, 5): AB Wildcard marker
   protection; Prep `markers: pick`; AB Ollama Decide without prefilter;
   Apply weights, seed, fallback, report; example workflow with the
   "AB Decide Pick" subgraph (decision 8); README section
   (and the README promise checked word for word).
2. **Large files** (use case 1 complete): embedding prefilter and cache in
   AB Ollama Decide.
3. **Image and LoRA** (use cases 2, 4): image input on Decide, tested with AB
   Image from Folder; a LoRA wildcard file picked by style and loaded by AB
   LoRA Loader.
4. **Contradiction check with reroll** (use case 3). Open design: a graph has
   no loop, so "reroll" is likely k candidate expansions and a decide over
   "which is most coherent". Lab test first (decision 10), then settle the
   design, including which node produces the k variants.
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
