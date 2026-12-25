<div align="center">

# AB Wildcard: dynamic prompts and wildcards for ComfyUI

<br />

[![Star this repo](https://img.shields.io/github/stars/a-und-b/ComfyUI_AB_Wildcard?style=for-the-badge&logo=github&label=Star&color=yellow)](https://github.com/a-und-b/ComfyUI_AB_Wildcard/stargazers)
&nbsp;
[![Comfy Registry installs](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fapi.comfy.org%2Fnodes%2Fab_wildcard&query=%24.downloads&label=registry%20installs&style=for-the-badge&color=5b6cff)](https://registry.comfy.org/nodes/ab_wildcard)
&nbsp;
[![Comfy Registry version](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fapi.comfy.org%2Fnodes%2Fab_wildcard&query=%24.latest_version.version&label=version&prefix=v&style=for-the-badge&color=333)](https://registry.comfy.org/nodes/ab_wildcard)
&nbsp;
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?style=for-the-badge)](LICENSE)

<br />

<img src="assets/banner-readme.png" align="top" width="100%" alt="AB Wildcard: One prompt, a new variation on every run, and the parts still fit together.">
<img src="example_workflows/ab-wildcard-cover.gif" align="top" width="100%" alt="One AB Wildcard prompt over five seeds: hair colour and place change, and freckles or sea fog appear only when they fit">

---

Random prompts are easy. Random prompts that hold together are not: the hair colour picked in line one has to match line five, a LoRA should load only for the style that needs it, and a grid of 3 styles × 4 lights should cover every pairing once instead of hoping the dice do. AB Wildcard puts all of that into one text field, with autocomplete and live error marks, and hands plain text to any CLIP Text Encode.

[Install](#install) · [Example workflows](#example-workflows) · [Features](#features) · [Syntax](#syntax-reference) · [Contributing](#contributing)

</div>

---

## Why AB Wildcard

Most wildcard nodes pick a random line and stop. Once a prompt needs logic — the same character across a batch, a LoRA only for one style, every combination of a grid exactly once — you end up wiring extra nodes or writing a script. Here it stays in the prompt. The pack loads no models, makes no network calls and needs nothing but PyYAML.

## Features

| You want | You write |
|----------|-----------|
| A random line from a wildcard file | `__colors__`, `__2$$colors__` |
| Choices, weighted or several at once | `{5::red\|3::blue\|green}`, `{1-3$$a\|b\|c\|d}` |
| One pick, reused everywhere | `$hair = {red\|black}` … `$hair` |
| Text only when something holds | `[if $hair=red AND NOT dark : freckles]` |
| Every combination, in order | `{@a\|b} {@x\|y\|z}` with the seed on `increment` |
| A shuffled deck without repeats | `{!a\|b\|c\|d}` |
| Picks by tag from YAML cards | `<[mage AND fire]>`, or one card by name: `__Fire Mage__` |
| LoRAs that follow the prompt | `{<lora:anime:0.8>\|<lora:oil:0.7>}` + **AB LoRA Loader** |
| An LLM that rewrites only one part | `[gen spin: red silk dress]` + **AB LLM Prep / Apply** |
| Presets in every prompt | `$quality` from `globals.yaml` |

**In the editor:** [preview of the next 10 prompts](#preview) · [autocomplete](#finding-wildcards-autocomplete--dropdowns) for wildcards, tags, variables and LoRAs · [syntax highlighting with error marks](#syntax-highlighting-and-diagnostics) · [find and replace, and search inside your wildcard files](#find-and-replace).

**In the graph:** [save, load and filter wildcard files](#wildcard-files-and-text-tools) with node inputs and outputs, turn a long prompt into wildcard files, mix prompt pieces by chance, and [load one image per run from a folder](#images-from-a-folder) with the same seed logic.

---

## Install

**ComfyUI Manager:** search for **AB Wildcard**, install, restart ComfyUI.

**comfy-cli:**

```bash
comfy node install ab_wildcard
```

**Manually:**

```bash
cd ComfyUI/custom_nodes/
git clone https://github.com/a-und-b/ComfyUI_AB_Wildcard.git
pip install -r ComfyUI_AB_Wildcard/requirements.txt
```

Restart ComfyUI. The nodes appear under **AB/Text** (AB Wildcard and its file and text tools), **AB/LLM** (LLM Prep and Apply) and **AB/Loaders** (LoRA Loader); search for `AB` to see them all.

---

## Example workflows

The workflows are AB Wildcard nodes plus ComfyUI's core **Preview as Text** node, and need no models — except the two LLM workflows, which load a text encoder that can generate (see [LLM Edits](#llm-edits-on-marked-parts)), and the LoRA workflow. In ComfyUI they are also in the Templates dialog (Workflow → Browse Templates), under the pack's name.

**Basic** — [`ab-wildcard-random-choices.json`](example_workflows/ab-wildcard-random-choices.json): `{a|b}` choices.

![Basic example workflow](example_workflows/ab-wildcard-random-choices-preview.png)

**Features** — [`ab-wildcard-features.json`](example_workflows/ab-wildcard-features.json): a variable, a tag pick from a YAML card (`<[warrior]>`), a conditional on the variable, and two bundled wildcard files.

![Features example workflow](example_workflows/ab-wildcard-features-preview.png)

**Cascade** — [`ab-wildcard-cascade.json`](example_workflows/ab-wildcard-cascade.json): a variable set from a tag query and fed into a second query (`$shade = <[ $test and Shade]>`), using [`color-shades.yaml`](wildcards/examples/color-shades.yaml).

![Cascade example workflow](example_workflows/ab-wildcard-cascade-preview.png)

**Sequences** — [`ab-wildcard-sequences.json`](example_workflows/ab-wildcard-sequences.json): `{~…}` step, `{~2$$…}` groups, `{@…}` combinations, `{!…}` deck and `__@file__`, with the seed widget set to `increment` (see [Sequences](#sequences-step-through-options-in-order)).

![Sequences example workflow: six runs with the seed on increment](example_workflows/ab-wildcard-sequences.gif)

**Build a list** — [`ab-wildcard-list.json`](example_workflows/ab-wildcard-list.json): **AB Wildcard Save** adds a typed list to `my/colors` and shows the whole file; **AB Wildcard Load** reads `examples/colors` and **AB Text Lines** keeps the lines that start with `b` (see [Wildcard Files and Text Tools](#wildcard-files-and-text-tools)).

![Build a list example workflow: save a list, load a file and filter it](example_workflows/ab-wildcard-list-preview.png)

**Mix pieces** — [`ab-wildcard-mix.json`](example_workflows/ab-wildcard-mix.json): **AB Prompt Mix** always uses `a cat`, adds `__examples/colors__ fur` in half the runs and `in the rain` in 30 %; **AB Wildcard** resolves the result.

![Mix pieces example workflow: three prompt pieces with chances, resolved by AB Wildcard](example_workflows/ab-wildcard-mix-preview.png)

**Extract** — [`ab-wildcard-extract.json`](example_workflows/ab-wildcard-extract.json): **AB Wildcard Extract** turns two choices, a named variable and a list into four files in `wildcards/extracted/` and shows the shortened prompt (see [Wildcard Files and Text Tools](#wildcard-files-and-text-tools)).

![Extract example workflow: a prompt with choices and a list becomes four wildcard files](example_workflows/ab-wildcard-extract-preview.png)

**Images from a folder** — [`ab-image-from-folder.json`](example_workflows/ab-image-from-folder.json): **AB Image from Folder** loads the next image of `ComfyUI/input/ab_example_images` on every run and shows its name. Put a few images into that folder first, or type your own folder (see [Images from a Folder](#images-from-a-folder)).

![Image from folder example workflow: thumbnails of the folder, the loaded image and its file name](example_workflows/ab-image-from-folder-preview.png)

**Full demo** — [`ab-wildcard-all-nodes-tour.json`](example_workflows/ab-wildcard-all-nodes-tour.json): every node of the pack in five annotated groups: the prompt syntax, sequences, saving and loading wildcard files, all six **AB Text Lines** operations side by side, and two **AB Prompt Mix** nodes feeding AB Wildcard. Running it creates `ComfyUI/wildcards/demo/colors.txt`.

**LLM edits** — [`ab-llm-slots.json`](example_workflows/ab-llm-slots.json): AB Wildcard → **AB LLM Prep** → core **Generate Text** → **AB LLM Apply**. A random pick inside `[gen fit: …]` is adapted to the rest of the prompt, `[gen spin: …]` and `[gen expand: …]` are rewritten, everything else stays as typed.

**Wildcard entries from an LLM** — [`ab-llm-wildcard-entries.json`](example_workflows/ab-llm-wildcard-entries.json): **Generate Text** lists 20 professions, **AB Text Lines** strips the numbering (replace, regex `^\d+[.:)]\s*`), **AB Wildcard Save** adds them to `llm/professions`.

**LoRAs** — [`ab-lora-loader.json`](example_workflows/ab-lora-loader.json): AB Wildcard picks one of two style LoRAs and adds a third only when the prompt says `garden`; **AB LoRA Loader** loads them, outputs the prompt without tags and lists what it applied (see [LoRAs in the Prompt](#loras-in-the-prompt)). Choose your checkpoint and replace the LoRA names with your own: typing `<lora:` suggests them.

![LoRA example workflow: AB Wildcard into AB LoRA Loader, then CLIP Text Encode and KSampler](example_workflows/ab-lora-loader-preview.png)

1. Load a workflow file.
2. Edit the prompt text.
3. Queue it and read the expanded text in **Preview as Text**.

---

## Wiring

This node is **pure text processing** — it takes text input and outputs processed text.

| Output | Connect To |
|--------|-----------|
| `text` | CLIP Text Encode or any other text input |

With `<lora:…>` tags in the prompt, put **AB LoRA Loader** in between (see [LoRAs in the Prompt](#loras-in-the-prompt)).

---

## Wildcard Files and Text Tools

Five more nodes in **AB/Text** build and shape wildcard files inside a graph. They need a current ComfyUI (tested with 0.45.2) and show only the fields you need; rarely used ones sit under **Show advanced inputs**.

**AB Wildcard Save** saves lines as `ComfyUI/wildcards/<name>.txt` (subfolders allowed: `my/colors`). Type the list into `text` or connect one.

- `mode`: **add new lines** (only lines the file doesn't have yet), **add all lines**, or **replace file**.
- Outputs the whole file after saving: `text`, `lines` (a list: nodes after it run once per line) and `count`.
- The file works as `__my/colors__` right away, no **Refresh Wildcards** needed.
- Lines are trimmed and empty ones dropped. Names with `..`, absolute paths or a leading `~ @ !` are refused.
- ComfyUI skips a node whose inputs didn't change, so queuing the same text again doesn't add it twice.

**AB Wildcard Extract** turns a long prompt into wildcard files: every `{a|b|c}` choice and every list becomes a file in `ComfyUI/wildcards/<folder>/`, and the prompt comes back with `__folder/name__` in their place. To extract the prompt you typed into **AB Wildcard**, connect its **raw** output (the text exactly as typed) to Extract; its **text** output has the choices already resolved.

```text
in:   $color = {red|blue|green}                 out:  $color = __extracted/color__
      a $color car in {Paris|Tokyo|Berlin},           a $color car in __extracted/choice_1__,
      {~morning|noon|night}                           __~extracted/choice_2__

      Moods:                                          __extracted/moods__
      - calm
      - stormy
```

- **Names:** `$name = {…}` names the file after the variable; other choices become `choice_1`, `choice_2` … in prompt order, so the same prompt gives the same names. A list is a heading (`Moods:`, `# Moods`, `**Moods**`) with one item per line (`-`, `*`, `1.` or none); its file is named after the heading.
- **Sequences carry over:** `{~…}`, `{!…}`, `{@…}` and counts like `{2$$…}` become `__~…__`, `__!…__`, `__@…__`, `__2$$…__`. Nested choices move into the file line as they are.
- **Left in the prompt**, because a file line can't express them: weights `{5::a|b}`, chances `{50%a|b}`, custom separators `{2$$ and $$…}`, an empty option `{a|}`, an option with `#`, a single option. The console lists what stayed.
- `mode` is **replace file** by default: edit the prompt, queue again, and the files match it. Only files inside `folder` are written.
- Outputs: `text` (the new prompt), `files` (one `folder/name` per line), `count`.

**AB Wildcard Load** reads a `.txt` wildcard file chosen in `file`, with the same three outputs. Comments and empty lines are left out, as in `__name__`. New files appear in the list after reloading the browser page.

**AB Text Lines** does one job on a list of lines. Pick it in `operation`; only its fields show:

| operation | fields |
|-----------|--------|
| sort | `direction`: A → Z, Z → A, reverse order |
| filter | `keep lines that` contain, don't contain, start with, end with, are exactly, match regex · `this text` |
| replace | `find`, `replace with` · advanced: `use regex` (then `\1` inserts a group) |
| remove duplicates | advanced: `ignore case` |
| shuffle | `seed` |
| split and join | `split at`, `join with`: new line, comma, space or custom |

- Matching is plain text and ignores case, unless you choose regex.
- Lines are always trimmed and empty ones dropped. For several jobs, chain several nodes.
- By default the text is split at new lines and the output joined with new lines; change both under advanced.

**AB Prompt Mix** decides which prompt pieces get into a prompt. Type up to four pieces or connect them, then choose in `pick`:

- **each by chance**: every piece is used with its `chance %` (100 = always, 50 = half the runs, 0 = never), joined in slot order.
- **one by weight**: exactly one piece, chosen by the weights relative to each other.
- Same `seed`, same result. The mix has its own random generator, so it doesn't shift the picks of the AB Wildcard node. Pieces are joined with a comma; change it under advanced.

---

## Images from a Folder

**AB Image from Folder** (in **AB/Loaders**) loads one image per run from a folder. The seed picks the image, so nothing is stored between runs: with the seed on `increment` (the default) each queued run takes the next image, a restart continues where the seed is, and runs queued through the API behave the same.

```
AB Image from Folder ─image→ your workflow (img2img, upscale, IPAdapter …)
                     ─file_name→ save name or caption
```

- `folder`: a folder inside `ComfyUI/input` (`shoot_01`), or an absolute path on the machine ComfyUI runs on. The images have to be there; on a remote ComfyUI, copy them over first.
- Absolute paths work inside `ComfyUI/input` and `ComfyUI/output`. Any other folder has to be listed under `ab_image_folders` in ComfyUI's `extra_model_paths.yaml`, one per line; then restart ComfyUI:

  ```yaml
  my_images:
      ab_image_folders: |
          /Volumes/shoots
          /Users/me/Pictures/refs
  ```

  Write full paths, `~` does not work there. The file is in the ComfyUI folder (copy `extra_model_paths.yaml.example` if there is none); ComfyUI Desktop has its own, `extra_models_config.yaml`. Up to 1.14.0 this was the environment variable `AB_IMAGE_FOLDERS`, which is no longer read. The node's thumbnails are served over ComfyUI's web server, so without this limit a ComfyUI started with `--listen` would show any folder to anyone on the network.
- `pick`:
  - **in order** — file 1, 2, 3 … and back to 1. To run a whole folder, set Batch count to the node's `count`.
  - **shuffled, no repeats** — every image once per round, in a shuffled order (like `{!…}`).
  - **random** — any image each run, repeats possible.
  - **selected** — the file named in `file`. A click on a thumbnail sets both.
- The node shows the folder's images as thumbnails. The selected file, or the one the last run used, is marked.
- Under **Show advanced inputs**: `every` (next image only after N runs), `match` (file patterns, default `*.png;*.jpg;*.jpeg;*.webp`) and `sort` (by name, `img2` before `img10`, or by date).
- Outputs: `image`, `mask` (from the alpha channel), `file_name` (without extension), `file_path`, `index` (0-based), `count`.
- An added or changed image in the folder makes the node run again; an empty folder stops with the path and pattern in the message.

**Every image × every prompt variant.** Link the seed of AB Image from Folder and AB Wildcard to one primitive on `increment`. With 5 images and `{@watercolor|ink|oil}` in the prompt, set `every` to 3 and queue 15 runs: each image gets each style exactly once.

---

## LLM Edits on Marked Parts

Two nodes in **AB/LLM** let an LLM rewrite parts of a prompt while the rest stays exactly as typed: **AB LLM Prep** turns the marked parts into one request, ComfyUI's core **Generate Text** node answers it, **AB LLM Apply** puts the answers back. The text outside the markers is copied by code and never passes through the LLM. The pack itself still makes no network calls: the LLM is whatever node sits between Prep and Apply.

```
AB Wildcard → AB LLM Prep ─system_prompt, prompt→ Generate Text ─generated_text→ AB LLM Apply → CLIP Text Encode
                   └──────────────────────── plan ───────────────────────────────────┘
```

| Marker | What the LLM does |
|--------|-------------------|
| `[gen: a profession fitting the character]` | writes what it asks for |
| `[gen spin: red silk dress]` | same meaning, other words |
| `[gen expand: castle]` | more detail |
| `[gen short: …]` | shorter, keeps the core |
| `[gen fit: {viking\|pirate}]` | adapts it to the rest of the prompt, keeps its core |
| `[gen do (a 1920s version): astronaut]` | follows your own instruction |

**Hints.** Any part takes a hint in brackets before the colon: `[gen expand (focus on light and weather): castle]`, `[gen spin (more gothic): red silk dress]`. No `:` inside the hint.

**Directions for every part.** These markers are not rewritten themselves; every part follows them, and they are removed from the finished prompt:

| Marker | Guides every part toward |
|--------|--------------------------|
| `[gen theme: dark fairy tale, muted colors]` | a theme or style |
| `[gen angle: low angle, 24mm lens]` | a camera position: parts are written as seen from there, and the camera text is added to the end of the finished prompt as it is |
| `[gen avoid: modern objects]` | leaving things out |

Pick them with wildcards like anything else: `$cam = {low angle|bird's eye view}`, then `[gen angle: $cam]`.

**Weights and LoRA tags.** The LLM never sees them, so it can't lose them:

| You write | The LLM gets | Result |
|-----------|--------------|--------|
| `([gen spin: red silk dress]:1.3)` | `red silk dress` | `(crimson satin gown:1.3)` — the weight is outside the marker, Apply never touches it |
| `[gen spin: (red silk dress:1.3)]` | `red silk dress` | `(crimson satin gown:1.3)` — a weight on the whole part wraps the answer again |
| `[gen expand: castle, <lora:detail:0.6>]` | `castle` | `towering stone castle … <lora:detail:0.6>` — tags go back behind the answer |
| `[gen expand: (gold:1.2) crown]` | `gold crown` | `ornate gold crown with rubies` — a weight on part of the text can't follow a rewrite: it is dropped, and the report says so |

So weight a whole part, or put the weight around the marker. When a part keeps its original text (fallback), everything stays exactly as you wrote it.

Wildcards inside a marker resolve first, so `[gen fit: {viking|pirate}]` arrives as `[gen fit: viking]`: `fit` smooths a random pick without touching anything else. `#` and `//` inside a marker are removed as comments, like everywhere in AB Wildcard.

**AB LLM Prep**

- `scope`: what the LLM reads besides the parts — **full** the whole prompt, **input** only the text wired into `context`, **none** just the parts. `fit` needs full or input.
- `default operation`: for a text without markers, run this on the whole text (**none** · spin · expand · short · fit). So "shorten the whole prompt" needs no marker.
- Outputs `system_prompt` and `prompt` for Generate Text, and `plan` for Apply. `plan` has its own type, so it can't land in a text input by mistake.

**AB LLM Apply** takes `plan` and `generated_text`, and outputs `text` and a `report` with one line per part: the new text, or why it kept the original. A part keeps its original text when the answer has no line for it, the line is empty, or a `short` answer is longer than the original.

**No parts, still a tiny run.** Without markers and with default operation none, Prep sends Generate Text a trivial request ("Reply with OK."), and Apply passes the text through unchanged. Blocking the run instead would block the image too. It costs a few tokens on an encoder that is loaded anyway.

**Which encoder.** Generate Text runs on the text encoder you already load for the image model, through a **Load CLIP** node. Not every encoder file can generate text — some ship without the language-model head and fail inside Generate Text before Apply runs. Tested with ComfyUI 0.46.2:

| Encoder file (CLIP type) | Result |
|---|---|
| `qwen3.5_9b_int8_convrot` (qwen_image) | follows every operation well — the best choice for spin, expand and fit |
| `qwen_3_4b` (lumina2) | works and is fast; spin and expand fine, `fit` and `[gen: …]` weaker |
| `qwen_3_8b_fp8mixed` (flux2) | can't generate (`'NoneType' object has no attribute 'device'`) |

The CLIP type only matters for loading; the same weights give the same text. Keep **thinking** off; `max_length` 512 is enough for a handful of parts.

**Building workflows with an LLM agent** (e.g. through a ComfyUI MCP server)? [`docs/llm-agents.md`](docs/llm-agents.md) has every node's API names, the syntax, discovery endpoints and ready-to-queue recipes.

**One node instead of three.** The subgraph blueprint **AB LLM Edit** (node library → subgraphs) bundles Prep, Generate Text and Apply: connect `text` and your `clip`, read `text` and `report`.

---

## LoRAs in the Prompt

Write LoRAs into the prompt like in A1111/Forge. **AB LoRA Loader** (in **AB/Loaders**) loads them onto the model and CLIP and passes on the prompt without the tags.

```
Load Checkpoint ─model, clip─→ AB LoRA Loader ─model─→ KSampler
AB Wildcard ─text──────────→       │        ─clip, text─→ CLIP Text Encode
```

| Tag | Strength |
|-----|----------|
| `<lora:name>` | 1 for model and CLIP |
| `<lora:name:0.8>` | 0.8 for model and CLIP |
| `<lora:name:0.8:0.5>` | model 0.8, CLIP 0.5 |

Because AB Wildcard leaves the tags alone, everything else in the syntax works with them:

```text
{<lora:anime:0.8>|<lora:oil_paint:0.7>}            one of two styles
cyberpunk city [if cyberpunk : <lora:neon:0.6>]    LoRA only when the word is in the prompt
$style = <lora:watercolor:0.9>                     in a variable
```

A YAML card can bring its LoRA along: `Prefix: ["<lora:iron_knight:0.8>"]`, then `__Iron Knight__` or `<[knight]>` loads it with the card. Every card whose text ends up in the prompt brings its LoRA, once; a card in an `[if]` branch or option that was not taken doesn't.

**Typing** — `<lora:` opens the autocomplete with the files in `ComfyUI/models/loras` (subfolders and `extra_model_paths.yaml` included). Accepting writes `<lora:name:1>` and selects the `1`, so you type the strength right away. The node's **LoRAs** dropdown inserts the same. An unknown name gets an amber underline.

**Names** — the file name without extension, any case. The folder is only needed when the same name exists in several folders (`sdxl/detail`); the extension only when one folder holds `name.safetensors` and `name.pt`. Autocomplete writes the short form whenever it is unique.

**AB LoRA Loader**

- Inputs: `model`, `clip` (optional: without it the LoRAs change only the model, e.g. for video models), `text`.
- Outputs: `model`, `clip`, `text` without the tags, and `loras`: each applied LoRA with its strengths, one per line.
- The same LoRA twice adds up its strengths. Strength 0 skips it; negative values work.
- Under **Show advanced inputs**: **if a LoRA is missing** — *stop with error* (default: the run stops and names the LoRA, with close names as suggestions) or *skip it* (the tag goes, the run goes on, the console warns).
- Only lines that held a tag are tidied (no `, ,` left); every other line stays exactly as it was.
- `<lyco:…>` from older A1111 prompts is read as `<lora:…>`. A `#` inside a tag is part of the name, not a comment.

Not supported: block weights and A1111's named arguments (`<lora:x:unet=0.5>`), trigger words from the LoRA's metadata.

---

## Finding Wildcards (Autocomplete & Dropdowns)

Two ways to insert tokens without memorizing names:

![Autocomplete popup suggesting the variables creature and color after typing $c](example_workflows/ab-wildcard-autocomplete-preview.png)

- **Autocomplete** — type `__` (or `<` directly followed by a letter, e.g. `<co`) for
  wildcards/card titles, `<[` for tags, `$` for variables (`globals.yaml` names plus every
  `$name = …` in the field, wherever it is defined) and `$name.c` (first letter after the dot) for the modifiers
  `clean`, `upper`, `lower`, `title`, and `<lora:` for LoRA files.
  It also works behind a mode or count (`__~co`, `__2$$co`, `<#7$$co`) and for every tag of a query (`<[mage AND fi`).
  Navigate with arrow keys, accept with **Tab/Enter or mouse click**, close with **Esc**. One Cmd/Ctrl+Z takes a completion back.
  Inside an existing token only the name is replaced. Ctrl/Cmd+Enter still queues the workflow while the list is open.
- **Dropdowns** — the node's **Wildcards**, **Tags** and **LoRAs** combos insert the
  matching token (`__name__` / `<[tag]>` / `<lora:name:1>`) at the cursor, or at the end if you haven't clicked into the field yet.

Works in both the classic and **Nodes 2.0 (Vue)** renderer. Use **Refresh
Wildcards** after adding files.

---

## Preview

**Preview 10 prompts** on the node shows what the next 10 runs would give, without generating anything.

![AB Wildcard with the preview panel: the last run on top, then the prompts of seeds 12 to 17, seed 13 marked as next run](example_workflows/ab-wildcard-preview-panel.png)

- The list follows the seed and its *control after generate*: with `increment` the next seeds, with `randomize` the current seed plus nine random ones, with `fixed` the current seed and the ones after it. **next run** marks the prompt the next run gives.
- It updates while you type. "7 of 10 different" tells you how much a prompt varies. **10 more** adds the following seeds.
- **Use seed** sets the seed to that prompt, **Copy** copies the text.
- **Last run**, on top, is the prompt the last run in this browser tab used.
- A seed linked from a primitive node works too. If the text itself comes from another node, there is nothing to preview before the run.

---

## Syntax Highlighting and Diagnostics

The text field colours the syntax as you type and marks mistakes.

![Highlighted prompt with an underlined unknown wildcard and an unclosed brace](example_workflows/ab-wildcard-highlighting-preview.png)

- **Colours** — comments, variables (as green chips), LoRA tags (as orange chips), wildcards, tag queries, choices, sequences (`~ @ !`), counts and weights, `[if …]`, `[clean:]` and `[gen …]` markers.
- **Red wavy underline** — an error: an unclosed `{`, `[if`, `<[`, `[clean:`, `[shuffle:` or `[gen`, an unmatched `}`, or `[if` without `:`.
- **Amber wavy underline** — a warning: a wildcard, tag or LoRA the server does not know (or a LoRA name found in several folders), `$name` never assigned, a count larger than the option list (`{3$$a|b}`), an empty `{}`, options that all have weight 0, a weight in a sequence (`{~3::a|b}`), two identical `{!…}` blocks (they draw the same option), `{@…}` inside `{@…}` (not counted evenly), an unknown `[gen …]` operation such as `[gen spinn: …]`, or `[gen do: …]` without an instruction (AB LLM Prep would stop the run on either).
- **Blue dotted underline** — a hint: a `//` or `#` inside a block or URL starts a comment.
- A strip at the bottom of the field gives the counts and the message at the caret.

Good to know:

- Your text is never changed; the colours are a layer behind the field.
- `$name` is only reported as unassigned in prompts without wildcards, cards or tag queries, because CSV columns and cards can set variables the field cannot see. Variables from `globals.yaml` count as assigned.
- **Refresh Wildcards** re-checks the names after you add files.

---

## Find and Replace

Click into the text field and press **Cmd/Ctrl+F**. A small bar opens on the field:

![Find bar searching for color: four matches marked, the second one highlighted](example_workflows/ab-wildcard-find-preview.png)

- Type to mark every match (case-insensitive, plain text — no regex); the current one is stronger, with a count like `2 / 5`.
- **Enter** / **Shift+Enter** jump to the next / previous match and scroll it into view.
- **Replace** swaps the current match, **All** swaps every match. One **Cmd/Ctrl+Z** in the field undoes the last replace.
- **Esc** closes the bar and puts the caret back in the field. Cmd/Ctrl+F outside the field is unchanged.

### Search wildcards by content

Switch the bar from **Text** to **Wildcards** to search your wildcard files and cards instead of the text field:

![Find bar in Wildcards mode: searching emerald lists the file examples/colors and the card Shades Of Green](example_workflows/ab-wildcard-search-preview.png)

- Type at least two characters, e.g. `emerald`. One row per insertable token appears: the name (cards in colour), the first matching line as a preview, and `+n` for further matching lines.
- Files match on their name and every line (csv: every cell); cards on title, prompts, description and tags. Case-insensitive, plain text; name matches are listed first, at most 50 rows.
- **Arrow Up/Down** and **Enter**, or a click, insert `__token__` at the caret and close the bar. One **Cmd/Ctrl+Z** removes it again.
- Edited files are searched right away. The bar reopens in the mode you last used.

---

## Syntax Reference

### Wildcards

```text
__colors__              Pick random line from wildcards/colors.txt
__folder/file__         Supports subdirectories
__2$$colors__           Pick 2 random entries
__1-3$$colors__         Pick 1 to 3 random entries
<colors>                Same as __colors__
<#7$$colors>            Same pick everywhere that uses #7 (repeat it to reuse the entry)
```

### Random Choices

```text
{red|blue|green}        Pick one randomly
{2$$a|b|c|d}            Pick exactly 2
{1-3$$a|b|c|d}          Pick 1 to 3
{2$$ and $$a|b|c|d}     Pick 2, joined with " and " instead of ", "
{~a|b|c}                Sequential, see "Sequences" below
{50%yes|no}             50% chance for "yes", else "no"
{5::red|3::blue|green}  Weighted choice (red=5, blue=3, green=1; 0 = never)
{2$$5::red|blue|green}  Pick 2, red more likely
{a|{b|{c|d}}}           Nested choices (unlimited depth)
{50%{a|b}|}             Maybe a piece: half the runs one of a, b, else nothing
```

The chance can come from a variable: `$p = {65%|35%}`, then `{$p{1$$__hat__|__scarf__},|}`. Commas left over by empty pieces are tidied up. A chance that depends on another variable has no short form (`{a:0%|b:75%}` is not syntax, it stays as text); use `[if $mode=b : {75%…|}]`.

### Sequences (step through options in order)

These don't pick at random: they step through the options. Set the node's
**seed widget to `increment`** and every queued run takes the next step. The
step is worked out from the seed alone, so the same seed always gives the
same prompt, and other random `{a|b}` blocks are not affected.

```text
{~a|b|c}                Step: a, b, c, a, … (option = seed mod count)
{~2$$a|b|c|d}           Step in groups: "a, b", then "c, d", then "a, b" …
{~2$$ and $$a|b|c|d}    Same, joined with " and "
{@a|b} {@x|y|z}         Combinations: every @ block counts like an odometer
                        (the first one turns fastest). 2×3 = 6 runs give
                        every pairing exactly once: a x, b x, a y, b y, a z, b z
{!a|b|c|d}              Deck: shuffled order, but every option comes up once
                        before any repeats (new shuffle each round)
{@2$$a|b|c}             Groups work with @ and ! too: a window of 2 that moves
                        with the counter (@), or 2 from the shuffled rounds (!)
__~colors__             Step through the lines of a wildcard file
__~2$$colors__          Lines of a file, two at a time
__@colors__             File joins the @ combinations
__!colors__             File lines as a shuffled deck
```

Good to know:

- Weights mean nothing in a sequence: `{~3::a|b}` steps through `a` and `b`.
- Two identical `{!…}` blocks in one prompt draw the same option. Make the
  options differ, or use one block and a variable.
- `{@…}` blocks inside each other are not counted evenly; keep them side by side.
- `{~1-2$$…}` with a range picks the group size at random per run.
- A wildcard file name must not start with `~`, `@` or `!`.

Tip: to render an entire grid (e.g. 3 styles × 4 lights), use `@` blocks,
start the seed at 0 and queue 12 runs ("Batch count" 12, seed `increment`).

### Variables

```text
$color = {red|blue}     Define variable
$color                  Use variable (outputs "red" or "blue")
$color.clean            Replace _ and - with spaces
$color.upper            UPPERCASE
$color.lower            lowercase
$color.title            Title Case
```

Names can hold any letters, digits and `_`: `$größe` works.

### Conditional Logic

```text
[if red : fire theme | water theme]           If "red" in prompt
[if $var=fire : hot | cold]                   Variable equality
[if $var!=fire : cold]                        Not equal
[if A AND B : both | not both]                AND logic
[if A OR B : either | neither]                OR logic
[if NOT dark : bright scene]                  NOT logic
[if (A OR B) AND NOT C : complex logic]       Grouping
```

- A word is found as a whole word, in any case: `red` is not in "covered", but it is in `red_hair`.
- It is searched in the prompt outside the `[if …]` blocks still open. Blocks resolve from left to right, so a later one sees the text an earlier one left.
- A branch may hold choices, `[gen …]` markers and further `[if …]` blocks. An `[if … | …]` also works as an option of a `{…}` choice.

### Tag Aggregation (YAML Cards)

```yaml
# In wildcards/chars.yaml
Fire Mage:
  Prompts:
    - "robed wizard, fire magic, flames"
  Tags:
    - mage
    - fire
```

```text
__Fire Mage__           Pick a prompt from the "Fire Mage" card by name
<[mage]>                Pick any entry tagged "mage"
<[mage AND fire]>       Pick entry with both tags
<[fire OR ice]>         Pick entry with either tag
```

### Utility Functions

```text
[shuffle: a, b, c, d]         Randomize order
[clean: text, , with, ,gaps]  Remove double commas/spaces
```

A `[clean: …]` ends at the first `]`, so it can't hold a `[gen …]` marker or another `[…]`. It is rarely needed: the finished prompt is tidied anyway (spaces, a doubled comma, a comma at either end).

New lines in the prompt become spaces, not commas: end a line with `,` when the next line should be a separate phrase.

### Comments

```text
// This line is ignored
# This is also a comment
text here  // inline comment
```

---

## Wildcards Folder Structure

Put your own files into `ComfyUI/wildcards/` (or `ComfyUI/models/wildcards/`), not into the pack's folder: an update may replace that one. When two folders hold the same file, card or global, `ComfyUI/wildcards/` wins, then folders from `extra_model_paths.yaml` or other packs, then `ComfyUI/models/wildcards/`, then the examples that come with the pack.

```
wildcards/
├── globals.yaml          # Auto-loaded variables
├── colors.txt            # Simple text list
├── styles.txt
├── examples/
│   ├── color-shades.yaml # Cards for the cascade example
│   ├── characters.yaml   # YAML cards with Tags
│   └── environments.yaml
└── PROMPT_TEMPLATES.txt  # Example prompts
```

### Text Files (.txt)

One entry per line:

```text
red
blue
green
```

Save files as UTF-8. Older Windows files (ANSI) are read too, with a note in the console.

### Tables (.csv)

`__people__` picks one row and sets one variable per column. With the columns `name` and `hair color`, use `$name` and `$hair_color` in the prompt. Letters like `ö` stay: `Größe` becomes `$Größe`.

### YAML Cards (.yaml, .yml)

```yaml
Card Name:
  Description:
    - Optional description
  Prompts:
    - "prompt text 1"
    - "prompt text 2"
  Tags:
    - tag1
    - tag2
  Prefix:
    - "prepended to prompt"
  Suffix:
    - "appended to prompt"
```

Prefix and Suffix can hold syntax too: `"{oil|ink} painting"`, `"__examples/lighting__"`, `"$style"`, `"[if night: moonlight]"` (looks at the whole prompt). They are filled in after the prompt.

### Global Variables (globals.yaml)

```yaml
quality: masterpiece, best quality
style: cinematic lighting
```

These are available as `$quality`, `$style` in all prompts.

---

## Example Prompt

```text
// Variables for consistency
$creature = {dragon|phoenix|griffin}
$color = {red|blue|gold}

// Main prompt
__examples/quality__,
a majestic $creature with $color scales,
[if $color=red : fire breathing, flames | [if $color=blue : ice breath, frost | lightning crackling]],
__examples/lighting__,
{epic|dramatic|cinematic} composition

// Use character cards
<[warrior]> battling the $creature
```

---

## Tips

1. **Batch Generation** — Use ComfyUI's "Queue Batch" (not Latent batch size) for variations
2. **Hot Reload** — A wildcard file you edit is picked up on the next run, and the node runs again when one changed, even with the same text and seed. The "Refresh Wildcards" button (or reloading the page) updates autocomplete and the error marks in the editor.
3. **Autocomplete** — Type `__` or `<name` (wildcards/cards), `<[` (tags), `$` (variables) or `$name.x` (modifiers); accept with Tab/Enter or click
4. **Find and replace** — Cmd/Ctrl+F in the text field; switch to Wildcards to search file and card contents
5. **Grow a list** — LLM or list node → **AB Wildcard Save** (add new lines) builds a wildcard file over many runs
6. **Debug** — Check the console for processing errors

---

## Development

```bash
pip install -r requirements-dev.txt   # pytest (runtime needs only pyyaml)
pytest
node tests/syntax.test.mjs            # tokenizer and diagnostics (plain node, no install)
```

**LLM edits on a live ComfyUI.** `scripts/llm_eval.py` queues a set of `[gen …]` prompts (baseline, theme, angle, avoid, hints, do, weights …) once per seed through `/prompt` and writes a Markdown report with each part's old and new text and flags such as `fallback`, `bleed` (theme words leaking in) or `weights` (lost `(word:1.2)`). Standard library only:

```bash
python scripts/llm_eval.py --server http://127.0.0.1:8188 --seeds 1-3 --show-prompt
python scripts/llm_eval.py --only theme,angle --clip qwen_3_4b.safetensors --clip-type lumina2
python scripts/llm_eval.py --local-prep --server http://my-gpu-box:8188   # prompts from this checkout, no restart
```

`--local-prep` runs Prep and Apply from your checkout and sends only the finished prompt to the server's Generate Text, so a change to the prompt texts in `ops.py` is tested without deploying it (needs `pyyaml`).

---

## Contributing

Bug reports, wildcard ideas and pull requests are welcome. Open an [issue](https://github.com/a-und-b/ComfyUI_AB_Wildcard/issues) first for larger changes, so we can agree on the syntax before you build it. [`CONTRIBUTING.md`](CONTRIBUTING.md) has the three steps; the tests are under [Development](#development).

---

## License

[MIT](LICENSE)

---

## Credits

AB Wildcard started as a fork of [UmiAI](https://github.com/Tinuva88/Comfy-UmiAI) and has been rebuilt since.

- **Dropped from the original:** the built-in LLM and API calls, resolution control, negative prompt handling, and LoRA handling inside the wildcard node.
- **Added:** weighted and nested choices, custom separators, sequences, autocomplete, syntax highlighting, find and search, wildcard file nodes and text tools, extracting a prompt into wildcard files, images from a folder.
- **Back as separate nodes:** LLM edits run through ComfyUI's own Generate Text node, so the pack still makes no network calls. LoRAs load through **AB LoRA Loader**.

Many thanks to the UmiAI developers for the wildcard engine this grew from.

---

<div align="center">

Built by [Holger Will](https://github.com/a-und-b) at [anders & besser](https://andersundbesser.de)

<br />

[![Star this repo](https://img.shields.io/github/stars/a-und-b/ComfyUI_AB_Wildcard?style=for-the-badge&logo=github&label=Star&color=yellow)](https://github.com/a-und-b/ComfyUI_AB_Wildcard/stargazers)

</div>
