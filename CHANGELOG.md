# Changelog

## 1.16.2

- New banner and icon in the ComfyUI Manager, the Registry and the README. The nodes are unchanged.

## 1.16.1

- **Preview 10 prompts** is always the last button on the node. Depending on which script the browser loaded first, it sat above **Refresh Wildcards**.
- The example workflows Cascade, Sequences, Mix pieces and LLM edits have room for the new button; text was cut off or nodes overlapped.

## 1.16.0

- **Cards:** choices, wildcards, variables and `[if …]` in `Prefix` and `Suffix` are resolved now. They went into the prompt as typed before. The rest of the prompt keeps its result per seed.
- **`<` as text:** in `I <3 you, __color__` the wildcard after the `<` was not resolved. A `<` now opens a token only if its `>` comes before the next `<` or `__`, so the mixed form `<name__` is text now. `1 < 2 * 3 > 4` no longer disappears: a `<…>` pattern that fits no file stays as typed.
- **Variable names** can hold any letter: `$größe = {klein|groß}`. The same goes for `globals.yaml` and CSV columns; a column `Größe` used to be `$Gr_e`, and that name still works.

## 1.15.0

- **Preview.** The new button **Preview 10 prompts** on AB Wildcard shows what the next 10 runs would give, without generating anything. It updates while you type, marks the prompt of the next run, and **Use seed** picks one. The prompt of the last run is on top.
- `POST /ab_wildcard/preview` does the same for scripts.
- Each run has its own random generator, so previews and other nodes can't influence a running prompt. Same text and seed give the same prompt as in 1.14.

## 1.14.1

- **AB Image from Folder:** folders outside `ComfyUI/input` and `ComfyUI/output` are now listed under `ab_image_folders` in ComfyUI's `extra_model_paths.yaml`. The environment variable `AB_IMAGE_FOLDERS` is no longer read; if you set it, move its folders there (see [Images from a Folder](README.md#images-from-a-folder)). The Comfy Registry scanner flagged 1.13.0 for reading an environment variable.

## 1.14.0

Bug fixes and a better autocomplete for AB Wildcard. **Some saved prompts give a different result for the same seed**, because these picks were wrong or not reproducible before:

- **Folder order.** The order of the wildcard folders was random per ComfyUI start, so the same seed could give another prompt after a restart (`__*__`, `<[tag]>`, a file or global that exists in several folders). It is fixed now, and your own files win over the pack's examples.
- **`[if word : …]`** finds whole words only (`red` no longer matches "covered") and no longer finds its word inside other `[if …]` blocks.
- **`{!…}` with a choice or wildcard inside** repeated options within a round. Decks without one keep their order.
- **Cards** (`Prefix`, `Suffix`): with several `<[tag]>` picks only the last card's were used; now every card in the prompt brings its own, once. A card in an `[if]` branch or option that was not taken brings nothing.

### Fixed

- `$a = $b` works in `[if $a=…]` and with `$a.upper`, in either order. An empty `$a =` no longer swallows the next line.
- `{2$$red|blue}` and `__2$$colors__` broke when a variable `$red` or `$colors` existed.
- `[gen …]` markers inside an `[if … | …]`, and an `[if … | …]` as an option in `{…}`, no longer fall apart.
- `{2$$3::a|b}` wrote `3::a` into the prompt; weights now work with a count.
- Searching wildcards read a YAML file again for every key: a file with 400 keys took over a minute and blocked ComfyUI. It takes well under a second now, outside the server's main loop.
- A card edited between loading the page and the first run was not picked up.
- No more crashes on `{0::a|0::b}`, `{well-known$$a|b}`, `<#7>`, uneven CSV rows, or files that are not UTF-8.
- One card with a number as tag or empty `Tags:` hid the cards after it. Field names work in any case (`prompts:`), and a single text works in place of a list.
- Several leftover commas in a row are tidied up.

### Autocomplete

- The list opens at the token you type instead of the middle of the field, and stays inside the window.
- Ctrl/Cmd+Enter queues the workflow and Shift+Enter makes a new line while the list is open. Enter behind a name that is already complete is a new line too.
- Cmd/Ctrl+Z takes a completion back.
- Completing inside an existing token replaces the name instead of doubling the end (`__colors____`, `<[mage]>]>`). The strength of an existing LoRA tag stays.
- Suggestions also appear after `__~`, `__2$$` and `<#7$$`, for every tag of a `<[a AND b]>` query, and for names with umlauts.
- A resting mouse pointer no longer changes the selected suggestion.
- The Wildcards, Tags and LoRAs dropdowns insert at the cursor instead of the end.
- The guide in the node's right-click menu covers sequences, conditions and `[gen …]`.

### New

- `[if $a!=b : …]`.
- `.yml` files, next to `.yaml`.
- CSV titles with spaces: `hair color` becomes `$hair_color`.
- Editor warnings for options that all have weight 0 and for weights in a sequence.
