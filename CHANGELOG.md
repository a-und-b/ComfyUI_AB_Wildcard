# Changelog

## 1.14.0

A bug-fix release for AB Wildcard. **Some saved prompts give a different result for the same seed**, because these picks were wrong or not reproducible before:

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

### New

- `[if $a!=b : …]`.
- `.yml` files, next to `.yaml`.
- CSV titles with spaces: `hair color` becomes `$hair_color`.
- Editor warnings for options that all have weight 0 and for weights in a sequence.
