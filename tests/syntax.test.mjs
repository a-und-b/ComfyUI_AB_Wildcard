// Run: node tests/syntax.test.mjs   (plain assert, no framework)
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { tokenize, completionContext, completionEdit, insertionText, nextSeeds, variableNames, findMatches, replaceAll,
  parseLoraSpec, loraMatches, loraInsertNames } from "../js/ab_syntax.js";

const toks = (t) => tokenize(t).tokens.map((k) => `${k.type}:${t.slice(k.start, k.end)}`);
const errs = (t) => tokenize(t).diagnostics.filter((d) => d.severity === "error").map((d) => `${d.message}@${d.start}`);
const diags = (t, known) => tokenize(t, known).diagnostics.map((d) => `${d.severity}:${d.message}`);

// --- valid constructs ---
assert.deepEqual(toks("$c = <[color]>"), ["varDef:$c", "assign:=", "tagDelim:<", "tagDelim:[", "tagDelim:]", "tagDelim:>"]);
assert.deepEqual(toks("a $c.upper b"), ["variable:$c.upper"]);
assert.deepEqual(toks("I <3 you, __c__ <c>"), ["wildcard:__c__", "angle:<c>"], "< as text");
assert.deepEqual(toks("I <3 you <c>"), ["angle:<c>"]);
assert.deepEqual(errs("<[a"), ["Unclosed <[ … ]>@0"]);
assert.deepEqual(toks("$größe = a\n$größe.upper"), ["varDef:$größe", "assign:=", "variable:$größe.upper"]);
assert.deepEqual(toks("$c = a\n$c的 $d的"), ["varDef:$c", "assign:=", "variable:$c", "variable:$d的"], "no space behind a name");
assert.deepEqual(diags("$größe"), ["warning:$größe is never assigned"]);
assert.equal(completionContext("$grö").query, "grö");
assert.equal(completionContext("$größe.u").kind, "modifier");
assert.equal(completionContext("$5"), null);
assert.deepEqual(variableNames("$größe = a"), ["größe"]);
assert.deepEqual(toks("__a/b__ __2$$x__"), ["wildcard:__a/b__", "wildcard:__2$$x__"]);
assert.deepEqual(toks("__~f__ __!2$$f__"), ["wildcardSeq:__~f__", "wildcardSeq:__!2$$f__"]);
assert.deepEqual(toks("{a|b}"), ["brace:{", "pipe:|", "brace:}"]);
assert.deepEqual(toks("{!a|b}"), ["brace:{", "seqMode:!", "pipe:|", "brace:}"]);
assert.deepEqual(toks("{@2$$a|b|c}"), ["brace:{", "seqMode:@", "count:2$$", "pipe:|", "pipe:|", "brace:}"]);
assert.deepEqual(toks("{1-2$$ and $$a|b}"), ["brace:{", "count:1-2$$ and $$", "pipe:|", "brace:}"]);
assert.deepEqual(toks("{5::a|b}"), ["brace:{", "weight:5::", "pipe:|", "brace:}"]);
assert.deepEqual(toks("{30%a|b}"), ["brace:{", "prob:30%", "pipe:|", "brace:}"]);
assert.deepEqual(toks("{a|{b|c}}"), ["brace:{", "pipe:|", "brace:{", "pipe:|", "brace:}", "brace:}"]);
assert.deepEqual(toks("[if $a AND b: x | y]"), ["ifKw:[if", "variable:$a", "ifSep::", "pipe:|", "ifKw:]"]);
assert.deepEqual(toks("[clean: a, ,b]"), ["fn:[clean:", "fn:]"]);
assert.deepEqual(toks("[gen: a job] [GEN spin : red]"), ["fn:[gen:", "fn:]", "fn:[GEN spin :", "fn:]"]);
assert.deepEqual(toks("[gen fit: {a|b} $x]"), ["fn:[gen fit:", "brace:{", "pipe:|", "brace:}", "variable:$x", "fn:]"]);
assert.deepEqual(toks("[generic] [gen x]"), [], "no colon, not a marker");
assert.deepEqual(toks("[gen spin (more gothic): red] [gen theme: noir]"), ["fn:[gen spin (more gothic):", "fn:]", "fn:[gen theme:", "fn:]"]);
assert.deepEqual(toks("[gen short: (gold:1.2) crown]"), ["fn:[gen short:", "fn:]"], "a weight after the colon is content");
assert.deepEqual(toks("<[a AND (b OR --c)]>"),
  ["tagDelim:<", "tagDelim:[", "tagOp:AND", "tagOp:(", "tagOp:OR", "tagOp:--", "tagOp:)", "tagDelim:]", "tagDelim:>"]);
assert.deepEqual(toks("<lora:x:0.8> a < b > c"), ["lora:<lora:x:0.8>"]);
assert.deepEqual(toks("{2$$a|b}"), ["brace:{", "count:2$$", "pipe:|", "brace:}"]);

// --- comments (engine cuts at first // or #, __# and <# protected) ---
assert.deepEqual(toks("a # c {x"), ["comment:# c {x"]);
assert.deepEqual(toks("a // c"), ["comment:// c"]);
assert.deepEqual(toks("__#7$$n__ # x"), ["wildcard:__#7$$n__", "comment:# x"]);
assert.deepEqual(errs("a # {unclosed"), []);

// --- broken input ---
assert.deepEqual(errs("{!a|b"), ["Unclosed {@0"]);
assert.deepEqual(errs("a}"), ["Unmatched }@1"]);
assert.deepEqual(errs("[if $a x]"), ["[if needs a ':' after the condition@0"]);
assert.deepEqual(errs("[if $a: x"), ["Unclosed [if@0"]);
assert.deepEqual(errs("[clean: a"), ["Unclosed [clean: / [shuffle:@0"]);
assert.deepEqual(errs("x [gen spin: a"), ["Unclosed [gen@2"]);
assert.deepEqual(diags("[gen spinn: a] [gen expand: b]"), ['warning:Unknown [gen …] operation "spinn": use fill, spin, expand, short, fit, do, theme, angle, avoid']);
assert.deepEqual(diags("[gen do: a] [gen do (older): b]"), ["warning:[gen do …] needs an instruction: [gen do (what to do): …]"]);
assert.deepEqual(errs("<[a AND b"), ["Unclosed <[ … ]>@0"]);
assert.deepEqual(errs("[if $a: {x]"), ["Unclosed {@8"]);

// --- warnings ---
assert.deepEqual(diags("a $x b"), ["warning:$x is never assigned"]);
assert.deepEqual(diags("$x = 1\na $x"), []);
assert.deepEqual(diags("a $x", { globals: ["X"] }), []);
assert.deepEqual(diags("costs $5 $$"), []);
assert.deepEqual(diags("__a__ $x"), [], "wildcards may define variables");
assert.deepEqual(diags("{}"), ["warning:Empty {} has no options"]);
assert.deepEqual(diags("{3$$a|b}"), ["warning:Count 3 is larger than the 2 option(s)"]);
assert.deepEqual(diags("{2$$a|b}"), []);
assert.deepEqual(diags("{!a|b} {!a|b} {!a|c}"), ["warning:Identical {!…} blocks draw the same option"]);
assert.deepEqual(diags("{@a|{@b|c}}"), ["warning:{@…} inside another {@…} is not counted evenly"]);
assert.deepEqual(diags("see http://x.y"), ["info:'//' starts a comment, even in a URL"]);
assert.deepEqual(diags("{a // b\n|c}"), ["info:Inside a block this starts a comment; the rest of the line is ignored"]);
const known = { wildcards: ["Color", "examples/subjects"], tags: ["blue", "dark"] };
assert.deepEqual(diags("__color__ __~subjects__ __2$$examples/subjects__ __glob*__", known), []);
assert.deepEqual(diags("__nope__ __1-2$$nada__", known), ['warning:Unknown wildcard "nope"', 'warning:Unknown wildcard "nada"']);
assert.deepEqual(diags("<[blue AND dark]> <lora:x:0.8>", known), []);
assert.deepEqual(diags("<[blue AND $v OR purple]>", known), ['warning:Unknown tag "purple"']);

// --- LoRA tags ---
assert.deepEqual(toks("<lora:my style v2:0.8:0.5>, a"), ["lora:<lora:my style v2:0.8:0.5>"]);
assert.deepEqual(toks("{<lora:a:1>|<LYCO:b>}"), ["brace:{", "lora:<lora:a:1>", "pipe:|", "lora:<LYCO:b>", "brace:}"]);
assert.deepEqual(toks("<lora:a#1:0.8> # c"), ["lora:<lora:a#1:0.8>", "comment:# c"], "# inside a LoRA tag is no comment");
assert.deepEqual(parseLoraSpec("x"), { name: "x", model: 1, clip: 1 });
assert.deepEqual(parseLoraSpec("x:0.8"), { name: "x", model: 0.8, clip: 0.8 });
assert.deepEqual(parseLoraSpec(" a:b :.5:-1"), { name: "a:b", model: 0.5, clip: -1 });
assert.deepEqual(parseLoraSpec("0.8"), { name: "0.8", model: 1, clip: 1 });
assert.equal(parseLoraSpec(" :0.8"), null);
{
  const files = ["anime.safetensors", "sdxl/Detail.safetensors", "flux/detail.safetensors", "sub\\win.pt"];
  assert.deepEqual(loraMatches("ANIME", files), ["anime.safetensors"]);
  assert.deepEqual(loraMatches("anime.safetensors", files), ["anime.safetensors"]);
  assert.deepEqual(loraMatches("detail", files), ["sdxl/Detail.safetensors", "flux/detail.safetensors"]);
  assert.deepEqual(loraMatches("flux/detail", files), ["flux/detail.safetensors"]);
  assert.deepEqual(loraMatches("sub/win", files), ["sub\\win.pt"]);
  assert.deepEqual(loraMatches("win", files), ["sub\\win.pt"]);
  assert.deepEqual(loraMatches("nope", files), []);
  assert.deepEqual(loraInsertNames(files), ["anime", "sdxl/Detail", "flux/detail", "win"]);
  const k = { loras: files };
  assert.deepEqual(diags("<lora:anime:0.8> <lora:flux/detail> <lora:win:1:0.5>", k), []);
  assert.deepEqual(diags("<lora:animu:0.8>", k), ['warning:Unknown LoRA "animu"']);
  assert.deepEqual(diags("<lora:detail>", k), ['warning:"detail" fits 2 LoRAs; write the folder too']);
  assert.deepEqual(diags("<lora::0.8>", k), ["warning:LoRA tag without a name"]);
  assert.deepEqual(diags("<lora:anything>"), [], "no list from the server, no warning");
}

// --- invariants on every input: sorted, non-overlapping, in range ---
function checkShape(t) {
  let prev = 0;
  for (const k of tokenize(t).tokens) {
    assert.ok(k.start >= prev && k.end > k.start && k.end <= t.length, `bad token ${JSON.stringify(k)} in ${JSON.stringify(t)}`);
    prev = k.end;
  }
}

// --- autocomplete ---
const ctx = (t) => { const c = completionContext(t); return c && `${c.kind}:${c.query}`; };
assert.equal(ctx("$co"), "variable:co");
assert.equal(ctx("a $"), "variable:");
assert.equal(ctx("x {2$$"), null);
assert.equal(ctx("$5"), null);
assert.equal(ctx("<co"), "wildcard:co");
assert.equal(ctx("a < b"), null);
assert.equal(ctx("<lora:x"), "lora:x");
assert.equal(ctx("<LoRA:"), "lora:");
assert.equal(ctx("<lyco:sub/my st"), "lora:sub/my st");
assert.equal(ctx("<lora:x:0."), null, "typing the strength closes the popup");
assert.equal(ctx("<[co"), "tag:co");
assert.equal(ctx("__co"), "wildcard:co");
assert.equal(ctx("$color.cl"), "modifier:cl");
assert.equal(ctx("costs $color."), null);
assert.equal(ctx("$color.upper.ti"), "modifier:ti");
assert.equal(ctx("plain text"), null);
assert.equal(ctx("a __colors__"), null, "a closed token");
assert.equal(ctx("a __colors__ dress"), null);
assert.equal(ctx("a __colors__ __mo"), "wildcard:mo");
assert.equal(ctx("__2$$co"), "wildcard:co");
assert.equal(ctx("__~co"), "wildcard:co");
assert.equal(ctx("__~2$$"), "wildcard:");
assert.equal(ctx("<#7$$co"), "wildcard:co");
assert.equal(ctx("__grü"), "wildcard:grü");
assert.equal(ctx("<lora:my__style:1> __co"), "wildcard:co");
assert.equal(ctx("<[mage AND fi"), "tag:fi");
assert.equal(ctx("<[(mage OR "), "tag:");
assert.equal(ctx("<[mage]> x"), null);
assert.equal(ctx("<[ $a and sh"), "tag:sh");
assert.equal(ctx("__open\nnext line"), null);

// "|" is the cursor (before) and the new selection (after accepting)
const accept = (t, name) => {
  const at = t.indexOf("¦"), text = t.replace("¦", "");
  const c = completionContext(text.slice(0, at), text.slice(at));
  const e = completionEdit(c, name);
  const out = text.slice(0, c.start) + e.text + text.slice(c.end), from = c.start + e.from, to = c.start + e.to;
  return out.slice(0, from) + "¦" + (to > from ? out.slice(from, to) + "¦" : "") + out.slice(to);
};
for (const [typed, name, want] of [
  ["a $color.cl¦", "clean", "a $color.clean¦"],
  ["x <co¦", "colors", "x <colors>¦"],
  ["x __co¦", "colors", "x __colors__¦"],
  ["x $c¦ y", "color", "x $color¦ y"],
  ["$co¦lor y", "colour", "$colour¦ y"],
  ["__~co¦", "colors", "__~colors__¦"],
  ["__2$$co¦", "colors", "__2$$colors__¦"],
  ["<#7$$co¦", "colors", "<#7$$colors>¦"],
  // the token already goes on behind the cursor
  ["a __co¦__ dress", "colors", "a __colors__¦ dress"],
  ["a __co¦lors__ dress", "colours", "a __colours__¦ dress"],
  ["__Fire¦ Mage__, x", "Fire Mage", "__Fire Mage__¦, x"],
  ["__co¦ and __moods__", "colors", "__colors__¦ and __moods__"],
  ["__co¦__moods__", "colors", "__colors__¦__moods__"],
  ["<co¦>", "colors", "<colors>¦"],
  ["x <[co¦", "red", "x <[red]>¦"],
  ["<[ma¦]>", "mage", "<[mage¦]>"],
  ["<[mage AND fi¦", "fire", "<[mage AND fire]>¦"],
  ["<[mage AND fi¦]>", "fire", "<[mage AND fire¦]>"],
  ["<[(mage OR fi¦", "fire", "<[(mage OR fire¦"],
  ["<[ma¦ AND fire]>", "mage", "<[mage¦ AND fire]>"],
  ["a <lora:an¦", "anime", "a <lora:anime:¦1¦>"],
  ["a <lora:an¦ime:0.8>", "anime2", "a <lora:anime2¦:0.8>"],
]) assert.equal(accept(typed, name), want, typed);

assert.equal(insertionText("a car", "", "__x__"), ", __x__");
assert.equal(insertionText("a car, ", "red", "__x__"), "__x__, ");
assert.equal(insertionText("{", "|b}", "__x__"), "__x__");
assert.equal(insertionText("", "", "__x__"), "__x__");
assert.deepEqual(variableNames("a $late\n$late = {x}\n$Late = y", ["quality"]), ["quality", "late"]);
assert.deepEqual(variableNames("# $x = 1\n$y = 2"), ["y"]);

// --- preview seeds ---
assert.deepEqual(nextSeeds(5, "increment", 3), [5, 6, 7]);
assert.deepEqual(nextSeeds(5, "fixed", 3), [5, 6, 7]);
assert.deepEqual(nextSeeds(5, undefined, 3), [5, 6, 7]);
assert.deepEqual(nextSeeds(1, "decrement", 5), [1, 0], "never below 0");
assert.deepEqual(nextSeeds(9, "randomize", 3, () => 0.5), [9, 2 ** 49, 2 ** 49]);

// --- find and replace ---
assert.deepEqual(findMatches("Red red RED", "red"), [{ start: 0, end: 3 }, { start: 4, end: 7 }, { start: 8, end: 11 }]);
assert.deepEqual(findMatches("abc", ""), []);
assert.deepEqual(findMatches("a {x|y} $c", "{x|"), [{ start: 2, end: 5 }]);
assert.deepEqual(findMatches("cost $5 or $$", "$$"), [{ start: 11, end: 13 }]);
assert.deepEqual(findMatches("aaa", "aa"), [{ start: 0, end: 2 }]);
assert.equal(replaceAll("$color $Color", "$color", "$tint"), "$tint $tint");
assert.equal(replaceAll("a b", "a", "$&$$"), "$&$$ b");
assert.equal(replaceAll("abc", "", "x"), "abc");

// --- weights with a count, in sequences, all zero; brackets inside [if] ---
assert.deepEqual(toks("{2$$3::a|b}"), ["brace:{", "count:2$$", "weight:3::", "pipe:|", "brace:}"]);
assert.deepEqual(diags("{2$$3::a|b} {0::a|b} {50%a|b} {50%a}"), []);
assert.deepEqual(diags("{0::a|0::b}"), ["warning:All weights are 0: nothing is picked"]);
assert.deepEqual(diags("{~3::a|b}"), ["warning:A weight has no effect in {~…}: the options go by turn"]);
assert.deepEqual(toks("[if a : [red] | b]"), ["ifKw:[if", "ifSep::", "pipe:|", "ifKw:]"]);
assert.deepEqual(diags("[if a : [gen spin: b] | <[c]>] [if a : [ b]"), []);

// --- every shipped example text: no diagnostics ---
const wfDir = new URL("../example_workflows/", import.meta.url);
let n = 0;
for (const f of readdirSync(wfDir).filter((f) => f.endsWith(".json"))) {
  const wf = JSON.parse(readFileSync(new URL(f, wfDir), "utf8"));
  for (const node of wf.nodes || []) {
    if (node.type !== "ABWildcardNode") continue;
    const text = node.widgets_values?.[0];
    if (typeof text !== "string") continue;
    checkShape(text);
    assert.deepEqual(diags(text), [], `${f}: ${JSON.stringify(text.slice(0, 60))}`);
    n++;
  }
}
assert.ok(n >= 6, `only ${n} example texts found`);

// --- README code blocks ---
const readme = readFileSync(new URL("../README.md", import.meta.url), "utf8");
for (const m of readme.matchAll(/`([^`\n]*[{$_<\[][^`\n]*)`/g)) checkShape(m[1]);

console.log(`ok (${n} example texts)`);
