// Tokenizer for the AB Wildcard prompt syntax. Pure and DOM-free so it can be
// tested with plain node (tests/syntax.test.mjs). Source of truth for the
// grammar is nodes.py, not the README.
//
// tokenize(text) -> { tokens, diagnostics }
//   tokens:       flat, ordered, non-overlapping { type, start, end } over `text`
//                 (offsets into the original string); gaps are plain text.
//   diagnostics:  { severity: "error", start, end, message }
//
// Token types: comment, varDef, assign, variable, wildcard, wildcardSeq,
//   angle, lora, tagDelim, tagOp, brace, seqMode, count, prob, weight, pipe,
//   ifKw, ifSep, fn.

const LETTER = "[\\p{L}\\p{N}_]"; // Python's \w
const NAME = `${LETTER}+`;
const VAR_RE = new RegExp(`\\$(${NAME})((?:\\.[A-Za-z_]+)*)`, "uy");
const ASSIGN_RE = new RegExp(`\\$(${NAME})(\\s*)=`, "uy");
const COUNT_RE = /\s*\d+(?:\s*-\s*\d+)?\s*\$\$(?:[^|{}$]*\$\$)?/y;
const PROB_RE = /\d+(?:\.\d+)?%/y;
const WEIGHT_RE = /\d+(?:\.\d+)?::/y;
const IF_RE = /\[if\s/iy;
const FN_RE = /\[(?:clean|shuffle):/iy;
const GEN_RE = /\[gen(?:\s+(\w+))?\s*(?:\(([^():\]]*)\))?\s*:/iy; // ops.py _MARKER
const GEN_OPS = ["fill", "spin", "expand", "short", "fit", "do", "theme", "angle", "avoid"]; // ops.py LLM_OPS + LLM_DIRECTIONS
const TAG_OP_RE = /\b(?:AND|OR|NOT|XOR)\b|--|[()]/iy;
const LORA_RE = /<(?:lora|lyco):[^<>\n]*>/gi; // loras.py TAG_RE

// Where the engine cuts a line: first "//", then first "#", with "__#", "<#"
// and "#" inside <lora:…> protected (nodes.py, ABWildcardNode.process).
function commentStart(line) {
  let cut = line.length;
  const slash = line.indexOf("//");
  if (slash >= 0) cut = slash;
  const inLora = [...line.matchAll(LORA_RE)].map((m) => [m.index, m.index + m[0].length]);
  for (let i = line.indexOf("#"); i >= 0 && i < cut; i = line.indexOf("#", i + 1)) {
    const protectedHash = line.slice(Math.max(0, i - 2), i) === "__" || line[i - 1] === "<"
      || inLora.some(([a, b]) => i > a && i < b);
    if (!protectedHash) { cut = i; break; }
  }
  return cut;
}

function sticky(re, text, at) {
  re.lastIndex = at;
  return re.exec(text);
}

// Position of the "]" that closes a block opened before `from`, "[" inside counted; -1 without one.
function closingBracket(text, from) {
  for (let i = from, depth = 0; i < text.length; i++) {
    if (text[i] === "[") depth++;
    else if (text[i] === "]" && depth-- === 0) return i;
  }
  return -1;
}

// known (optional, from /ab_wildcard/wildcards): { wildcards, tags, globals } as
// arrays or Sets of names. Without it the "unknown name" and "unset variable"
// rules stay silent about what only the server can know.
export function tokenize(text, known = null) {
  const tokens = [];
  const diagnostics = [];
  const add = (type, start, end) => { if (end > start) tokens.push({ type, start, end }); };
  const diag = (severity, start, end, message) => diagnostics.push({ severity, start, end, message });
  const error = (start, end, message) => diag("error", start, end, message);
  const warn = (start, end, message) => diag("warning", start, end, message);
  const seenDecks = new Map(); // normalized {!…} content -> true
  const defined = new Set(known?.globals || []);
  for (const m of text.matchAll(new RegExp(`^\\s*\\$(${NAME})\\s*=`, "gmu"))) defined.add(m[1]);

  // Length of the variable matched by VAR_RE. "$color的" is $color with a character right
  // behind it, unless $color的 exists (nodes.py, VariableReplacer.split_name).
  function varLength(m) {
    const short = /^[A-Za-z0-9_]*/.exec(m[1])[0];
    return !defined.has(m[1]) && defined.has(short) ? 1 + short.length : m[0].length;
  }

  // Per-line comment ranges and line-start positions.
  const comments = new Map(); // comment start -> end
  const lineStarts = new Set([0]);
  for (let pos = 0; pos <= text.length;) {
    let nl = text.indexOf("\n", pos);
    if (nl < 0) nl = text.length;
    const cut = pos + commentStart(text.slice(pos, nl));
    if (cut < nl) comments.set(cut, nl);
    lineStarts.add(nl + 1);
    pos = nl + 1;
  }

  // Frames: { kind: "brace" | "if" | "fn", start, head? }
  const stack = [];
  let lineHasText = false; // false while only whitespace seen on this line

  // Option-start markers (after "{" or "|"): weight "3::", and at block start
  // also mode ~@!, count "N$$" or "N-M$$ sep $$", probability "30%".
  function optionStart(i, atBlockStart) {
    let at = i;
    if (atBlockStart) {
      const frame = stack[stack.length - 1];
      if ("~@!".includes(text[at] || "\0")) {
        frame.mode = text[at];
        if (frame.mode === "@" && stack.slice(0, -1).some((f) => f.kind === "brace" && f.mode === "@")) {
          warn(frame.start, at + 1, "{@…} inside another {@…} is not counted evenly");
        }
        add("seqMode", at, at + 1); at += 1;
      }
      let m = sticky(COUNT_RE, text, at);
      if (m) {
        frame.low = parseInt(m[0], 10);
        add("count", at, at + m[0].length); at += m[0].length;
      } else if ((m = sticky(PROB_RE, text, at))) {
        frame.canPick = true;
        add("prob", at, at + m[0].length); return at + m[0].length;
      }
    }
    const w = sticky(WEIGHT_RE, text, at);
    const block = stack[stack.length - 1];
    if (w) {
      if (block.mode) warn(at, at + w[0].length, `A weight has no effect in {${block.mode}…}: the options go by turn`);
      add("weight", at, at + w[0].length); at += w[0].length;
    }
    if (!w || parseFloat(w[0]) > 0) block.canPick = true;
    return at;
  }

  // Scan the inside of "<...>" up to `end` (exclusive of the final ">").
  function scanAngle(open, close) {
    const inner = text.slice(open + 1, close);
    if (!inner.includes("[")) { add("angle", open, close + 1); return; }
    add("tagDelim", open, open + 1);
    for (let i = open + 1; i < close;) {
      const ch = text[i];
      if (ch === "[" || ch === "]") { add("tagDelim", i, i + 1); i++; continue; }
      if (ch === "$") {
        const m = sticky(VAR_RE, text, i);
        if (m && i + m[0].length <= close) { const n = varLength(m); add("variable", i, i + n); i += n; continue; }
      }
      const op = sticky(TAG_OP_RE, text, i);
      if (op && (i === open + 1 || !/\w/.test(text[i - 1]) || op[0] === "--" || /[()]/.test(op[0]))) {
        add("tagOp", i, i + op[0].length); i += op[0].length; continue;
      }
      i++;
    }
    add("tagDelim", close, close + 1);
  }

  // Rules that need the whole block: empty, count larger than the options,
  // two identical {!…} decks (they draw the same option).
  function checkBlock(block, close) {
    const body = text.slice(block.start + 1, close);
    if (!body.trim()) { warn(block.start, close + 1, "Empty {} has no options"); return; }
    if (!block.canPick) warn(block.start, close + 1, "All weights are 0: nothing is picked");
    if (block.low !== null && block.low > block.options) {
      warn(block.start, close + 1, `Count ${block.low} is larger than the ${block.options} option(s)`);
    }
    if (block.mode === "!") {
      const key = body.replace(/\s+/g, " ").trim();
      if (seenDecks.has(key)) warn(block.start, close + 1, "Identical {!…} blocks draw the same option");
      seenDecks.set(key, true);
    }
  }

  let i = 0;
  while (i < text.length) {
    if (comments.has(i)) {
      const end = comments.get(i);
      const before = text.slice(0, i);
      if (stack.length) diag("info", i, end, "Inside a block this starts a comment; the rest of the line is ignored");
      else if (/https?:$/i.test(before)) diag("info", i - 1, end, "'//' starts a comment, even in a URL");
      add("comment", i, end); i = end; continue;
    }
    const ch = text[i];

    if (ch === "\n") { lineHasText = false; i++; continue; }
    if (/\s/.test(ch)) { i++; continue; }

    // Assignment at line start: "$name = value" (value is scanned on).
    if (ch === "$" && !lineHasText) {
      const m = sticky(ASSIGN_RE, text, i);
      if (m) {
        const nameEnd = i + 1 + m[1].length;
        add("varDef", i, nameEnd);
        add("assign", nameEnd + m[2].length, nameEnd + m[2].length + 1);
        i = nameEnd + m[2].length + 1;
        lineHasText = true;
        continue;
      }
    }
    lineHasText = true;

    if (ch === "$") {
      if (text[i + 1] === "$") { i += 2; continue; } // "$$" of a count, not a variable
      const m = sticky(VAR_RE, text, i);
      if (m) { const n = varLength(m); add("variable", i, i + n); i += n; continue; }
      i++; continue;
    }

    if (ch === "_" && text[i + 1] === "_") {
      // __name__ ends at the next "__" or ">" (engine regex), same line only.
      const nl = text.indexOf("\n", i);
      const lineEnd = nl < 0 ? text.length : nl;
      const rest = text.slice(i + 2, lineEnd);
      const m = /__|>/.exec(rest);
      if (m && m.index > 0) {
        const end = i + 2 + m.index + m[0].length;
        const seq = /^(?:\d+(?:\s*-\s*\d+)?\$\$)?[~@!]|^[~@!]/.test(rest);
        add(seq ? "wildcardSeq" : "wildcard", i, end);
        i = end; continue;
      }
      i += 2; continue;
    }

    if (ch === "<") {
      const nl = text.indexOf("\n", i);
      const lineEnd = nl < 0 ? text.length : nl;
      const close = text.indexOf(">", i + 1);
      const inner = close >= 0 && close < lineEnd ? text.slice(i + 1, close) : null;
      if (inner !== null && /^(?:lora|lyco):/i.test(inner) && !inner.includes("<")) {
        add("lora", i, close + 1);
        i = close + 1; continue;
      }
      // As in the engine: another "<" or a "__" before the ">" means this "<" is only text.
      const whole = inner !== null && !inner.includes("<");
      if (whole && inner.length && !inner.includes("__") && (inner.includes("[") || inner === inner.trim())) {
        scanAngle(i, close);
        i = close + 1; continue;
      }
      if (text[i + 1] === "[" && !whole) error(i, i + 2, "Unclosed <[ … ]>");
      i++; continue;
    }

    if (ch === "{") {
      stack.push({ kind: "brace", start: i, options: 1, mode: null, low: null });
      add("brace", i, i + 1);
      i = optionStart(i + 1, true);
      continue;
    }
    if (ch === "}") {
      let k = stack.length - 1;
      while (k >= 0 && stack[k].kind !== "brace") k--;
      if (k < 0) { error(i, i + 1, "Unmatched }"); i++; continue; }
      for (let j = stack.length - 1; j > k; j--) error(stack[j].start, stack[j].start + 1, unclosedMsg(stack[j]));
      const block = stack[k];
      stack.length = k;
      checkBlock(block, i);
      add("brace", i, i + 1);
      i++; continue;
    }

    if (ch === "|") {
      const top = stack[stack.length - 1];
      if (top && top.kind === "brace") top.options++;
      if (top && top.kind !== "fn") {
        add("pipe", i, i + 1);
        if (top.kind === "if") top.head = false;
        i = top.kind === "brace" ? optionStart(i + 1, false) : i + 1;
        continue;
      }
      i++; continue;
    }

    if (ch === "[") {
      let m = sticky(IF_RE, text, i);
      if (m) {
        stack.push({ kind: "if", start: i, head: true, end: closingBracket(text, i + 3) });
        add("ifKw", i, i + 3);
        i += 3; continue;
      }
      m = sticky(FN_RE, text, i);
      if (m) {
        stack.push({ kind: "fn", start: i });
        add("fn", i, i + m[0].length);
        i += m[0].length; continue;
      }
      m = sticky(GEN_RE, text, i);
      if (m) {
        stack.push({ kind: "fn", start: i, gen: true });
        add("fn", i, i + m[0].length);
        if (m[1] && !GEN_OPS.includes(m[1].toLowerCase())) {
          warn(i, i + m[0].length, `Unknown [gen …] operation "${m[1]}": use ${GEN_OPS.join(", ")}`);
        } else if (m[1] && m[1].toLowerCase() === "do" && !(m[2] || "").trim()) {
          warn(i, i + m[0].length, "[gen do …] needs an instruction: [gen do (what to do): …]");
        }
        i += m[0].length; continue;
      }
      i++; continue;
    }

    if (ch === ":") {
      const top = stack[stack.length - 1];
      if (top && top.kind === "if" && top.head) { top.head = false; top.colon = true; add("ifSep", i, i + 1); }
      i++; continue;
    }

    if (ch === "]") {
      let k = stack.length - 1;
      while (k >= 0 && stack[k].kind === "brace") k--;
      if (k < 0) { i++; continue; } // a plain "]" in prose
      const frame = stack[k];
      if (frame.kind === "if" && frame.end > i) { i++; continue; } // closes a "[" inside the branch
      for (let j = stack.length - 1; j > k; j--) error(stack[j].start, stack[j].start + 1, unclosedMsg(stack[j]));
      if (frame.kind === "if" && !frame.colon) error(frame.start, frame.start + 3, "[if needs a ':' after the condition");
      add(frame.kind === "if" ? "ifKw" : "fn", i, i + 1);
      stack.length = k;
      i++; continue;
    }

    i++;
  }

  for (const f of stack) error(f.start, f.start + 1, unclosedMsg(f));
  tokens.sort((a, b) => a.start - b.start);
  checkNames(text, tokens, known, warn);
  return { tokens, diagnostics };
}

const lower = (s) => s.toLowerCase();
const asSet = (a) => new Set([...(a || [])].map(lower));

// Warnings that need names: variables never assigned, wildcards and tags the
// server does not know. Silent for what `known` does not provide.
function checkNames(text, tokens, known, warn) {
  const wildcards = known?.wildcards ? asSet(known.wildcards) : null;
  const tags = known?.tags ? asSet(known.tags) : null;
  const defined = asSet(known?.globals);
  let usesWildcard = false;

  for (const t of tokens) {
    if (t.type === "varDef") defined.add(lower(text.slice(t.start + 1, t.end)));
    if (t.type === "wildcard" || t.type === "wildcardSeq" || t.type === "angle" || t.type === "tagDelim") usesWildcard = true;
  }

  for (const t of tokens) {
    if (t.type === "variable") {
      const name = text.slice(t.start + 1, t.end).split(".")[0];
      // CSV wildcards and cards can define variables the frontend cannot see;
      // a leading digit is a price like "$5", not a variable.
      if (!usesWildcard && !/^\p{N}/u.test(name) && !defined.has(lower(name))) {
        warn(t.start, t.end, `$${name} is never assigned`);
      }
    } else if (t.type === "lora" && known?.loras) {
      const spec = parseLoraSpec(text.slice(t.start, t.end).replace(/^<[^:]*:/, "").slice(0, -1));
      if (!spec) { warn(t.start, t.end, "LoRA tag without a name"); continue; }
      const found = loraMatches(spec.name, known.loras);
      if (!found.length) warn(t.start, t.end, `Unknown LoRA "${spec.name}"`);
      else if (found.length > 1) warn(t.start, t.end, `"${spec.name}" fits ${found.length} LoRAs; write the folder too`);
    } else if (wildcards && (t.type === "wildcard" || t.type === "wildcardSeq")) {
      let name = text.slice(t.start, t.end).replace(/^__/, "").replace(/(__|>)$/, "");
      while (/^(?:#[0-9|]+\$\$|[~@!]|\d+(?:\s*-\s*\d+)?\$\$)/.test(name)) name = name.replace(/^(?:#[0-9|]+\$\$|[~@!]|\d+(?:\s*-\s*\d+)?\$\$)/, "");
      const key = lower(name.trim());
      if (key && !/[*?]/.test(key) && !wildcards.has(key) && ![...wildcards].some((w) => w.endsWith("/" + key))) {
        warn(t.start, t.end, `Unknown wildcard "${name.trim()}"`);
      }
    }
  }

  // Tag names inside <[ … ]>: text between operators and variables.
  if (tags) {
    for (let k = 0; k < tokens.length; k++) {
      if (tokens[k].type !== "tagDelim" || text[tokens[k].start] !== "[") continue;
      let end = k + 1;
      while (end < tokens.length && !(tokens[end].type === "tagDelim" && text[tokens[end].start] === "]")) end++;
      if (end >= tokens.length) continue;
      let from = tokens[k].end;
      const flush = (to) => {
        const raw = text.slice(from, to);
        const name = raw.trim();
        if (name && !tags.has(lower(name))) warn(from + raw.indexOf(name), from + raw.indexOf(name) + name.length, `Unknown tag "${name}"`);
      };
      for (let m = k + 1; m < end; m++) { flush(tokens[m].start); from = tokens[m].end; }
      flush(tokens[end].start);
    }
  }
}

function unclosedMsg(frame) {
  return frame.kind === "brace" ? "Unclosed {" : frame.kind === "if" ? "Unclosed [if"
    : frame.gen ? "Unclosed [gen" : "Unclosed [clean: / [shuffle:";
}

// ---- LoRA names (mirror of loras.py) --------------------------------------

const LORA_EXT = [".safetensors", ".ckpt", ".pt", ".pt2", ".bin", ".pth", ".pkl", ".sft"];
const NUM_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/;
const normPath = (p) => lower(p.replace(/\\/g, "/").trim().replace(/^\/+|\/+$/g, ""));
const stemPath = (p) => { const n = normPath(p); const e = LORA_EXT.find((x) => n.endsWith(x)); return e ? n.slice(0, -e.length) : n; };
const basePath = (p) => stemPath(p).split("/").pop();

// "name:0.8:0.5" -> { name, model, clip } (numbers from the right), or null without a name.
export function parseLoraSpec(spec) {
  const parts = spec.split(":").map((p) => p.trim());
  const nums = [];
  while (parts.length > 1 && nums.length < 2 && NUM_RE.test(parts[parts.length - 1])) nums.unshift(parseFloat(parts.pop()));
  const name = parts.join(":").trim();
  if (!name) return null;
  const model = nums.length ? nums[0] : 1;
  return { name, model, clip: nums.length > 1 ? nums[1] : model };
}

// Files (relative paths in the loras folder) that `name` points to: full path
// first, then path without extension, then file name alone. Case-insensitive.
export function loraMatches(name, files) {
  const key = normPath(name), stem = stemPath(name);
  const exact = files.filter((f) => normPath(f) === key);
  if (exact.length) return exact;
  const byPath = files.filter((f) => stemPath(f) === stem);
  if (byPath.length) return byPath;
  return files.filter((f) => basePath(f) === stem);
}

// What autocomplete inserts per file: name without extension, folders only when
// the name exists in several folders.
export function loraInsertNames(files) {
  const count = new Map();
  for (const f of files) count.set(basePath(f), (count.get(basePath(f)) || 0) + 1);
  return files.map((f) => {
    const p = f.replace(/\\/g, "/");
    const e = LORA_EXT.find((x) => p.toLowerCase().endsWith(x));
    const stem = e ? p.slice(0, -e.length) : p;
    return count.get(basePath(f)) === 1 ? stem.split("/").pop() : stem;
  });
}

// ---- Autocomplete ----------------------------------------------------------

export const MODIFIERS = ["clean", "upper", "lower", "title"];

// What stands before a wildcard name inside its token, in the engine's order: a seed
// (#7$$), or a sequence mode (~ @ !) and/or a count (2$$, 1-3$$).
const NAME_HEAD_RE = /^(?:#[0-9|]+\$\$|[~@!]?(?:(?:\d+|\d*-\d*)\$\$)?)/;
const re = (src) => new RegExp(src, "iu");

// What is the user typing at the cursor? `before` / `after`: the text on either side of it.
// -> { kind: "modifier" | "variable" | "tag" | "wildcard" | "lora", query, start, end, head, tail }
// or null. [start, end) is what accepting replaces; the suggestion goes between head and tail.
// `end` is behind the cursor when the token already goes on there, so nothing is doubled.
// Modifiers open from the first letter after the dot (a sentence-ending "$a." stays quiet).
// `{2$$` and "$5" are not variables; "a < b" is not a wildcard.
export function completionContext(before, after = "") {
  const from = before.lastIndexOf("\n") + 1;
  const line = before.slice(from);
  const rest = after.split("\n", 1)[0];
  const at = before.length;
  const make = (kind, query, index, eaten, head, tail = "") =>
    ({ kind, query, start: from + index, end: at + eaten, head, tail });
  const ahead = (pattern) => re("^" + pattern).exec(rest)?.[0].length ?? 0;

  let m = /<(?:lora|lyco):([^<>:]*)$/i.exec(line);
  if (m) {
    const name = ahead("[^<>:]*(?=[:>])"); // the tag goes on: keep its strength
    return make("lora", m[1].trimStart(), m.index, name, "<lora:", /^[:>]/.test(rest.slice(name)) ? "" : ":1>");
  }
  m = re(`\\$${NAME}(?:\\.[A-Za-z_]+)*(\\.)([A-Za-z_]+)$`).exec(line);
  if (m) return make("modifier", m[2], line.length - m[2].length - 1, ahead("[A-Za-z_]*"), ".");
  m = re(`(?<!\\$)\\$((?!\\p{N})${NAME})?$`).exec(line);
  if (m) return make("variable", m[1] || "", m.index, m[1] ? ahead(`${LETTER}*`) : 0, "$");

  // <[tag AND other]>: the term at the cursor
  m = /<\[([^\[\]<>]*)$/.exec(line);
  if (m) {
    const term = /^(?:.*(?:\b(?:AND|OR|NOT|XOR)\s+|--|[(),]))?\s*(.*)$/i.exec(m[1])[1];
    if (/[$=]/.test(term)) return null;
    const open = (m[1].match(/\(/g) || []).length > (m[1].match(/\)/g) || []).length;
    const closed = /^[^\[\]<>]*\]/.test(rest);
    return make("tag", term, line.length - term.length, term ? ahead(`(?:${LETTER}|-)*`) : 0, "", closed || open ? "" : "]>");
  }

  // __name__: the last "__" that no other "__" closes
  const plain = line.replace(LORA_RE, (tag) => " ".repeat(tag.length)); // a file name may hold "__"
  let open = plain.indexOf("__");
  for (let close; open >= 0 && (close = plain.indexOf("__", open + 2)) >= 0;) open = plain.indexOf("__", close + 2);
  if (open >= 0) {
    const inner = line.slice(open + 2), head = NAME_HEAD_RE.exec(inner)[0];
    const query = inner.slice(head.length);
    if (/[<>{}|$\[\]\n]/.test(query)) return null;
    // Already closed behind the cursor ("__co|lors__", "__Fire| Mage__")? But the "__" in
    // "__co|__moods__" and "__co| and __moods__" starts the next token.
    const eaten = ahead("(?:[^_<>{}|$\\[\\],]|_(?!_))*__(?![\\p{L}\\p{N}~@!#])")
      || (ahead(`__${LETTER}[^\\s]*?__`) ? 0 : ahead("(?:[\\p{L}\\p{N}/-]|_(?!_))*__"));
    return make("wildcard", query, open, eaten, "__" + head, "__");
  }

  m = re(`<(#[0-9|]+\\$\\$|[~@!]?(?:\\d+|\\d*-\\d*)\\$\\$|[~@!])?(${LETTER}(?:${LETTER}|[/-])*)?$`).exec(line);
  if (m && (m[1] || m[2])) {
    return make("wildcard", m[2] || "", m.index, ahead(`(?:${LETTER}|[/-])*>`), "<" + (m[1] || ""), ">");
  }
  return null;
}

// Accepting `name`: what replaces [start, end) and where the selection goes, relative to `start`.
export function completionEdit(ctx, name) {
  const text = ctx.head + name + ctx.tail;
  // A new LoRA tag: select the strength ("1" before ">") so typing replaces it.
  if (ctx.kind === "lora" && ctx.tail) return { text, from: text.length - 2, to: text.length - 1 };
  return { text, from: text.length, to: text.length };
}

// A token from a dropdown at the cursor: ", " is added where it would touch other words.
export function insertionText(before, after, token) {
  const pre = /\S/.test(before) && !/[\s,{|(\[:=]$/.test(before) ? ", " : "";
  const post = after && !/^[\s,}|)\]:]/.test(after) ? ", " : "";
  return pre + token + post;
}

// Variable names for the popup: globals plus every `$name =` in the field,
// whole text (the engine collects all assignments before it substitutes), once
// per name, case-insensitive.
export function variableNames(text, globals = []) {
  const seen = new Set();
  const out = [];
  const add = (n) => { if (!seen.has(lower(n))) { seen.add(lower(n)); out.push(n); } };
  for (const g of globals || []) add(g);
  for (const t of tokenize(text).tokens) if (t.type === "varDef") add(text.slice(t.start + 1, t.end));
  return out;
}

// ---- Find and replace ------------------------------------------------------

// Case-insensitive, literal (no regex, no whole-word). -> [{ start, end }]
const literalRe = (query) => new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");

export function findMatches(text, query) {
  if (!query) return [];
  return [...text.matchAll(literalRe(query))].map((m) => ({ start: m.index, end: m.index + m[0].length }));
}

// Every match replaced; `with_` is literal too ("$&" and friends mean nothing).
export function replaceAll(text, query, with_) {
  if (!query) return text;
  return text.replace(literalRe(query), () => with_);
}

// --- preview (js/ab_preview.js) ---

const SEED_MAX = 2 ** 50; // where ComfyUI's own seed control stops

// The seeds of the next `count` runs, `seed` first. control: the seed's "control after
// generate". With "fixed" every run would be the same, so the following seeds stand in.
export function nextSeeds(seed, control, count, random = Math.random) {
  const seeds = [seed];
  while (seeds.length < count) {
    const last = seeds[seeds.length - 1];
    const next = control === "randomize" ? Math.floor(random() * SEED_MAX) : last + (control === "decrement" ? -1 : 1);
    if (next < 0 || next > Math.max(SEED_MAX, seed)) break;
    seeds.push(next);
  }
  return seeds;
}
