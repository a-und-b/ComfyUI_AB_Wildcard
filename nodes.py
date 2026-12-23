import asyncio
import csv
import fnmatch
import hashlib
import io
import os
import random
import re
import threading
import yaml
import folder_paths
import server
from aiohttp import web

try:
    from . import loras
except ImportError:  # tests import nodes.py as a top-level module
    import loras

# ==============================================================================
# GLOBAL CACHE
# ==============================================================================
GLOBAL_CACHE = {}
# Persist the card index across generations
GLOBAL_INDEX = {'built': False, 'files': set(), 'entries': {}}
ALL_KEY = 'all_files_index'
# Parsed YAML files: path -> ((mtime_ns, size), data, {lower-cased key path: lines})
YAML_CACHE = {}
# The HTTP routes read wildcards in a worker thread while a prompt may be expanding.
CACHE_LOCK = threading.RLock()

YAML_EXTENSIONS = ('.yaml', '.yml')
WILDCARD_EXTENSIONS = ('.txt', '.csv') + YAML_EXTENSIONS

def clear_caches():
    """Forget cached file contents and the card index."""
    with CACHE_LOCK:
        GLOBAL_CACHE.clear()
        GLOBAL_INDEX.update(built=False, files=set(), entries={})

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def parse_tag(tag):
    if tag is None:
        return ""
    tag = tag.replace("__", "").replace('<', '').replace('>', '').strip()
    if tag.startswith('#'):
        return tag
    return tag

# A "$name=value" line, as produced by CSV wildcard rows.
ASSIGN_LINE_RE = re.compile(r'^\s*\$\w+\s*=')

def csv_row_to_assignments(row):
    """CSV row -> one '$col=value' per line.

    The variable parser is line-anchored and a value runs to end of line, so the
    block is wrapped in newlines: text before the token must not hide the first
    assignment, text after it must not be swallowed by the last one.
    A column title that is no variable name is made one ("hair color" -> $hair_color).
    Up to 1.15 only a-z counted as letters ("Größe" -> $Gr_e): that name still works.
    Cells missing in a short row are empty; cells beyond the header are ignored.
    """
    values = {}
    for other_letters in (r'[^A-Za-z0-9_]+', r'\W+'):  # the real name wins over an old one
        for title, value in row.items():
            name = re.sub(other_letters, '_', (title or "").strip()).strip('_')
            if name:
                values[name] = ' '.join((value or '').split())
    return "\n" + "\n".join(f"${name}={value}" for name, value in values.items()) + "\n"

def strip_inline_comment(text):
    """Drop '#' comments line by line; '$name=value' lines keep any '#' in the value."""
    if '#' not in text:
        return text
    out = []
    has_assign = False
    for line in text.split('\n'):
        if ASSIGN_LINE_RE.match(line):
            has_assign = True
        else:
            line = line.split('#')[0].rstrip()
        out.append(line)
    joined = '\n'.join(out)
    # An assignment block keeps its wrapping newlines (see csv_row_to_assignments).
    return joined if has_assign else joined.strip()

def read_text(path):
    """A wildcard file as text: UTF-8 (with or without BOM), UTF-16 with BOM, else Windows-1252."""
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", "replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            print(f"[AB Wildcard] {path} is not UTF-8, read as Windows-1252. Save it as UTF-8 to be safe.")
            text = data.decode("cp1252", "replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")

def as_list(value):
    """A YAML value as a list of texts: a single text counts as one entry, empty entries drop out."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        value = [value]
    return [str(v) for v in value if v is not None and str(v).strip()]

def flatten_yaml(data, prefix=""):
    """Nested YAML -> {'path/to/key': [lines]}."""
    results = {}
    if isinstance(data, dict):
        for k, v in data.items():
            key = str(k).strip()
            results.update(flatten_yaml(v, f"{prefix}/{key}" if prefix else key))
    elif isinstance(data, list):
        results[prefix] = [str(x) for x in data if x is not None]
    elif data is not None:
        results[prefix] = [str(data)]
    return results

def load_yaml(path):
    """(data, flat) of a YAML file, parsed once until it changes. flat has lower-cased keys."""
    st = os.stat(path)
    stamp = (st.st_mtime_ns, st.st_size)
    hit = YAML_CACHE.get(path)
    if hit is None or hit[0] != stamp:
        try:
            data = yaml.load(read_text(path), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        except (yaml.YAMLError, ValueError) as e:  # ValueError: an impossible date
            print(f"[AB Wildcard] {path} is not valid YAML and is skipped: {e}")
            data = None
        flat = {}
        for k, v in flatten_yaml(data).items():
            flat.setdefault(k.lower(), v)
        hit = YAML_CACHE[path] = (stamp, data, flat)
    return hit[1], hit[2]

def read_file_lines(file):
    f_lines = file.read().splitlines()
    lines = []
    for line in f_lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('#'):
            continue
        if '#' in line:
            line = line.split('#')[0].strip()
        lines.append(line)
    return lines

def parse_wildcard_range(range_str, num_variants):
    if range_str is None:
        return 1, 1
    
    try:
        if "-" in range_str:
            start, end = (p.strip() for p in range_str.split("-"))
            start = int(start) if start else 1
            end = int(end) if end else num_variants
            return min(start, end), max(start, end)
        val = int(range_str)
        return val, val
    except ValueError:  # not a number: "well-known"
        return 1, 1

def if_blocks(text):
    """Outermost [if …] blocks: [(start, end, condition, true text, false text)].

    Brackets inside a branch are counted, so it may hold [gen …], <[tag]> or another
    [if …]. The first | outside of them starts the false text. Without a ":" or a
    closing "]" it is no block and stays as typed.
    """
    out, pos = [], 0
    while True:
        m = IF_HEAD_RE.search(text, pos)
        if not m:
            return out
        depth, bar, i = 0, None, m.end()
        while i < len(text):
            c = text[i]
            if c == '[':
                depth += 1
            elif c == ']':
                if depth == 0:
                    break
                depth -= 1
            elif c == '|' and depth == 0 and bar is None:
                bar = i
            i += 1
        if i == len(text):  # a stray "[" in a branch: end at the first "]" instead
            i = text.find(']', m.end())
            if i < 0 or IF_HEAD_RE.search(text, m.end(), i):
                pos = m.end()
                continue
            bar = text.find('|', m.end(), i)
            bar = None if bar < 0 else bar
        yes = text[m.end():i if bar is None else bar]
        no = "" if bar is None else text[bar + 1:i].lstrip()
        out.append((m.start(), i + 1, m.group(1).strip(), yes if bar is None else yes.rstrip(), no))
        pos = i + 1

IF_HEAD_RE = re.compile(r'\[if\s+([^:|\[\]]+?)\s*:\s*', re.IGNORECASE)

def split_options(text):
    """Split at |, except inside an [if … | …] block."""
    if '[' not in text:
        return text.split('|')
    parts, pos, last = [], 0, 0
    spans = [(b[0], b[1]) for b in if_blocks(text)] + [(len(text), len(text))]
    for start, end in spans:
        for i in range(pos, start):
            if text[i] == '|':
                parts.append(text[last:i])
                last = i + 1
        pos = end
    return parts + [text[last:]]

WEIGHT_RE = re.compile(r'\s*(\d+(?:\.\d*)?|\.\d+)\s*::')

def split_weight(option):
    """'3::red' -> (3.0, 'red'); an option without a weight has weight 1."""
    m = WEIGHT_RE.match(option)
    return (float(m.group(1)), option[m.end():].strip()) if m else (1.0, option.strip())

# --- markers inside the text while a prompt expands -----------------------------------
# Private-use characters, never in the output:
#   \ue000<n>\ue001  behind the text of a picked card: which card it came from
#   \ue002<n>\ue003  behind "{!": which deck it is, before anything inside it was resolved
CARD_MARK_RE = re.compile('\ue000(\\d+)\ue001')
DECK_MARK_RE = re.compile('\ue002(\\d+)\ue003')

def strip_marks(text):
    return DECK_MARK_RE.sub('', CARD_MARK_RE.sub('', text))

class SequenceContext:
    """Ordered (non-random) picks for one node run, all derived from the seed.

    Nothing is remembered between runs: with the seed widget set to
    "increment", each queued run simply takes the next step. That keeps
    ComfyUI's caching and "same seed = same prompt" intact.

      ~  step:   option (seed mod n)                      {~a|b|c}
      @  combo:  odometer over every @ block in the prompt {@a|b} {@x|y|z}
                 (first block turns fastest; n1*n2*... runs = every combination once)
      !  deck:   shuffled order, each option once per round of n runs
      ~k$$      window: k options in a row, next k on the next run

    `rng` is the run's stream for everything drawn at random ({a|b}, __file__, …). It
    belongs to this run: a preview while a prompt runs, or another node, can't shift it.
    The decks have their own, so they never consume from it.
    """

    def __init__(self, seed):
        try:
            self.seed = abs(int(seed))
        except (TypeError, ValueError):
            self.seed = 0
        self.rng = random.Random(self.seed)
        self.stride = 1
        self.decks = []

    def tag_decks(self, text):
        """Mark every {!…} with its text as typed. That text is the deck's identity: with
        a choice or wildcard inside, the resolved text differs from run to run, and each
        run would shuffle a different deck."""
        if '{!' not in text:
            return text
        out, pos = [], 0
        for m in re.finditer(r'\{!(?!\ue002)', text):
            depth, end = 0, None
            for i in range(m.start(), len(text)):
                depth += (text[i] == '{') - (text[i] == '}')
                if depth == 0:
                    end = i
                    break
            if end is None:
                continue
            self.decks.append(strip_marks(text[m.end():end]))
            out += [text[pos:m.end()], f"\ue002{len(self.decks) - 1}\ue003"]
            pos = m.end()
        return "".join(out + [text[pos:]])

    def deck_salt(self, content):
        """({!…} content without its mark, the text it was typed as)."""
        m = DECK_MARK_RE.match(content)
        return (content[m.end():], self.decks[int(m.group(1))]) if m else (content, content)

    def step(self, n):
        return self.seed % n if n > 0 else 0

    def combo(self, n):
        if n <= 0:
            return 0
        idx = (self.seed // self.stride) % n
        self.stride *= n
        return idx

    def deck_at(self, position, n, salt=""):
        """Option at a position of the endless stream of shuffled rounds."""
        cycle, pos = divmod(position, n)
        order = list(range(n))
        random.Random(f"ab_deck|{cycle}|{salt}").shuffle(order)
        return order[pos]

    def deck(self, n, salt=""):
        return self.deck_at(self.seed, n, salt) if n > 0 else 0

    def window(self, n, count, mode='~', salt=""):
        """k option indexes for one block: ~ next k in order, @ k from the combo
        counter, ! next k from the shuffled rounds (a group can span two rounds
        when k does not divide n)."""
        if n <= 0 or count <= 0:
            return []
        count = min(count, n)
        if mode == '!':
            return [self.deck_at(self.seed * count + i, n, salt) for i in range(count)]
        start = self.combo(n) if mode == '@' else (self.seed * count) % n
        return [(start + i) % n for i in range(count)]

    def pick_index(self, mode, n, salt=""):
        if mode == '@':
            return self.combo(n)
        if mode == '!':
            return self.deck(n, salt)
        return self.step(n)

    def window_count(self, range_str, n):
        low, high = parse_wildcard_range(range_str, n)
        return low if low == high else self.rng.randint(low, high)


def process_wildcard_range(tag, lines, rng):
    if not lines:
        return ""
    if tag.startswith('#'):
        return None
    
    if isinstance(lines[0], dict):  # csv: each column is one variable, so one row
        return csv_row_to_assignments(rng.choice(lines))

    if "$$" not in tag:
        selected = rng.choice(lines)
        if '#' in selected:
            selected = selected.split('#')[0].strip()
        return selected
        
    range_str, tag_name = tag.split("$$", 1)
    try:
        low, high = parse_wildcard_range(range_str, len(lines))
        num_items = rng.randint(low, high)
        if num_items == 0:
            return ""
            
        selected = rng.sample(lines, min(num_items, len(lines)))
        selected = [line.split('#')[0].strip() if '#' in line else line for line in selected]
        return ", ".join(selected)
    except Exception as e:
        print(f"Error processing wildcard range: {e}")
        selected = rng.choice(lines)
        if '#' in selected:
            selected = selected.split('#')[0].strip()
        return selected

_LAST_FINGERPRINT = None

def wildcard_fingerprint():
    """Hash of every wildcard file's path, size and mtime (what TagLoader reads)."""
    h = hashlib.sha1()
    for location in get_all_wildcard_paths():
        for root, dirs, files in os.walk(location):
            dirs.sort()
            for name in sorted(files):
                if not name.lower().endswith(WILDCARD_EXTENSIONS):
                    continue
                path = os.path.join(root, name)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                h.update(f"{path}\0{st.st_size}\0{st.st_mtime_ns}\n".encode("utf8", "replace"))
    return h.hexdigest()

def drop_stale_caches():
    """Forget cached file contents and the card index once a wildcard file changed on disk."""
    global _LAST_FINGERPRINT
    with CACHE_LOCK:
        current = wildcard_fingerprint()
        if current != _LAST_FINGERPRINT:
            clear_caches()
        _LAST_FINGERPRINT = current

def get_all_wildcard_paths():
    """Existing wildcard folders, in a fixed order. A later folder wins over an earlier one
    when both have the same file or global, so your own files win over the pack's examples.
    """
    paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "wildcards"),
        os.path.join(folder_paths.models_dir, "wildcards"),
    ]
    try:  # 'wildcards' folders registered by other packs or extra_model_paths.yaml
        paths += folder_paths.get_folder_paths("wildcards") or []
    except Exception:
        pass
    paths.append(os.path.join(folder_paths.base_path, "wildcards"))

    unique = {}
    for path in paths:
        if os.path.exists(path):
            unique.setdefault(os.path.realpath(path), path)
    return list(unique.values())

# ==============================================================================
# LOGIC EVALUATOR (Safe replacement for eval)
# ==============================================================================
class SafeLogicEvaluator:
    def __init__(self):
        self.precedence = {'OR': 1, 'XOR': 1, 'AND': 2, 'NOT': 3}

    def tokenize(self, expression):
        # Add spaces around parens for easier splitting
        expression = expression.replace('(', ' ( ').replace(')', ' ) ')
        return expression.split()

    def to_rpn(self, tokens):
        output_queue = []
        operator_stack = []
        
        for token in tokens:
            token_upper = token.upper()
            
            if token_upper in ('TRUE', 'FALSE'):
                output_queue.append(token_upper == 'TRUE')
            elif token_upper == 'NOT':
                # NOT is right-associative: only pop operators with strictly higher precedence (>)
                # This ensures consecutive NOTs don't pop each other (equal precedence stays)
                while (operator_stack and operator_stack[-1] != '(' and
                       self.precedence.get(operator_stack[-1], 0) > self.precedence[token_upper]):
                    output_queue.append(operator_stack.pop())
                operator_stack.append(token_upper)
            elif token_upper in ('AND', 'OR', 'XOR'):
                # Binary operators are left-associative: pop operators with >= precedence
                while (operator_stack and operator_stack[-1] != '(' and
                       self.precedence.get(operator_stack[-1], 0) >= self.precedence[token_upper]):
                    output_queue.append(operator_stack.pop())
                operator_stack.append(token_upper)
            elif token == '(':
                operator_stack.append(token)
            elif token == ')':
                while operator_stack and operator_stack[-1] != '(':
                    output_queue.append(operator_stack.pop())
                if operator_stack and operator_stack[-1] == '(':
                    operator_stack.pop()
            else:
                # Should not happen if pre-processed correctly, but treat as False safe fallback
                pass
                
        while operator_stack:
            output_queue.append(operator_stack.pop())
            
        return output_queue

    def evaluate_rpn(self, rpn_queue):
        stack = []
        for token in rpn_queue:
            if isinstance(token, bool):
                stack.append(token)
            elif token == 'NOT':
                if stack:
                    stack.append(not stack.pop())
            elif token == 'AND':
                if len(stack) >= 2:
                    val2 = stack.pop()
                    val1 = stack.pop()
                    stack.append(val1 and val2)
            elif token == 'OR':
                if len(stack) >= 2:
                    val2 = stack.pop()
                    val1 = stack.pop()
                    stack.append(val1 or val2)
            elif token == 'XOR':
                if len(stack) >= 2:
                    val2 = stack.pop()
                    val1 = stack.pop()
                    stack.append(val1 != val2)
        
        return stack[0] if stack else False

    def evaluate(self, expression_tokens):
        # Expects a list of strings that are either operators or "True"/"False"
        try:
            rpn = self.to_rpn(expression_tokens)
            return self.evaluate_rpn(rpn)
        except Exception:
            return False

def compare(condition, variables):
    """'$name=value' or '$name!=value', ignoring case. An unset variable is empty."""
    left, right = condition.split('=', 1)
    negate = left.endswith('!')
    left = left.rstrip('!').strip()
    if left.startswith('$'):
        left = strip_marks(str(variables.get(left[1:], "")))
    equal = left.strip().lower() == right.lstrip('=').strip().lower()
    return equal != negate

def has_words(text, words):
    """Do these words stand in text as whole words? "red" is not in "covered".

    Any case; "_" separates words (blue_hair). Scripts written without spaces
    (Chinese, Japanese …) have no word edges, so there any occurrence counts.
    """
    parts = words.split()
    if not parts:
        return False
    pattern = r'\s+'.join(re.escape(p) for p in parts)
    first, last = parts[0][0], parts[-1][-1]
    if first.isalnum() and ord(first) < 0x2E80:
        pattern = r'(?<![^\W_])' + pattern
    if last.isalnum() and ord(last) < 0x2E80:
        pattern += r'(?![^\W_])'
    return re.search(pattern, text, re.IGNORECASE) is not None

# ==============================================================================
# CORE CLASSES
# ==============================================================================

class TagLoader:
    def __init__(self, wildcard_paths, options):
        # Allow passing a single string or a list
        if isinstance(wildcard_paths, str):
            self.wildcard_locations = [wildcard_paths]
        else:
            self.wildcard_locations = wildcard_paths

        self.loaded_tags = {}
        self.yaml_entries = {}
        self.files_index = set() 
        self.index_built = False
        self.ignore_paths = options.get('ignore_paths', True)
        self.verbose = options.get('verbose', False)
        
        # Mappings
        self.txt_lookup = {}
        self.yaml_lookup = {}
        self.csv_lookup = {}
        
        self.refresh_maps()

    def refresh_maps(self):
        self.txt_lookup = {}
        self.yaml_lookup = {}
        self.csv_lookup = {}
        
        for location in self.wildcard_locations:
            if not os.path.exists(location):
                continue
                
            for root, dirs, files in os.walk(location):
                dirs.sort()  # the same order on every machine: tag picks depend on it
                for file in sorted(files):
                    full_path = os.path.join(root, file)
                    # Rel path must be relative to the *current* root location being scanned
                    rel_path = os.path.relpath(full_path, location)
                    
                    # Normalize slashes for consistency across OS
                    key = os.path.splitext(rel_path)[0].replace(os.sep, '/')
                    
                    name_lower = file.lower()
                    if name_lower.endswith('.txt'):
                        self.txt_lookup[key.lower()] = full_path
                    elif name_lower.endswith(YAML_EXTENSIONS):
                        self.yaml_lookup[key.lower()] = full_path
                    elif name_lower.endswith('.csv'):
                        self.csv_lookup[key.lower()] = full_path

    def build_index(self):
        if self.index_built:
            return
        with CACHE_LOCK:
            if not GLOBAL_INDEX['built']:
                files, entries = self._read_index()
                GLOBAL_INDEX.update(files=files, entries=entries, built=True)
            self.files_index = GLOBAL_INDEX['files']
            self.yaml_entries = GLOBAL_INDEX['entries']
        self.index_built = True

    def _read_index(self):
        """({insertable names}, {lower-cased card title: card}) of all wildcard files."""
        index = set(self.txt_lookup) | set(self.csv_lookup)
        entries = {}
        for file_key, full_path in self.yaml_lookup.items():
            if file_key == 'globals':
                continue
            try:
                data, _flat = load_yaml(full_path)
            except OSError as e:
                print(f"[AB Wildcard] can't read {full_path}: {e}")
                continue
            if self.is_umi_format(data):
                for title, card in data.items():
                    index.add(str(title))
                    # Index ALL cards by title (not only tagged ones) so they
                    # resolve via __Card Title__.
                    if isinstance(card, dict):
                        entries[str(title).lower()] = self.process_yaml_entry(str(title), card)
            else:
                for k in flatten_yaml(data):
                    index.add(f"{file_key}/{k}")
        return index, entries

    def load_globals(self):
        """Loads globals.yaml from ALL detected paths and merges them."""
        merged_globals = {}
        
        for location in self.wildcard_locations:
            for ext in YAML_EXTENSIONS:
                global_path = os.path.join(location, 'globals' + ext)
                if not os.path.exists(global_path):
                    continue
                try:
                    data, _flat = load_yaml(global_path)
                except OSError as e:
                    print(f"[AB Wildcard] can't read {global_path}: {e}")
                    continue
                if isinstance(data, dict):  # later folders overwrite earlier ones
                    merged_globals.update({str(k): str(v) for k, v in data.items()})
                    
        return merged_globals

    def process_yaml_entry(self, title, entry_data):
        """A card's fields. Field names in any case; one text instead of a list is fine."""
        fields = {str(k).strip().lower(): v for k, v in entry_data.items()}
        tags = fields.get('tags')
        if isinstance(tags, str):
            tags = tags.split(',')
        return {
            'title': title,
            'description': next(iter(as_list(fields.get('description'))), None),
            'prompts': as_list(fields.get('prompts')),
            'prefixes': as_list(fields.get('prefix')),
            'suffixes': as_list(fields.get('suffix')),
            'tags': [t.lower().strip() for t in as_list(tags)],
        }

    def is_umi_format(self, data):
        """
        Determines if the YAML file follows the Umi 'Card' structure.
        Criteria: The data is a dictionary, and at least one of its values 
        is a dictionary containing a 'Prompts' key (case-insensitive).
        """
        if not isinstance(data, dict):
            return False
        
        # We iterate through the top-level keys (Card Titles)
        for key, value in data.items():
            if isinstance(value, dict):
                # Check keys case-insensitively for 'prompts'
                keys_lower = {str(k).strip().lower() for k in value}
                if 'prompts' in keys_lower:
                    return True
        return False

    def load_tags(self, requested_tag, verbose=False):
        # Fix: Handle Global Index Request for Tag Aggregation
        if requested_tag == ALL_KEY:
            self.build_index() # Ensure we have data
            return self.yaml_entries

        # Build the card index on THIS instance before resolving — even on a
        # GLOBAL_CACHE hit. Otherwise get_entry_details() (used to turn a card
        # title into its prompt and to apply Prefix/Suffix) sees an empty
        # yaml_entries and the card falls back to its literal title.
        self.build_index()

        if requested_tag in GLOBAL_CACHE:
            return GLOBAL_CACHE[requested_tag]
        
        lower_tag = requested_tag.lower()
        
        # 1. Try TXT files
        if lower_tag in self.txt_lookup:
            lines = read_file_lines(io.StringIO(read_text(self.txt_lookup[lower_tag])))
            GLOBAL_CACHE[requested_tag] = lines
            return lines
        
        # 2. Try CSV files
        if lower_tag in self.csv_lookup:
            rows = list(csv.DictReader(io.StringIO(read_text(self.csv_lookup[lower_tag]))))
            for row in rows:
                row.pop(None, None)  # cells beyond the header
            GLOBAL_CACHE[requested_tag] = rows
            return rows

        # 3. YAML Handling (Branching Path)
        parts = lower_tag.split('/')
        found_file = None
        key_suffix = ""

        if lower_tag in self.yaml_lookup:
            found_file = self.yaml_lookup[lower_tag]
        else:
            for i in range(len(parts) - 1, 0, -1):
                potential_file = "/".join(parts[:i])
                potential_key = "/".join(parts[i:])
                if potential_file in self.yaml_lookup:
                    found_file = self.yaml_lookup[potential_file]
                    key_suffix = potential_key
                    break
        
        if found_file:
            data, flat = load_yaml(found_file)
            if self.is_umi_format(data):
                # Cards: __file/Card Title__
                for title, card in data.items():
                    if key_suffix and str(title).lower() == key_suffix and isinstance(card, dict):
                        prompts = self.process_yaml_entry(str(title), card)['prompts']
                        GLOBAL_CACHE[requested_tag] = prompts
                        return prompts
                return []
            if key_suffix:
                lines = flat.get(key_suffix, [])
                if lines:
                    GLOBAL_CACHE[requested_tag] = lines
                return lines
            # The file itself: every line in it
            return [line for lines in flat.values() for line in lines]

        # 4. Direct Umi card lookup by title (e.g. __Iron Knight__).
        #    Cards are indexed by title in build_index; returning the title lets
        #    the standard card machinery pick a prompt AND apply Prefix/Suffix.
        self.build_index()
        if lower_tag in self.yaml_entries:
            title = self.yaml_entries[lower_tag]['title']
            GLOBAL_CACHE[requested_tag] = [title]
            return [title]

        return []

    def get_glob_matches(self, pattern):
        self.build_index()
        return fnmatch.filter(sorted(self.files_index), pattern)  # a set has no stable order

    def get_entry_details(self, title):
        if not title:
            return None
        key = title.lower()
        # Ensure the index is built (e.g. when reached after a GLOBAL_CACHE hit).
        if key not in self.yaml_entries:
            self.build_index()
        return self.yaml_entries.get(key)

class TagSelector:
    def __init__(self, tag_loader, options):
        self.tag_loader = tag_loader
        self.previously_selected_tags = {}
        self.used_values = {}
        self.selected_options = options.get('selected_options', {})
        self.verbose = options.get('verbose', False)
        self.global_seed = options.get('seed', 0)
        self.sequence = options.get('sequence') or SequenceContext(self.global_seed)
        self.seeded_values = {}
        self.processing_stack = set()
        self.resolved_seeds = {}
        self.picked_cards = []  # number in a card mark -> card
        self.variables = {} 
        self.evaluator = SafeLogicEvaluator()

    def update_variables(self, variables):
        self.variables = variables

    def clear_seeded_values(self):
        self.seeded_values = {}
        self.resolved_seeds = {}
        self.processing_stack.clear()
        self.picked_cards.clear()

    def mark_card(self, text, card):
        """text plus an invisible mark, so that Prefix and Suffix are added only if this
        text makes it into the finished prompt (not from an [if] branch or an option
        that was dropped)."""
        self.picked_cards.append(card)
        return f"{strip_inline_comment(str(text or ''))}\ue000{len(self.picked_cards) - 1}\ue001"

    def evaluate_criteria(self, criteria_str, candidate_tags):
        """
        Evaluates a logic string (e.g. "red OR (blue AND NOT green)") 
        against a set/list of candidate tags.
        """
        # 1. Pre-process Legacy Syntax
        clean_criteria = criteria_str.replace(',', ' AND ')
        clean_criteria = re.sub(r'(^|\s)--', r' NOT ', clean_criteria)
        
        # 2. Tokenize logic
        ops = {'AND': 'and', 'OR': 'or', 'NOT': 'not', 'XOR': '!='}
        tokens = re.split(r'(\(|\)|\bAND\b|\bOR\b|\bNOT\b|\bXOR\b)', clean_criteria, flags=re.IGNORECASE)
        
        expression_tokens = []
        # Whole-tag comparison: a substring test made "male" match "female".
        candidate_set = {str(t).strip().lower() for t in candidate_tags}

        for token in tokens:
            token = token.strip()
            if not token: continue
            
            upper_token = token.upper()
            if upper_token in ops:
                expression_tokens.append(upper_token) # Normalize to uppercase for evaluator
            elif token in ('(', ')'):
                expression_tokens.append(token)
            else:
                # $type=fire, $type!=fire
                if '=' in token:
                    expression_tokens.append(str(compare(token, self.variables)))

                # Standard Variable Resolution (e.g. $type)
                elif token.startswith('$') and token[1:] in self.variables:
                    token_val = strip_marks(str(self.variables[token[1:]]))
                    exists = token_val.strip().lower() in candidate_set
                    expression_tokens.append(str(exists))
                
                # Standard Text Search
                else:
                    clean_token = token.replace('[','').replace(']','').strip()
                    exists = clean_token.lower() in candidate_set
                    expression_tokens.append(str(exists))

        return self.evaluator.evaluate(expression_tokens)

    def get_tag_choice(self, parsed_tag, tags):
        if isinstance(tags, list) and len(tags) > 0 and isinstance(tags[0], dict):
            return csv_row_to_assignments(self.sequence.rng.choice(tags))

        if not isinstance(tags, list):
            return ""
        
        seed_match = re.match(r'#([0-9|]+)\$\$(.*)', parsed_tag)
        if seed_match:
            seed_options = seed_match.group(1).split('|')
            chosen_seed = self.sequence.rng.choice(seed_options)
            
            if chosen_seed in self.seeded_values:
                selected = self.seeded_values[chosen_seed]
                return self.resolve_wildcard_recursively(selected, chosen_seed)
            
            unused = [t for t in tags if t not in self.used_values]
            selected = self.sequence.rng.choice(unused) if unused else self.sequence.rng.choice(tags)
            
            self.seeded_values[chosen_seed] = selected
            self.used_values[selected] = True
            return self.resolve_wildcard_recursively(selected, chosen_seed)

        selected = None
        if len(tags) == 1:
            selected = tags[0]
        else:
            unused = [t for t in tags if t not in self.used_values]
            selected = self.sequence.rng.choice(unused) if unused else self.sequence.rng.choice(tags)

        if selected:
            self.used_values[selected] = True
            card = self.tag_loader.get_entry_details(selected)
            if card:
                return self.mark_card(self.sequence.rng.choice(card['prompts']) if card['prompts'] else selected, card)
            if isinstance(selected, str) and '#' in selected:
                selected = selected.split('#')[0].strip()

        return selected

    def resolve_wildcard_recursively(self, value, seed_id=None):
        if value.startswith('__') and value.endswith('__'):
            nested_tag = value[2:-2]
            nested_seed = f"{seed_id}_{nested_tag}" if seed_id else None
            
            if nested_tag in self.processing_stack:
                return value
            self.processing_stack.add(nested_tag)
            
            if nested_seed and nested_seed in self.resolved_seeds:
                resolved = self.resolved_seeds[nested_seed]
            else:
                resolved = self.select(nested_tag)
                if resolved is None:  # no such wildcard: stays as typed
                    resolved = value
                if nested_seed:
                    self.resolved_seeds[nested_seed] = resolved
            
            self.processing_stack.remove(nested_tag)
            return resolved
        return value

    def get_tag_group_choice(self, parsed_tag, criteria_str, tags):
        if not isinstance(tags, dict):
            return ""
        
        candidates = []
        for title, entry_data in tags.items():
            candidate_tags = []
            if isinstance(entry_data, dict):
                candidate_tags = entry_data.get('tags', [])
            elif isinstance(entry_data, (list, set)):
                candidate_tags = list(entry_data)
            
            if self.evaluate_criteria(criteria_str, candidate_tags):
                candidates.append(title)

        if candidates:
            seed_match = re.match(r'#([0-9|]+)\$\$(.*)', parsed_tag)
            seed_id = seed_match.group(1) if seed_match else None
            
            selected_title = self.sequence.rng.choice(candidates)
            if seed_id and seed_id in self.seeded_values:
                selected_title = self.seeded_values[seed_id]
            elif seed_id:
                self.seeded_values[seed_id] = selected_title
                
            card = self.tag_loader.get_entry_details(selected_title)
            if card:
                text = self.sequence.rng.choice(card['prompts']) if card['prompts'] else selected_title
                return self.mark_card(self.resolve_wildcard_recursively(text, seed_id), card)
            return self.resolve_wildcard_recursively(selected_title, seed_id)
        return ""

    def select(self, tag, groups=None):
        self.previously_selected_tags.setdefault(tag, 0)
        if self.previously_selected_tags.get(tag) > 500:
            return f"LOOP_ERROR({tag})"
        
        self.previously_selected_tags[tag] += 1
        parsed_tag = parse_tag(tag)
        
        # --- GLOB MATCHING ---
        if '*' in parsed_tag or '?' in parsed_tag:
            matches = self.tag_loader.get_glob_matches(parsed_tag)
            if matches:
                self.sequence.rng.shuffle(matches)
                for selected_key in matches:
                    result = self.select(selected_key, groups)
                    if result and str(result).strip():
                        return result
            return ""

        seq_mode = None
        if parsed_tag[:1] in ('~', '@', '!'):
            seq_mode = parsed_tag[0]
            parsed_tag = parsed_tag[1:]

        if '$$' in parsed_tag and not parsed_tag.startswith('#'):
            range_part, file_part = parsed_tag.split('$$', 1)
            if any(c.isdigit() for c in range_part) or '-' in range_part:
                tags = self.tag_loader.load_tags(file_part, self.verbose)
                if isinstance(tags, list):
                    if seq_mode and tags and isinstance(tags[0], dict):  # csv: one row per run
                        return csv_row_to_assignments(tags[self.sequence.pick_index(seq_mode, len(tags), file_part.lower())])
                    if seq_mode and tags:
                        count = self.sequence.window_count(range_part, len(tags))
                        picked = [self._clean_seq_item(tags[i]) for i in self.sequence.window(len(tags), count, seq_mode, file_part.lower())]
                        return ", ".join(picked)
                    return process_wildcard_range(parsed_tag, tags, self.sequence.rng)

        if parsed_tag.startswith('#'):
            if '$$' not in parsed_tag:
                return None  # <#7> without a wildcard: not a token, stays as typed
            tags = self.tag_loader.load_tags(parsed_tag.split('$$')[1], self.verbose)
            if isinstance(tags, list):
                return self.get_tag_choice(parsed_tag, tags)

        tags = self.tag_loader.load_tags(parsed_tag, self.verbose)
        
        if seq_mode and isinstance(tags, list) and tags:
            idx = self.sequence.pick_index(seq_mode, len(tags), parsed_tag.lower())
            selected = tags[idx]
            if isinstance(selected, dict):
                 return csv_row_to_assignments(selected)
            selected = self._clean_seq_item(selected)
            return self.resolve_wildcard_recursively(selected, self.global_seed)

        # No tags loaded -> not a wildcard; None keeps the token literal
        # (e.g. <lora:name:0.8> must survive instead of collapsing to "").
        if groups and tags:
            return self.get_tag_group_choice(parsed_tag, groups, tags)
        if tags:
            return self.get_tag_choice(parsed_tag, tags)
        
        return None 

    @staticmethod
    def _clean_seq_item(item):
        if isinstance(item, dict):
            return csv_row_to_assignments(item)
        item = str(item)
        if '#' in item:
            item = item.split('#')[0].strip()
        return item

    def get_prefixes_and_suffixes(self, prompt, done):
        """Affixes of the cards whose text is in the finished prompt, once per card.
        `done`: titles of the cards that have theirs already; the new ones are added."""
        cards = {}
        for number in sorted({int(n) for n in CARD_MARK_RE.findall(prompt)}):
            card = self.picked_cards[number]
            if card['title'] not in done:
                cards.setdefault(card['title'], card)
        done.update(cards)
        return {
            'prefixes': [p for c in cards.values() for p in c['prefixes']],
            'suffixes': [x for c in cards.values() for x in c['suffixes']],
        }

class TagReplacer:
    def __init__(self, tag_selector):
        self.tag_selector = tag_selector
        # <lora:…> is matched first and stays as it is, whatever its name holds. A "<" opens a
        # token only if its ">" comes before another "<" or "__": in "I <3 you, __color__" it is text.
        self.wildcard_regex = re.compile(
            r'<(?:lora|lyco):[^<>\n]*>|(?:__(?P<file>.*?)(?:__|>)|<(?P<angle>(?:(?!__)[^<>\n])*)>)', re.IGNORECASE)
        self.clean_regex = re.compile(r'\[clean:(.*?)\]', re.IGNORECASE)
        self.shuffle_regex = re.compile(r'\[shuffle:(.*?)\]', re.IGNORECASE)

    def replace_wildcard(self, matches):
        match = matches['file'] if matches['file'] is not None else matches['angle']
        if match is None:  # <lora:…>
            return matches.group(0)
        match = strip_marks(match)
        if matches['angle'] and re.search(r'[*?]', match) and not re.search(r'[:\[]', match) \
                and not self.tag_selector.tag_loader.get_glob_matches(parse_tag(match)):
            return matches.group(0)  # "1 < 2 * 3 > 4" is no file pattern
        if not match:
            return ""
        
        if ':' in match:
            scope, opts = match.split(':', 1)
            if opts.strip():
                 selected = self.tag_selector.select(scope, opts)
            else:
                 selected = self.tag_selector.select(scope)
        else:
            opts_regexp = re.findall(r'(?<=\[)(.*?)(?=\])', match)
            if opts_regexp:
                selected = self.tag_selector.select(ALL_KEY, ",".join(opts_regexp))
            else:
                selected = self.tag_selector.select(match)
        
        if selected is not None:
            if isinstance(selected, str):
                selected = strip_inline_comment(selected)
            return self.tag_selector.sequence.tag_decks(str(selected))
            
        return matches.group(0)

    def replace_functions(self, prompt):
        def _shuffle(match):
            content = match.group(1)
            items = [x.strip() for x in content.split(',')]
            self.tag_selector.sequence.rng.shuffle(items)
            return ", ".join(items)
        
        def _clean(match):
            content = match.group(1)
            content = re.sub(r'\s+', ' ', content)
            content = re.sub(r',(?:\s*,)+', ',', content)
            content = content.replace(' ,', ',')
            return content.strip(', ')

        p = self.shuffle_regex.sub(_shuffle, prompt)
        p = self.clean_regex.sub(_clean, p)
        return p

    def replace(self, prompt):
        p = self.wildcard_regex.sub(self.replace_wildcard, prompt)
        count = 0
        while p != prompt and count < 10:
            prompt = p
            p = self.wildcard_regex.sub(self.replace_wildcard, prompt)
            count += 1
        p = self.replace_functions(p)
        return p

class DynamicPromptReplacer:
    def __init__(self, seed, sequence=None):
        self.seed = seed
        self.sequence = sequence or SequenceContext(seed)

    def find_innermost_braces(self, text):
        """
        Find the position of the innermost {...} block.
        Returns (start, end, content) or None if no braces found.
        """
        depth = 0
        start = -1
        innermost_start = -1
        innermost_end = -1
        max_depth = 0
        
        for i, char in enumerate(text):
            if char == '{':
                if depth == 0:
                    start = i
                depth += 1
                if depth > max_depth:
                    max_depth = depth
                    innermost_start = i
            elif char == '}':
                if depth > 0:
                    depth -= 1
                    if depth == max_depth - 1:
                        innermost_end = i
                        # Found an innermost block
                        content = text[innermost_start + 1:innermost_end]
                        return (innermost_start, innermost_end + 1, content)
        
        # If no nested braces, find first simple block
        depth = 0
        for i, char in enumerate(text):
            if char == '{':
                start = i
                depth += 1
            elif char == '}' and depth > 0:
                depth -= 1
                if depth == 0:
                    content = text[start + 1:i]
                    return (start, i + 1, content)
        
        return None

    def weighted_choice(self, content):
        """{5::red|3::blue|green}: options without a weight have weight 1."""
        return ", ".join(self.weighted_sample(split_options(content), 1))

    def weighted_sample(self, variants, count):
        """Up to count different options, drawn by weight. Weight 0 is never drawn."""
        pool = [(w, item) for w, item in map(split_weight, variants) if w > 0]
        picked = []
        while pool and len(picked) < count:
            i = self.sequence.rng.choices(range(len(pool)), weights=[w for w, _ in pool])[0]
            picked.append(pool.pop(i)[1])
        return picked

    def sequential_multi(self, content, salt, mode='~'):
        """{~k$$a|b|c|d} / {~k$$ sep $$a|b|c|d}: a group of k options per run (mode ~ @ !)."""
        parts = content.split('$$')
        separator = parts[1] if len(parts) == 3 else ', '
        variants = [split_weight(s)[1] for s in split_options(parts[-1])]
        count = self.sequence.window_count(parts[0].strip(), len(variants))
        window = self.sequence.window(len(variants), count, mode, salt.split('$$')[-1])
        return separator.join(variants[i] for i in window)

    def process_content(self, content):
        """
        Process the content of a {...} block.
        Handles ~, %, $$, ::, and simple choices.
        """
        if not content:
            return ""
        
        # Sequential mode (~), combination counter (@), shuffled deck (!)
        if content[0] in ('~', '@', '!'):
            mode = content[0]
            content, salt = self.sequence.deck_salt(content[1:])
            if '$$' in content:
                return self.sequential_multi(content, salt, mode)
            variants = [split_weight(s)[1] for s in split_options(content)]  # weights mean nothing here
            return variants[self.sequence.pick_index(mode, len(variants), salt)]

        # Weighted selection (::)
        if '::' in content and '$$' not in content:
            return self.weighted_choice(content)

        # Probability (%)
        if '%' in content and '$$' not in content and '::' not in content:
            parts = content.split('%', 1)
            try:
                chance = float(parts[0])
                options = split_options(parts[1])
                if self.sequence.rng.random() * 100 < chance:
                    return options[0]
                elif len(options) > 1:
                    return self.sequence.rng.choice(options[1:])
                else:
                    return ""
            except ValueError:
                pass

        # Multi-select with optional custom separator ($$)
        if '$$' in content:
            parts = content.split('$$')
            range_str = parts[0].strip()
            separator = ', '  # default separator
            variants_str = parts[-1]
            
            # If 3 parts, middle part is custom separator
            if len(parts) == 3:
                separator = parts[1]
            
            variants = [s.strip() for s in split_options(variants_str)]
            low, high = parse_wildcard_range(range_str, len(variants))
            count = self.sequence.rng.randint(low, high)
            if count <= 0:
                return ""
            if any(WEIGHT_RE.match(v) for v in variants):
                return separator.join(self.weighted_sample(variants, count))
            selected = self.sequence.rng.sample(variants, min(count, len(variants)))
            return separator.join(selected)

        # Simple random choice
        return self.sequence.rng.choice([s.strip() for s in split_options(content)])

    def replace(self, template):
        """
        Recursively process from innermost braces outward.
        This allows arbitrary nesting depth.
        """
        if not template:
            return ""
        
        # Maximum iterations to prevent infinite loops
        max_iterations = 1000
        iteration = 0
        
        while iteration < max_iterations:
            result = self.find_innermost_braces(template)
            if result is None:
                # No more braces to process
                break
            
            start, end, content = result
            replacement = self.process_content(content)
            template = template[:start] + replacement + template[end:]
            iteration += 1
        
        return template

class ConditionalReplacer:
    def __init__(self):
        self.evaluator = SafeLogicEvaluator()

    def evaluate_logic(self, condition, context, variables=None):
        if variables is None: variables = {}
        
        ops = {'AND': 'and', 'OR': 'or', 'NOT': 'not', 'XOR': '!='}
        tokens = re.split(r'(\(|\)|\bAND\b|\bOR\b|\bNOT\b|\bXOR\b)', condition, flags=re.IGNORECASE)
        expression_tokens = []
        
        for token in tokens:
            token = token.strip()
            if not token: continue
            upper_token = token.upper()
            if upper_token in ops:
                expression_tokens.append(upper_token)
            elif token in ('(', ')'):
                expression_tokens.append(token)
            else:
                # $char=robot, $char!=robot
                if '=' in token:
                    expression_tokens.append(str(compare(token, variables)))
                
                # FIX: Handle Boolean Variable Check ($is_robot)
                elif token.startswith('$'):
                    var_name = token[1:]
                    val = strip_marks(str(variables.get(var_name, '')))
                    # Truthy check (string "false" or "0" becomes False)
                    is_true = bool(val) and val.lower() not in ['false', '0', 'no']
                    expression_tokens.append(str(is_true))
                    
                else:
                    expression_tokens.append(str(has_words(context, token)))
        
        return self.evaluator.evaluate(expression_tokens)

    def replace(self, prompt, variables):
        """Resolve [if …] blocks from the left, outer before inner. A word condition looks at
        the text outside of all blocks still open, so a block can't find its word in another
        block's condition or branches."""
        while True:
            blocks = if_blocks(prompt)
            if not blocks:
                return prompt
            start, end, condition, yes, no = blocks[0]
            outside, pos = [], 0
            for b_start, b_end, *_ in blocks:
                outside.append(prompt[pos:b_start])
                pos = b_end
            context = strip_marks(" ".join(outside + [prompt[pos:]]))
            chosen = yes if self.evaluate_logic(condition, context, variables) else no
            prompt = prompt[:start] + chosen + prompt[end:]

class VariableReplacer:
    def __init__(self):
        # One line each: an empty value ("$a =") must not reach into the next line
        self.assign_regex = re.compile(r'^\$(\w+)[^\S\n]*=[^\S\n]*(.*?)$', re.MULTILINE)
        # Not after another "$": in {2$$red|blue} and __2$$colors__ the name is no variable
        self.use_regex = re.compile(r'(?<!\$)\$(\w+)((?:\.[a-zA-Z_]+)*)')
        # Same head shape as ConditionalReplacer.regex: "[if <condition> :"
        self.if_head_regex = re.compile(r'\[if\s+[^:|\]]+?\s*:', re.IGNORECASE)
        self.variables = {}

    def load_globals(self, globals_dict):
        self.variables.update(globals_dict)

    def store_variables(self, text, tag_replacer, dynamic_replacer):
        def _replace_assign(match):
            var_name = match.group(1)
            raw_value = match.group(2).strip() # Strip whitespace from captured value
            
            resolved_value = raw_value
            for _ in range(10): 
                prev_value = resolved_value
                resolved_value = self.replace_variables(resolved_value)
                resolved_value = tag_replacer.replace(resolved_value)
                resolved_value = dynamic_replacer.replace(resolved_value)
                if prev_value == resolved_value:
                    break
            
            self.variables[var_name] = resolved_value
            return "" 
        text = self.assign_regex.sub(_replace_assign, text)
        # "$a = $b" above "$b = red", or in globals.yaml: fill in what is known by now
        for _ in range(10):
            changed = False
            for name, value in self.variables.items():
                if '$' in value and name not in self.use_names(value):
                    filled = self.replace_variables(value)
                    changed |= filled != value
                    self.variables[name] = filled
            if not changed:
                break
        return text

    def split_name(self, word):
        """(variable, text right behind it). Chinese and Japanese put no space after a name:
        "$color的" is $color plus a character, unless a variable $color的 exists."""
        if word not in self.variables:
            short = re.match(r'[A-Za-z0-9_]*', word).group(0)
            if short in self.variables:
                return short, word[len(short):]
        return word, ""

    def use_names(self, text):
        return {self.split_name(m.group(1))[0] for m in self.use_regex.finditer(text)}

    def replace_variables(self, text):
        def _replace_use(match):
            var_name, behind = self.split_name(match.group(1))
            methods_str = match.group(2) 
            
            value = self.variables.get(var_name)
            if value is None:
                return match.group(0)
            if behind:
                return value + behind + methods_str
            
            if methods_str:
                methods = methods_str.split('.')[1:]
                for method in methods:
                    if method == 'clean':
                        value = value.replace('_', ' ').replace('-', ' ')
                    elif method == 'upper':
                        value = value.upper()
                    elif method == 'lower':
                        value = value.lower()
                    elif method == 'title':
                        value = value.title()
                    elif method == 'capitalize':
                        value = value.capitalize()
                        
            return value
            
        # Leave the condition head of "[if $var : ...]" alone: ConditionalReplacer
        # checks the variable itself, and substituting its value first turned the
        # check into a text search that only passed if the value appeared elsewhere.
        out, last = [], 0
        for m in self.if_head_regex.finditer(text):
            out.append(self.use_regex.sub(_replace_use, text[last:m.start()]))
            out.append(m.group(0))
            last = m.end()
        out.append(self.use_regex.sub(_replace_use, text[last:]))
        return "".join(out)

# ==============================================================================
# NODE DEFINITION
# ==============================================================================

class ABWildcardNode:
    def __init__(self):
        self.loaded = False

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": False,
                        "tooltip": "Prompt text with __wildcard__ and {a|b} syntax",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xffffffffffffffff,
                        "tooltip": "RNG seed for reproducible wildcard expansion",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "raw")
    OUTPUT_TOOLTIPS = (
        "The expanded prompt",
        "The prompt exactly as typed, nothing expanded or removed: to AB Wildcard Extract",
    )
    FUNCTION = "execute"
    CATEGORY = "AB/Text"
    SEARCH_ALIASES = ["wildcard", "dynamic prompt", "random prompt", "prompt variables", "__wildcard__"]
    COLOR = "#322947"
    DESCRIPTION = (
        "Expands wildcards, weight syntax, and dynamic prompt options into a "
        "final prompt string. Supports autocomplete in the UI."
    )

    # --- SAFETY HELPER ---
    def get_val(self, kwargs, key, default, value_type=None):
        val = kwargs.get(key, default)
        
        # Handle None explicitly (optional inputs can be None)
        if val is None:
            return default
        
        # Type enforcement
        if value_type and not isinstance(val, value_type):
            try:
                if value_type == int:
                    return int(val)
                if value_type == float:
                    return float(val)
                if value_type == str:
                    return str(val)
            except (ValueError, TypeError):
                return default
        
        return val

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Wildcard files can change on disk while text and seed stay the same:
        # without this ComfyUI reuses the old result.
        return wildcard_fingerprint()

    def execute(self, **kwargs):
        text, raw = self.process(**kwargs)
        return {"ui": {"ab_text": [text]}, "result": (text, raw)}  # the node shows it (js/ab_preview.js)

    def process(self, **kwargs):
        drop_stale_caches()
        # 1. EXTRACT INPUTS SAFELY (CRASH PROOFING)
        text = self.get_val(kwargs, "text", "", str)
        seed = self.get_val(kwargs, "seed", 0, int)
        raw = text

        # ============================================================
        # CORE PROCESSING
        # ============================================================
        
        # Strip comments
        protected_text = loras.protect_hashes(text, '___AB_LORA_HASH___')
        protected_text = protected_text.replace('__#', '___UMI_HASH_PROTECT___').replace('<#', '<___UMI_HASH_PROTECT___')
        clean_lines = []
        for line in protected_text.splitlines():
            if '//' in line:
                line = line.split('//')[0]
            if '#' in line:
                line = line.split('#')[0]
            line = line.strip()
            if line:
                clean_lines.append(line)
        
        text = "\n".join(clean_lines)
        # "<" variant first: the bare marker below would otherwise swallow it.
        # "__#" is restored with its underscores (they were lost before, issue #7).
        text = text.replace('<___UMI_HASH_PROTECT___', '<#').replace('___UMI_HASH_PROTECT___', '__#').replace('___AB_LORA_HASH___', '#')

        sequence = SequenceContext(seed)
        
        options = {
            'verbose': False, 
            'seed': seed,
            'ignore_paths': True,
            'sequence': sequence,
        }

        # Fix: Get all paths instead of just the internal one
        all_wildcard_paths = get_all_wildcard_paths()
        tag_loader = TagLoader(all_wildcard_paths, options)
        
        tag_selector = TagSelector(tag_loader, options)
        tag_replacer = TagReplacer(tag_selector)
        dynamic_replacer = DynamicPromptReplacer(seed, sequence)
        conditional_replacer = ConditionalReplacer()
        variable_replacer = VariableReplacer()

        globals_dict = tag_loader.load_globals()
        variable_replacer.load_globals(globals_dict)

        def resolve(prompt):
            previous_prompt = ""
            iterations = 0
            prompt = sequence.tag_decks(prompt)
            while previous_prompt != prompt and iterations < 50:
                previous_prompt = prompt
                prompt = variable_replacer.store_variables(prompt, tag_replacer, dynamic_replacer)
                tag_selector.update_variables(variable_replacer.variables)
                prompt = variable_replacer.replace_variables(prompt)
                prompt = tag_replacer.replace(prompt)
                prompt = dynamic_replacer.replace(prompt)
                iterations += 1
            return prompt

        tag_selector.clear_seeded_values()
        # Share the live dict up front: an assignment like "$b = <[ $a and Shade]>"
        # is resolved inside store_variables, before the loop body syncs it.
        tag_selector.update_variables(variable_replacer.variables)

        prompt = conditional_replacer.replace(resolve(text), variable_replacer.variables)

        # Prefix and Suffix of the cards in the prompt. They can hold syntax too, and an [if word]
        # in them looks at the whole prompt. A card picked in one brings its own: next round.
        done = set()
        while True:
            additions = tag_selector.get_prefixes_and_suffixes(prompt, done)
            if not additions['prefixes'] and not additions['suffixes']:
                break
            parts = [resolve(str(p)) for p in additions['prefixes']] + [prompt]
            parts += [resolve(str(s)) for s in additions['suffixes']]
            prompt = conditional_replacer.replace(", ".join(parts), variable_replacer.variables)
        prompt = strip_marks(prompt)

        # Clean up formatting
        prompt = re.sub(r',(?:\s*,)+', ',', prompt)
        prompt = re.sub(r'\s+', ' ', prompt).strip(' ,')

        return (prompt, raw)

# ==============================================================================
# API ENDPOINTS
# ==============================================================================

def _lora_files():
    """LoRA files (relative paths) for autocomplete; empty when ComfyUI has no loras folder."""
    try:
        return loras.file_list_for_api(folder_paths.get_filename_list("loras"))
    except Exception:
        return []

def _global_names(loader):
    """Names (not values) of the variables globals.yaml defines, for the frontend."""
    return sorted(loader.load_globals())

def _search_lines(loader, token):
    """Searchable text lines of one insertable token (card fields or file lines)."""
    card = loader.yaml_entries.get(token.lower())
    if card:
        desc = card.get('description')
        return [str(x) for x in card['prompts']] + ([str(desc)] if desc else []) + list(card['tags'])
    lines = []
    for item in loader.load_tags(token):
        # csv rows come back as dicts: every cell is searchable
        lines.append(", ".join(str(v) for v in item.values() if v) if isinstance(item, dict) else str(item))
    return lines

def search_wildcards(loader, query, limit=50):
    """One result per token whose name or content contains `query` (case-insensitive).

    Name matches first, then content matches, each alphabetical. `more` counts
    the matching lines after the one shown as `preview`.
    """
    q = (query or "").strip().lower()
    if len(q) < 2:
        return []
    loader.build_index()
    by_name, by_content = [], []
    for token in sorted(loader.files_index, key=str.lower):
        lines = _search_lines(loader, token)
        hits = [ln for ln in lines if q in ln.lower()]
        name = q in token.lower()
        if not (name or hits):
            continue
        shown = hits[0] if hits else (lines[0] if lines else "")
        (by_name if name else by_content).append({
            "token": token,
            "kind": "card" if token.lower() in loader.yaml_entries else "file",
            "preview": shown,
            "more": max(len(hits) - 1, 0),
        })
    return (by_name + by_content)[:limit]

def _loader():
    drop_stale_caches()
    return TagLoader(get_all_wildcard_paths(), {'ignore_paths': True, 'verbose': False})

def _names():
    """Everything the editor suggests and checks names against."""
    loader = _loader()
    loader.build_index()
    return {
        "wildcards": sorted(loader.files_index),
        "tags": sorted({t for e in loader.yaml_entries.values() for t in e.get('tags', [])}),
        "globals": _global_names(loader),
        "loras": _lora_files(),
    }

PREVIEW_MAX = 100

def preview_prompts(text, seeds):
    """What the node gives for this text, one result per seed."""
    node = ABWildcardNode()
    return [node.process(text=text, seed=seed)[0] for seed in seeds[:PREVIEW_MAX]]

# Reading many files takes a while: in a worker thread, so ComfyUI's server keeps answering.

@server.PromptServer.instance.routes.get("/ab_wildcard/search")
async def search_route(request):
    results = await asyncio.to_thread(lambda: search_wildcards(_loader(), request.query.get("q", "")))
    return web.json_response({"results": results})

@server.PromptServer.instance.routes.get("/ab_wildcard/wildcards")
async def get_wildcards(request):
    return web.json_response(await asyncio.to_thread(_names))

@server.PromptServer.instance.routes.post("/ab_wildcard/preview")
async def preview_route(request):
    """{"text": "…", "seeds": [1, 2]} -> {"results": ["…", "…"]}. Nothing is queued."""
    try:
        body = await request.json()
        text, seeds = body["text"], body["seeds"]
        if not isinstance(text, str) or not isinstance(seeds, list) or not all(type(s) is int for s in seeds):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return web.json_response({"error": "expected {\"text\": string, \"seeds\": [integers]}"}, status=400)
    return web.json_response({"results": await asyncio.to_thread(preview_prompts, text, seeds)})

@server.PromptServer.instance.routes.post("/ab_wildcard/refresh")
async def refresh_wildcards(request):
    """Refreshes the global cache and returns the new list."""
    clear_caches()
    names = await asyncio.to_thread(_names)
    return web.json_response({"status": "success", "count": len(names["wildcards"]), **names})
