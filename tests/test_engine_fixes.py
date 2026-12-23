"""Regression tests for the 1.14.0 engine fixes. Each one failed on 1.13.0."""
import asyncio
import os
import subprocess
import sys

import pytest

import folder_paths
import nodes
import ops

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(text, seed=1):
    return nodes.ABWildcardNode().process(text=text, seed=seed)[0]


@pytest.fixture
def wc(tmp_path, monkeypatch):
    """write(name, content) into ComfyUI/wildcards of an empty ComfyUI."""
    monkeypatch.setattr(folder_paths, "base_path", str(tmp_path))
    monkeypatch.setattr(nodes, "_LAST_FINGERPRINT", None)
    nodes.clear_caches()

    def write(name, content):
        path = tmp_path / "wildcards" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf8"))
        return path

    yield write
    nodes.clear_caches()


CARDS = """
Knightx:
  Prompts: [knight]
  Tags: [kx]
  Prefix: ["<lora:iron:0.8>"]
Magex:
  Prompts: [mage]
  Tags: [mx]
  Prefix: ["<lora:ice:0.7>"]
  Suffix: snow
"""


# --- same seed, same prompt, also after a restart ---

def test_result_does_not_depend_on_the_process(wc, tmp_path):
    wc("globals.yaml", "quality: mine\n")
    wc("examples/colors.txt", "mycolor\n")
    code = (f"import sys; sys.dont_write_bytecode = True; sys.path.insert(0, {os.path.join(ROOT, 'tests')!r}); "
            f"import conftest, folder_paths; folder_paths.base_path = {str(tmp_path)!r}; import nodes; "
            "print([nodes.ABWildcardNode().process(text='$quality __examples/colors__ __*__ <[warrior]>', seed=s)[0] "
            "for s in range(5)])")
    outs = {subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": str(h)},
                           capture_output=True, text=True, check=True).stdout for h in range(4)}
    assert len(outs) == 1
    assert "mine mycolor" in outs.pop(), "your own files win over the pack's"


# --- [if …] ---

@pytest.mark.parametrize("text, expected", [
    ("a covered wagon [if red : Y | N]", "a covered wagon N"),
    ("a Red, wagon [if red : Y | N]", "a Red, wagon Y"),
    ("blue_hair [if blue : Y]", "blue_hair Y"),
    ("赤い車 [if 赤 : Y]", "赤い車 Y"),
    ("a car [if red : A] [if red : B]", "a car"),                       # not in another condition
    ("a car [if red : A] [if sun : red sky]", "a car"),                 # nor in another branch
    ("cat [if cat : dog] [if dog : wolf]", "cat dog wolf"),             # but in resolved text
    ("$a = x\n[if $a!=y : Y | N] [if $a!=x : Y | N]", "Y N"),
    ("$a = b\n{[if $a=b : X | Y]|[if $a=b : X | Y]}", "X"),
    ("$a = b\n[if $a=b : [gen spin: red] | [gen spin: blue]] end", "[gen spin: red] end"),
    ("$a = c\n[if $a=b : [gen spin: red] | [gen spin: blue]] end", "[gen spin: blue] end"),
    ("x [if x : y [ z] w", "x y [ z w"),                                # a stray [
    ("[if a : b", "[if a : b"),
])
def test_if(text, expected):
    assert run(text) == expected


# --- card prefixes and suffixes ---

def test_every_card_in_the_prompt_brings_its_affixes_once(wc):
    wc("c.yaml", CARDS)
    assert run("<[kx]> fights <[mx]>") == "<lora:iron:0.8>, <lora:ice:0.7>, knight fights mage, snow"
    assert run("<[kx]> and <[kx]>") == "<lora:iron:0.8>, knight and knight"
    assert run("$c = <[kx]>\n$c.upper $c") == "<lora:iron:0.8>, KNIGHT knight"


def test_a_dropped_card_brings_nothing(wc):
    wc("c.yaml", CARDS)
    assert run("castle [if dark : <[kx]> | ruin]") == "castle ruin"
    assert run("{0::<[kx]>|<[mx]>}") == "<lora:ice:0.7>, mage, snow"
    assert run("$c = <[kx]>\n[if $c=knight : yes]") == "yes"


# --- decks ---

@pytest.mark.parametrize("block", ["{!{x|y} a|b|c|d}", "{!__examples/colors__ a|b|c|d}"])
def test_deck_with_something_random_inside_does_not_repeat(block):
    for first in range(0, 40, 4):
        assert {run(block, s)[-1] for s in range(first, first + 4)} == set("abcd")


# --- variables ---

def test_variable_set_from_another_variable():
    assert run("$b = red\n$a = $b\n$a.upper [if $a=red : Y | N]") == "RED Y"
    assert run("$a = $b\n$b = red\n$a.upper [if $a=red : Y | N]") == "RED Y"


def test_empty_assignment_keeps_the_next_line():
    assert run("$a =\nnext") == "next"


def test_count_is_not_read_as_a_variable():
    assert set(run("$red = x\n{2$$red|blue}").split(", ")) == {"red", "blue"}


# --- choices ---

def test_weights_with_a_count():
    seen = [run("{2$$9::a|b|0::c}", s) for s in range(50)]
    assert all(set(x.split(", ")) == {"a", "b"} for x in seen)
    assert sum(x == "a, b" for x in seen) > 30
    assert run("{~3::a|b}", 0) == "a"


def test_odd_input_does_not_crash(wc):
    assert run("x {0::a|0::b}") == "x"
    assert run("{well-known$$a|b}") in ("a", "b")
    assert run("<#7> __#foo__") == "<#7> __#foo__"


def test_leftover_commas():
    assert run(", a, {|}, {|}, {|}, b, ") == "a, b"


# --- wildcard files ---

def test_csv_with_uneven_rows_and_titles(wc):
    wc("a.csv", "name,hair color,age\nBob,red\n")
    wc("b.csv", "name\nBob,extra\n")
    assert run("__a__ $name $hair_color") == "Bob red"
    assert run("__b__ $name") == "Bob"
    assert run("__2$$a__ $name") == "Bob"


def test_file_encodings(wc):
    wc("ansi.txt", "grün\n".encode("cp1252"))
    wc("bom.txt", "\ufeffgrün\n")
    wc("u16.txt", "grün\n".encode("utf-16"))
    assert run("__ansi__ __bom__ __u16__") == "grün grün grün"
    assert ops.load_lines(str(wc("bom.txt", "\ufeffgrün\n"))) == ["grün"]


def test_yml_files(wc):
    wc("moods.yml", "calm: [quiet]\n")
    wc("globals.yml", "q: best\n")
    assert run("__moods/calm__ $q") == "quiet best"


def test_one_odd_card_does_not_hide_the_others(wc):
    wc("c.yaml", "Year:\n  Prompts: [old]\n  Tags: [2024]\nNone:\n  Prompts: [n]\n  Tags:\n"
                 "Low:\n  prompts: just one text\n  tags: lowx, other\n  prefix: abc\n")
    wc("broken.yaml", "a: [1, {\n")
    assert run("<[2024]> <[lowx AND other]>") == "abc, old just one text"


def test_card_edited_between_page_load_and_first_run(wc):
    wc("c.yaml", "Q:\n  Prompts: [old]\n  Tags: [qx]\n")
    names = asyncio.run(asyncio.to_thread(nodes._names))  # what the page load does
    assert "qx" in names["tags"]
    wc("c.yaml", "Q:\n  Prompts: [newer]\n  Tags: [qx]\n")
    assert run("<[qx]>") == "newer"


def test_search_parses_a_yaml_file_once(wc, monkeypatch):
    wc("big.yaml", "".join(f"k{i}: [a{i}, b{i}]\n" for i in range(50)))
    calls, real = [], nodes.yaml.load
    monkeypatch.setattr(nodes.yaml, "load", lambda *a, **k: calls.append(1) or real(*a, **k))
    path = os.path.join(folder_paths.base_path, "wildcards")
    assert len(nodes.search_wildcards(nodes.TagLoader([path], {}), "b4")) == 11
    assert len(calls) == 1


# --- AB Wildcard Extract writes nothing a file can't express ---

def test_extract_keeps_weights_inline_and_if_blocks_whole():
    text, files, skipped = ops.extract("{2$$3::a|b} {[if x : 1 | 2]|c}")
    assert files == {"choice_1": ["[if x : 1 | 2]", "c"]}
    assert text == "{2$$3::a|b} __extracted/choice_1__"
    assert skipped == [("{2$$3::a|b}", "weighted")]
