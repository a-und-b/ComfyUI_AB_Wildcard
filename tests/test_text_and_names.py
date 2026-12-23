"""1.16.0: "<" as plain text, syntax in a card's Prefix/Suffix, letters like ö in variable names."""
import re

import pytest

import nodes
from test_engine_fixes import run, wc  # noqa: F401  (wc is a fixture)


# --- "<" that opens no token is text ---

@pytest.mark.parametrize("text, want", [
    ("I <3 you, __c__", "I <3 you, red"),
    ("I <3 you <c>", "I <3 you red"),
    ("a <__c__", "a <red"),
    ("1 < 2 * 3, __c__ > 4", "1 < 2 * 3, red > 4"),
    ("a <what? no> b, <c*>", "a <what? no> b, red"),
    ("< c >", "red"),
    ("I <3 <[tx]>, __c__", "I <3 card, red"),
    ("<unknown>, __c__", "<unknown>, red"),
    ("<c>, <1$$c>, <#7$$c>", "red, red, red"),
])
def test_text_behind_a_smaller_than_sign_is_resolved(wc, text, want):
    wc("c.txt", "red\n")
    wc("cards.yaml", "Cardx:\n  Prompts: [card]\n  Tags: [tx]\n")
    assert run(text) == want


def test_lora_tags_stay_whole(wc):
    wc("c.txt", "red\n")
    wc("b.txt", "blue\n")
    wc("lora.txt", "no\n")
    text = "<lora:my__b:1>, __c__, <lora:x__b__y:0.5:1>, <LoRA:c:1>"
    assert run(text) == text.replace("__c__", "red")


# --- syntax in Prefix and Suffix ---

def test_prefix_and_suffix_are_resolved(wc):
    wc("light.txt", "sunset\n")
    wc("globals.yaml", "quality: masterpiece\n")
    wc("cards.yaml", """
Cardx:
  Prompts: [knight]
  Tags: [tx]
  Prefix: ["$quality", "{oil|ink} painting"]
  Suffix: ["__light__", "in $place", "<lora:iron:0.8>"]
""")
    outs = {run("$place = Rome\n<[tx]>, end", s) for s in range(20)}
    assert outs == {f"masterpiece, {k} painting, knight, end, sunset, in Rome, <lora:iron:0.8>" for k in ("oil", "ink")}


def test_if_in_a_suffix_looks_at_the_whole_prompt(wc):
    wc("cards.yaml", 'Cardx:\n  Prompts: [knight]\n  Tags: [tx]\n  Suffix: ["[if night: moon | sun]"]\n')
    assert run("<[tx]> at night") == "knight at night, moon"
    assert run("<[tx]> at noon") == "knight at noon, sun"


def test_card_in_a_prefix_brings_its_own_once(wc):
    wc("cards.yaml", """
Cardx:
  Prompts: [knight]
  Tags: [tx]
  Prefix: ["<[ty]>"]
Cardy:
  Prompts: [castle]
  Tags: [ty]
  Prefix: ["<[tx]>"]
  Suffix: [fog]
""")
    assert run("<[tx]>") == "knight, castle, knight, fog"  # ends, though the cards name each other


def test_a_prefix_does_not_change_the_draws_of_the_prompt(wc):
    card = "Cardx:\n  Prompts: [k]\n  Tags: [tx]\n  Suffix: ['%s']\n"
    text = "<[tx]> {a|b|c} {~1|2|3} {@u|v} {!p|q|r} {@i|j|k}"
    wc("cards.yaml", card % "END")
    plain = [run(text, s) for s in range(30)]
    wc("cards.yaml", card % "{END|END} {@END|END}")
    nodes.clear_caches()
    assert [re.sub("END END", "END", run(text, s)) for s in range(30)] == plain


# --- variable names ---

@pytest.mark.parametrize("text, want", [
    ("$größe = klein\n$größe Haus, $größe.upper", "klein Haus, KLEIN"),
    ("$größe = klein\n[if $größe=klein: ja | nein]", "ja"),
    ("$größe = klein\n[if $größe: ja | nein]", "ja"),
    ("$颜色 = red\n$颜色 x", "red x"),
    ("$color = red\n$color的龙, $color的.upper", "red的龙, red的.upper"),  # no space behind the name
    ("$gr = x\n$größe", "xöße"),
    ("costs $5, $ö", "costs $5, $ö"),
])
def test_names_with_other_letters(wc, text, want):
    assert run(text) == want


def test_other_letters_in_globals_and_csv(wc):
    wc("globals.yaml", "stärke: hoch\n")
    wc("t.csv", "Größe,Gr,hair color\nklein,g,red\n")
    assert run("$stärke __t__ $Größe $Gr_e $Gr $hair_color") == "hoch klein klein g red"
