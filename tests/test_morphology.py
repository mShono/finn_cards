import logging
import threading

import pytest
from conftest import log_fields

from finn_cards.morphology import (
    generate_forms,
    lemmatize,
    pos_set_for_lemma,
)


@pytest.mark.parametrize(("word", "lemma"), [("kättä", "käsi"), ("töitä", "työ")])
def test_lemmatize_finds_the_dictionary_form(word, lemma):
    assert lemma in lemmatize(word)


@pytest.mark.parametrize(
    ("word", "lemmas"),
    [
        ("xyzquu", []),
        # bug: reading.split("+", 1)[0] on a Cmp# reading
        # ("auto+N+Sg+Nom+Cmp#talli+N+Sg+Ine") returned just "auto", not the
        # word's real lemma "autotalli".
        ("autotallissa", ["autotalli"]),
        # "keittiöpöytä" has no lexicalized whole-word FST entry at all, only
        # the Cmp# split - the old code returned "keittiö" (wrong) here, not
        # merely a lesser-evil duplicate like in the autotalli case.
        ("keittiöpöydässä", ["keittiöpöytä"]),
    ],
)
def test_lemmatize_unknown_and_compound_words(word, lemmas):
    assert lemmatize(word) == lemmas


# --- pos_set_for_lemma --------------------------------------------------------
#
# The point of every test here: pos_set_for_lemma() answers "what can this
# lemma be", not "what can this string be". The two differ exactly when a
# string also happens to be some other lemma's inflected form,
# which is where generate_forms() used to be handed a part of speech that
# produced nothing.


@pytest.mark.parametrize(
    ("lemma", "pos_set"),
    [
        # "tuli" analyzes as tulla+V+Act+Ind+Prt+Sg3 ("he came") *and* as
        # tuli+N+Sg+Nom ("fire"). The verb reading belongs to the lemma
        # "tulla", so it must not end up in the lemma "tuli"'s own set.
        ("tuli", {"substantiivi"}),
        # Five of "voi"'s eight readings are forms of the verb "voida"; the
        # rest are the lemma "voi" itself (butter / particle / interjection).
        ("voi", {"substantiivi", "partikkeli", "interjektio"}),
        # "kuusi" analyzes as kuu+N+...+PxSg2 ("your moon") beside its own
        # two readings. Only the latter say anything about the lemma
        # "kuusi", and both of them are real - a set, not a pick.
        ("kuusi", {"substantiivi", "numeraali"}),
        # "hakea" is both the verb "to fetch" and a noun. Nothing in the FST
        # ranks them (both readings carry weight 0.0), so both stay and the
        # choice belongs to whoever has the sentence.
        ("hakea", {"verbi", "substantiivi"}),
        # "+A" is a substring of "+Adv" - tags must match whole, or every
        # adjective would look like an adverb too.
        ("kissa", {"substantiivi"}),
        ("lyhyt", {"adjektiivi"}),
        ("xyzquu", set()),
        # "sinivalkoinen" has a Cmp# reading whose first component "sini" is
        # a noun, but the lexicalized whole-word reading says adjective and
        # wins. Taking the class from every reading gave both.
        ("sinivalkoinen", {"adjektiivi"}),
        # "keittiöpöytä" has only the Cmp# split - the compound's class is
        # its head's ("pöytä"), not its modifier's.
        ("keittiöpöytä", {"substantiivi"}),
    ],
)
def test_pos_set_for_lemma(lemma, pos_set):
    assert pos_set_for_lemma(lemma) == pos_set


def test_the_other_lemmas_readings_are_really_there():
    """Guards the guard: "tuli" and "voi" really are forms of tulla and
    voida, so the sets above prove those readings were dropped."""
    assert "tulla" in lemmatize("tuli")
    assert "voida" in lemmatize("voi")


def test_generate_forms_unambiguous_verb():
    result = generate_forms("hakea", "verbi")
    assert result.principal_forms["preesens_1s"] == "haen"
    assert result.forms_source == "fst"
    assert result.forms_verified is True
    assert result.ambiguous == {}


def test_generate_forms_logs_fst_resolve_with_duration(caplog):
    with caplog.at_level(logging.DEBUG, logger="finn_cards.morphology"):
        generate_forms("hakea", "verbi")

    events = [log_fields(r.message) for r in caplog.records]
    resolved = next(f for f in events if f.get("event") == "fst.resolve")
    assert resolved["lemma"] == "hakea"
    assert resolved["forms_source"] == "fst"
    assert int(resolved["duration_ms"]) >= 0


def test_generate_forms_dictionary_forms_avoids_archaic_plural():
    # naive candidate[0] gives "perhehiä", not "perheitä" - an archaic plural
    result = generate_forms("perhe", "substantiivi")
    assert result.principal_forms["monikon_partitiivi"] == "perheitä"


def test_generate_forms_reports_ambiguity_instead_of_guessing():
    # candidate[0] for olla+Sg1 is the colloquial "oon", not "olen"
    result = generate_forms("olla", "verbi")
    assert "preesens_1s" not in result.principal_forms
    assert set(result.ambiguous["preesens_1s"]) == {"oon", "olen"}
    assert result.forms_verified is False
    assert result.forms_source == "fst+llm"


def test_generate_forms_reports_ambiguity_in_dictionary_forms_too():
    # dictionary_forms=True is not immune to ambiguity: hampaitten/hampaiden
    # are both standard literary plural genitives with equal FST weight.
    # Taking dict_forms[0] blindly (the original bug) marked this as a
    # verified "fst" form instead of reporting it.
    result = generate_forms("hammas", "substantiivi")
    assert "monikon_genetiivi" not in result.principal_forms
    assert set(result.ambiguous["monikon_genetiivi"]) == {"hampaitten", "hampaiden"}
    assert result.forms_verified is False
    assert result.forms_source == "fst+llm"


def test_generate_forms_unknown_pos_raises():
    with pytest.raises(ValueError):
        generate_forms("hakea", "adverbi")


def test_concurrent_calls_do_not_crash():
    # regression guard for the uralicApi cache race (uralicApi's
    # generator_cache/analyzer_cache are plain dicts, no lock): hammer
    # every wrapper function from multiple threads at once, cold cache
    # included. This can't prove the lock removes the double-load window
    # in the dependency, only that our own serialization doesn't deadlock
    # or corrupt results under concurrent access.
    errors: list[Exception] = []

    def worker(lemma: str, pos: str) -> None:
        try:
            assert pos_set_for_lemma(lemma)
            assert lemmatize(lemma)
            generate_forms(lemma, pos)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    words = [("hakea", "verbi"), ("perhe", "substantiivi"), ("hammas", "substantiivi")]
    threads = [
        threading.Thread(target=worker, args=(lemma, pos)) for lemma, pos in words for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
