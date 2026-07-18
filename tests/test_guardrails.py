from agent_eval.guardrails import apply_guardrails


def test_strips_banned_phrases_and_recapitalises():
    out, fired = apply_guardrails("Moreover, it works well.")
    assert not out.lower().startswith("moreover")
    assert out[0].isupper()
    assert fired  # at least one pattern fired


def test_em_dash_becomes_comma():
    out, fired = apply_guardrails("It is fast — and cheap.")
    assert "—" not in out
    assert fired


def test_clean_text_untouched():
    out, fired = apply_guardrails("A simple, clean sentence.")
    assert out == "A simple, clean sentence."
    assert fired == []
