"""Tests for deterministic text normalisation (SPEC Phase 2)."""
from hme.normalise import normalise, NORMALISATION_VERSION


def test_version_reexported():
    assert isinstance(NORMALISATION_VERSION, str)
    assert NORMALISATION_VERSION != ""


def test_idempotent():
    samples = [
        "Hello World",
        "line one\r\nline two\r\n\r\n\r\nline three   ",
        "\n\n\n  leading blank lines\nand trailing   \n\n\n",
        "  \t mixed\t whitespace \r trailing \r\n",
        "",
        "single",
    ]
    for s in samples:
        once = normalise(s)
        twice = normalise(once)
        assert once == twice, "normalise must be idempotent for %r" % (s,)


def test_crlf_and_cr_become_lf():
    assert normalise("a\r\nb") == "a\nb"
    assert normalise("a\rb") == "a\nb"
    assert normalise("a\r\nb\rc") == "a\nb\nc"
    # No carriage returns should survive.
    out = normalise("x\r\ny\rz\r\n")
    assert "\r" not in out


def test_blank_line_collapse():
    text = "para one\n\n\n\npara two\n\n\n\n\npara three"
    out = normalise(text)
    # Runs of >1 blank line collapse to exactly one blank line.
    assert out == "para one\n\npara two\n\npara three"
    assert "\n\n\n" not in out


def test_no_lowercasing():
    text = "Hello WORLD MixedCase ABC"
    out = normalise(text)
    assert out == "Hello WORLD MixedCase ABC"
    # Uppercase characters preserved.
    assert "H" in out and "WORLD" in out


def test_trailing_whitespace_stripped_per_line():
    text = "line one   \nline two\t\t\nline three "
    out = normalise(text)
    assert out == "line one\nline two\nline three"
    for line in out.split("\n"):
        assert line == line.rstrip()


def test_leading_and_trailing_blank_lines_stripped():
    text = "\n\n  \n\ncontent here\n\n  \n\n"
    out = normalise(text)
    assert out == "content here"


def test_punctuation_preserved():
    text = "Hello, world! How's it going? (fine.)"
    assert normalise(text) == text
