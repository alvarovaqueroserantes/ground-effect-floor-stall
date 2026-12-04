"""Tests for locale-independent tool version parsing and RTF text extraction."""

from __future__ import annotations

from cfd_smoke.toolinfo import decode_windows_output, parse_wsl_version, rtf_to_text


def test_parse_wsl_version_ignores_localized_labels() -> None:
    text = (
        "Version of WSL: 2.6.1.0\n"
        "Localized label kernel: 6.6.87.2-1\n"
        "Label WSLg: 1.0.66\n"
        "Label Direct3D: 1.611.1-81528511\n"
        "Label Windows: 10.0.26200.9445\n"
        "unrelated line\n"
    )
    assert parse_wsl_version(text) == {
        "WSL": "2.6.1.0",
        "kernel": "6.6.87.2-1",
        "WSLg": "1.0.66",
        "Direct3D": "1.611.1-81528511",
        "Windows": "10.0.26200.9445",
    }


def test_decode_windows_output_handles_utf16_and_bom() -> None:
    raw = ("\ufeff" + "Version of WSL: 2.6.1.0\r\n").encode("utf-16-le")
    assert parse_wsl_version(decode_windows_output(raw)) == {"WSL": "2.6.1.0"}
    assert decode_windows_output(b"plain utf-8") == "plain utf-8"


def test_rtf_to_text_skips_tables_and_decodes_escapes() -> None:
    rtf = (
        r"{\rtf1\ansi{\fonttbl\f0\fswiss Helvetica;}{\colortbl;\red255\green255\blue255;}"
        r"{\*\expandedcolortbl;;}\f0\fs24 \cf2 Agreement Title\par"
        "\n"
        r"Last updated July 2, 2025\par"
        "\n"
        r"This \'93Agreement\'94 covers use\uc0\u8232 with fewer than 250 employees \{braces\} and a backslash \\.}"
    )
    text = rtf_to_text(rtf)
    lines = text.splitlines()
    assert lines[0] == "Agreement Title"
    assert lines[1] == "Last updated July 2, 2025"
    assert "\u201cAgreement\u201d covers use" in text
    assert "Helvetica" not in text
    assert "with fewer than 250 employees {braces} and a backslash \\." in text
    assert lines[2].endswith("covers use")


def test_rtf_to_text_handles_unicode_with_fallback_character() -> None:
    assert rtf_to_text(r"{\rtf1 caf\u233?s}") == "caf\u00e9s"
