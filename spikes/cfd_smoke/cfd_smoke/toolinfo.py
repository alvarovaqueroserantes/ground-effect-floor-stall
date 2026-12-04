"""Locale-independent parsing of tool version output and plain-text extraction of RTF licence documents."""

from __future__ import annotations

import re
import subprocess

WSL_COMPONENTS: tuple[str, ...] = ("WSL", "kernel", "WSLg", "MSRDC", "Direct3D", "DXCore", "Windows")
_WSL_LINE = re.compile(r"\b(" + "|".join(WSL_COMPONENTS) + r")\s*:\s*(\S+)\s*$")
_RTF_SKIPPED_DESTINATIONS = re.compile(
    r"\\\*|\\(fonttbl|colortbl|expandedcolortbl|stylesheet|info|listtable|listoverridetable)\b"
)
_RTF_CONTROL_WORD = re.compile(r"([a-zA-Z]+)(-?\d+)? ?")
_LINE_SEPARATOR = 0x2028


def decode_windows_output(raw: bytes) -> str:
    """Decode console output that may be UTF-16 (``wsl.exe``) or UTF-8, dropping a byte-order mark."""
    text = raw.decode("utf-16-le", errors="replace") if b"\x00" in raw else raw.decode("utf-8", errors="replace")
    return text.replace("\ufeff", "")


def parse_wsl_version(text: str) -> dict[str, str]:
    """Map ``wsl --version`` lines to ``{component: version}``; labels are localized but component names are not."""
    versions: dict[str, str] = {}
    for line in text.splitlines():
        match = _WSL_LINE.search(line.strip())
        if match and match.group(1) not in versions:
            versions[match.group(1)] = match.group(2)
    return versions


def wsl_version() -> dict[str, str]:
    """Query ``wsl.exe --version`` and parse it."""
    raw = subprocess.run(["wsl.exe", "--version"], capture_output=True, check=False, timeout=60).stdout
    return parse_wsl_version(decode_windows_output(raw))


def _control_word(rtf: str, start: int, out: list[str], skip: bool) -> int:
    """Handle the control word that starts after the backslash at ``start``; return the next index."""
    match = _RTF_CONTROL_WORD.match(rtf, start + 1)
    if match is None:
        return start + 2
    word, number = match.group(1), match.group(2)
    index = match.end()
    if skip:
        return index
    if word in {"par", "line"}:
        out.append("\n")
    elif word == "tab":
        out.append("\t")
    elif word == "u" and number is not None:
        code = int(number) % 65536
        out.append("\n" if code == _LINE_SEPARATOR else chr(code))
        if index < len(rtf) and rtf[index] == "?":
            index += 1
    return index


def rtf_to_text(rtf: str) -> str:
    """Plain text of an RTF document, sufficient for searching licence terms (not a complete RTF reader).

    Ignorable destinations and font, colour, style and list tables are skipped; hexadecimal (cp1252) and Unicode escapes
    are decoded; paragraph and line breaks become newlines; every other control word is dropped.
    """
    out: list[str] = []
    stack: list[bool] = []
    skip = False
    index = 0
    length = len(rtf)
    while index < length:
        char = rtf[index]
        if char == "{":
            stack.append(skip)
            skip = skip or bool(_RTF_SKIPPED_DESTINATIONS.match(rtf, index + 1))
            index += 1
        elif char == "}":
            skip = stack.pop() if stack else False
            index += 1
        elif char == "\\":
            following = rtf[index + 1] if index + 1 < length else ""
            if following in {"\\", "{", "}"}:
                if not skip:
                    out.append(following)
                index += 2
            elif following == "'":
                if not skip:
                    out.append(bytes([int(rtf[index + 2 : index + 4], 16)]).decode("cp1252", errors="replace"))
                index += 4
            elif following in {"\n", "\r"}:
                if not skip:
                    out.append("\n")
                index += 2
            else:
                index = _control_word(rtf, index, out, skip)
        elif char in {"\n", "\r"}:
            index += 1
        else:
            if not skip:
                out.append(char)
            index += 1
    text = re.sub(r"\n{3,}", "\n\n", "".join(out))
    return re.sub(r"[ \t\u00a0]+\n", "\n", text).strip()
