"""Licence normalization and classification against the classes of ``docs/license_register.md`` section 1.2.

Pure functions over the JSON records written by ``licinv_probe.py``. Classes, from least to most restrictive:
``P`` permissive, ``W`` weak copyleft, ``L`` lesser copyleft, ``E`` GPL family with an exception or a non-GPL
alternative,
``G`` strong copyleft, ``R`` reserved rights, ``NC`` non-commercial, ``PROP`` proprietary, ``UNKNOWN`` unrecognized.
``FIRST_PARTY`` marks the project's own distributions, whose licence comes from their ``pyproject.toml``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final

CLASS_ORDER: Final[tuple[str, ...]] = ("P", "W", "L", "E", "G", "R", "NC", "PROP", "UNKNOWN")
_RANK: Final[dict[str, int]] = {name: index for index, name in enumerate(CLASS_ORDER)}

# Section 1.2 class P, plus the permissive identifiers that the M1 inventory found in unmodified wheels (register
# section 1.2, M1 amendment): Unicode-3.0, Unicode-DFS-2016, BSL-1.0, Unlicense, X11, HPND, IJG, libtiff, WTFPL,
# BSD-3-Clause-Open-MPI, Python-2.0, CC-BY-4.0 (data files) and the font licences (their embedding in deliverables is
# Q15).
PERMISSIVE_IDS: Final[frozenset[str]] = frozenset(
    {
        "MIT", "MIT-0", "MIT-CMU", "MIT-Modern-Variant", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC", "Zlib",
        "CC0-1.0", "Apache-2.0",
        "PSF-2.0", "Python-2.0", "BSD-3-Clause-Open-MPI", "Unicode-3.0", "Unicode-DFS-2016", "BSL-1.0", "Unlicense",
        "X11", "HPND", "IJG", "libtiff", "WTFPL", "CC-BY-4.0", "FTL", "OFL-1.1", "Bitstream-Charter", "Qhull",
        "LicenseRef-BSD-unspecified", "LicenseRef-Matplotlib", "LicenseRef-Public-Domain", "LicenseRef-Permissive",
        "LicenseRef-BaKoMa-Fonts", "LicenseRef-see-bundled-licence-files",
    }
)  # fmt: skip
WEAK_COPYLEFT_IDS: Final[frozenset[str]] = frozenset({"MPL-2.0", "MPL-1.1"})
NON_COMMERCIAL_PREFIXES: Final[tuple[str, ...]] = ("CC-BY-NC",)
PROPRIETARY_IDS: Final[frozenset[str]] = frozenset({"LicenseRef-NVIDIA-Proprietary", "LicenseRef-Proprietary"})
FIRST_PARTY_LICENCES: Final[dict[str, str]] = {
    "adtfs": "LicenseRef-ADTFS-proprietary",
    "adtfs-ingest-fastf1": "LicenseRef-ADTFS-proprietary",
    "adtfs-ld-convert": "GPL-3.0-only",
}

_PHRASES: Final[dict[str, str]] = {
    "mit": "MIT",
    "mit license": "MIT",
    "the mit license (mit)": "MIT",
    "bsd": "LicenseRef-BSD-unspecified",
    "bsd license": "LicenseRef-BSD-unspecified",
    "new bsd license": "BSD-3-Clause",
    "bsd 3-clause license": "BSD-3-Clause",
    "3-clause bsd license": "BSD-3-Clause",
    "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "apache software license": "Apache-2.0",
    "psf": "PSF-2.0",
    "psfl": "PSF-2.0",
    "python software foundation license": "PSF-2.0",
    "isc": "ISC",
    "isc license": "ISC",
    "isc license (iscl)": "ISC",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0",
    "nvidia proprietary software": "LicenseRef-NVIDIA-Proprietary",
    "other/proprietary license": "LicenseRef-Proprietary",
    "license agreement for matplotlib versions 1.3.0 and later": "LicenseRef-Matplotlib",
    "public domain": "LicenseRef-Public-Domain",
    "public domain for core": "LicenseRef-Public-Domain",
    "permissive (free to use)": "LicenseRef-Permissive",
    "bakoma fonts licence": "LicenseRef-BaKoMa-Fonts",
    "dependency licenses": "LicenseRef-see-bundled-licence-files",
    "the unlicense (unlicense)": "Unlicense",
    "zlib/libpng license": "Zlib",
    "historical permission notice and disclaimer (hpnd)": "HPND",
    "gnu general public license v3 (gplv3)": "GPL-3.0",
    "gnu general public license v2 (gplv2)": "GPL-2.0",
    "gnu lesser general public license v3 (lgplv3)": "LGPL-3.0",
    "gnu lesser general public license v2 or later (lgplv2+)": "LGPL-2.0-or-later",
    "gnu affero general public license v3": "AGPL-3.0",
}
_TOKEN_RE: Final = re.compile(r"\(|\)|[^\s()]+")
_ID_RE: Final = re.compile(r"^(?:LicenseRef-[A-Za-z0-9.\-]+|[A-Za-z0-9][A-Za-z0-9.\-+]*)$")
_OPERATORS: Final = frozenset({"AND", "OR", "WITH"})


def _is_spdx_like(text: str) -> bool:
    tokens = _TOKEN_RE.findall(text)
    if not tokens:
        return False
    for token in tokens:
        if token in {"(", ")"} or token in _OPERATORS:
            continue
        if not _ID_RE.match(token) or token.lower() in {"license", "licence", "software", "and", "or", "with"}:
            return False
        if not (
            token in PERMISSIVE_IDS
            or token in WEAK_COPYLEFT_IDS
            or token in PROPRIETARY_IDS
            or token.startswith(("LicenseRef-", "GPL-", "LGPL-", "AGPL-", "CC-", "BSD-", "MIT", "Apache-"))
            or token.endswith("-exception")
            or "exception" in token
        ):
            return False
    return True


def phrase_to_expression(text: str) -> str | None:
    """SPDX-style expression for a licence phrase, an SPDX expression or a comma list of those; ``None`` if unknown."""
    stripped = " ".join(text.strip().split())
    if not stripped:
        return None
    if _is_spdx_like(stripped):
        return stripped
    lowered = stripped.lower()
    if lowered in _PHRASES:
        return _PHRASES[lowered]
    if lowered.startswith("license :: "):
        return phrase_to_expression(stripped.split("::")[-1])
    match = re.fullmatch(r"(.+?) with exception", stripped, flags=re.I)
    if match is not None:
        base = phrase_to_expression(match.group(1))
        return None if base is None else f"{base} WITH LicenseRef-unnamed-exception"
    if "," in stripped:
        parts = [phrase_to_expression(part) for part in stripped.split(",")]
        if all(part is not None for part in parts):
            return " AND ".join(str(part) for part in parts)
    return None


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens: list[str] = _TOKEN_RE.findall(text)
        self.position = 0

    def _peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def _peek_operator(self) -> str:
        token = self._peek()
        return "" if token is None else token.upper()

    def _take(self) -> str:
        token = self.tokens[self.position]
        self.position += 1
        return token

    def parse(self) -> str:
        result = self._or()
        if self._peek() is not None:
            return "UNKNOWN"
        return result

    def _or(self) -> str:
        options = [self._and()]
        while self._peek_operator() == "OR":
            self._take()
            options.append(self._and())
        if len(options) == 1:
            return options[0]
        if "G" in options and any(option != "G" for option in options):
            return "E"  # dual licence with a GPL option (register section 1.2, class E)
        return min(options, key=_RANK.__getitem__)

    def _and(self) -> str:
        parts = [self._with()]
        while self._peek_operator() == "AND":
            self._take()
            parts.append(self._with())
        return max(parts, key=_RANK.__getitem__)

    def _with(self) -> str:
        base = self._atom()
        if self._peek_operator() == "WITH":
            self._take()
            if self._peek() is None:
                return "UNKNOWN"
            self._take()
            return "E" if base == "G" else base
        return base

    def _atom(self) -> str:
        token = self._peek()
        if token is None:
            return "UNKNOWN"
        if token == "(":
            self._take()
            inner = self._or()
            if self._peek() == ")":
                self._take()
                return inner
            return "UNKNOWN"
        self._take()
        return classify_identifier(token)


def classify_identifier(identifier: str) -> str:
    """Register class of a single licence identifier."""
    if identifier in PERMISSIVE_IDS:
        return "P"
    if identifier in WEAK_COPYLEFT_IDS:
        return "W"
    if identifier in PROPRIETARY_IDS:
        return "PROP"
    if identifier.startswith(NON_COMMERCIAL_PREFIXES):
        return "NC"
    if identifier.startswith("LGPL-"):
        return "L"
    if identifier.startswith(("GPL-", "AGPL-")):
        return "G"
    if identifier.startswith("LicenseRef-") and identifier.endswith("-copyright"):
        return "R"
    return "UNKNOWN"


def classify_expression(expression: str | None) -> str:
    """Register class of an SPDX-style expression (AND takes the most restrictive, OR the least; GPL WITH -> E)."""
    if not expression:
        return "UNKNOWN"
    return _Parser(expression).parse()


@dataclass(frozen=True, slots=True)
class DeclaredLicence:
    """Licence a distribution declares for itself."""

    expression: str
    source: str
    licence_class: str


def _first_licence_file_kind(record: Mapping[str, Any]) -> str | None:
    for entry in record.get("licence_files", []):
        name = str(entry.get("path", "")).rsplit("/", 1)[-1].upper()
        if name.startswith(("LICENSE", "LICENCE", "COPYING")) and entry.get("text_kind"):
            return str(entry["text_kind"])
    return None


def declared_licence(record: Mapping[str, Any]) -> DeclaredLicence:
    """Normalize the licence a probed distribution declares for itself.

    Precedence: first-party mapping, ``License-Expression``, the ``License`` field (phrase or SPDX expression, else the
    kind of its full text), classifiers, then the kind of the first ``LICENSE``/``COPYING`` file. A generic BSD
    declaration is refined to ``BSD-2-Clause`` or ``BSD-3-Clause`` from the licence text when one is available.
    """
    name = str(record.get("name") or "").lower().replace("_", "-")
    meta = record["metadata"]
    if name in FIRST_PARTY_LICENCES:
        declared = meta.get("license_expression")
        source = "first-party pyproject.toml" + (f" (metadata {declared})" if declared else "")
        return DeclaredLicence(FIRST_PARTY_LICENCES[name], source, "FIRST_PARTY")
    expression: str | None = meta.get("license_expression")
    source = "License-Expression"
    text_kind: str | None = meta.get("license_field_text_kind")
    if not expression and meta.get("license_field_first_line"):
        expression = phrase_to_expression(str(meta["license_field_first_line"]))
        source = "License field"
        if expression is None and meta.get("license_field_line_count", 0) > 1 and text_kind:
            expression = None if text_kind.endswith("-unspecified") else text_kind
            source = "License field text"
    known_classifiers = [
        expression_ for expression_ in map(phrase_to_expression, meta.get("license_classifiers", [])) if expression_
    ]
    if expression is None and known_classifiers:
        expression = " AND ".join(dict.fromkeys(known_classifiers))
        source = "classifier"
    file_kind = _first_licence_file_kind(record)
    if expression is None and file_kind is not None and not file_kind.endswith("-unspecified"):
        expression = file_kind
        source = "licence file text"
    refinement = text_kind if text_kind in {"BSD-2-Clause", "BSD-3-Clause"} else file_kind
    if (
        expression is not None
        and "LicenseRef-BSD-unspecified" in expression
        and refinement
        in {
            "BSD-2-Clause",
            "BSD-3-Clause",
        }
    ):
        expression = expression.replace("LicenseRef-BSD-unspecified", refinement)
        source += " + BSD clause count from licence text"
    if expression is None:
        return DeclaredLicence("NOASSERTION", "none", "UNKNOWN")
    return DeclaredLicence(expression, source, classify_expression(expression))


def worst_class(classes: Iterable[str]) -> str:
    """Most restrictive class of ``classes`` (``P`` when empty)."""
    return max(classes, key=_RANK.__getitem__, default="P")
