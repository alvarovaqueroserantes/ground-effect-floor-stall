# gotzl-ldparser (packaging shim)

Installs the GPL-3.0 MoTeC `.ld` reader [gotzl/ldparser](https://github.com/gotzl/ldparser) into the isolated
`tools/ld_convert` environment. Upstream is a single `ldparser.py` without packaging metadata, so the hatchling build hook
in `hatch_build.py` downloads `ldparser.py` and `LICENSE` at commit `57935b7d7b15cce2532a593afba66728dc0927fe` and refuses to
build unless both SHA-256 digests match the pinned values. No upstream code is stored in this repository.

Licence: GPL-3.0 (see `../LICENSE-NOTICE.md`).
