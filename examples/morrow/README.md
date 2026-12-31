# Morrow example archive

Morrow is a fictional Rust date parser. Its conversations cover 1 to 7 October 2026 in Claude Code, Codex, ChatGPT and claude.ai. Try the [interactive tour](../../README.md#a-tour-on-the-morrow-archive) or inspect the inputs directly.

## Tour

Run `polylogue demo ./morrow-tour` with a new directory name. Open `morrow-tour/transcript.md` for the commands and answers. The [tour steps](tour.json) store the arguments after `polylogue`. The real CLI parser runs each example and the transcript quotes it for the shell.

To check the claim about passing tests, start with the human decision to use chrono. Between that decision and the assistant's report, the recorded `cargo build`, `cargo clippy` and `cargo test` all succeeded. An earlier test failure and a later strict lint failure belong to different points in the history. These records establish local results. They say nothing about CI.

## Changing a fixture

Edit the inputs directly and update [the expected facts](FACTS.md). The [query examples](expected/) describe expected answers. The test kit recreates each tool's directory layout in a temporary home and runs the actual parsers and writer. The additional fixtures exercise parent relationships, live updates and annotations.

## Counting and cost evidence

[FACTS.md](FACTS.md) owns message identities, counting rules and cost
interpretation. Current query answers use the shipped price catalog, rather
than the parents test’s synthetic catalog in `prices.json`; the tour presents those answers and does not assert the
historical example total.
