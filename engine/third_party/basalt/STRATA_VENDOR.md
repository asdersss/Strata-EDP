# Vendored Basalt

This directory is a source copy of [jesdga95/basalt](https://github.com/jesdga95/basalt)
at commit `ce19afda47bd9fccb308fcbee057c47e981d593c` (2026-12-23).

Basalt is MIT licensed. The license text is in `LICENSE`. Third-party notices
Basalt itself carries are in `THIRD_PARTY_LICENSES`.

Strata-EDP uses this tree only to build a DeepSeek-V4.1-Flash engine
(`-DBASALT_MODELS=deepseek41`). The Qwen4 engine (`strata-q4-lite`) is unchanged.

The copy omits `.git`, `bin/`, build folders and `.venv`. `STRATA_VENDOR_COMMIT`
records the upstream commit.
