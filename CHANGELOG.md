# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] – 2026-11-28

The first release: a Julia port of rtmpinvi 3.0.0 (the methodology of pytmpinvi 5.0.0) on TMPinv.jl 1.0.0. The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `tmpinvi()`: prior cell values (`ival`, missing cells NaN or `missing`), static, programmatic and function-valued bounds (`ibounds`), `preestimation` and `postestimation` hooks and `update`.
- `TMPinviResult` (`full`, `model`, `x`, `data`, `replaced`, `sweeps`), `summary(result, i)` and `TMPinviError` with the messages of pytmpinvi.
- Test suite `test/runtests.jl` (19 tests; references of pytmpinvi 5.0.0), run by `Pkg.test`.
