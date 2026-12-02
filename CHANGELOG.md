# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

### Fixed

- Documentation of the trade panel (Example 1): the upper bounds are normal-approximation confidence limits of a mean (illustrative caps); the fitted tables of the two passes are compared cell by cell; the returned `data` keeps the observed values, which may lie above their caps; R² refers to all cells; the reduced model supports `r` = 1 only with more than one block (from TMPinv 5.0.1 and its ports).
- Documentation: the sweeps of the reduced model converge toward a least-squares fit of the full problem if every block keeps the nonzero singular directions needed for its least-squares update (as with the default cutoff); with a cutoff `rcond`, applied to each block, the fit depends on the partition `reduced`. Found in a second external review.

## [1.0.0] – 2026-11-28

The first release: a Julia port of rtmpinvi 3.0.0 (the methodology of pytmpinvi 5.0.0) on TMPinv.jl 1.0.0. The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `tmpinvi()`: prior cell values (`ival`, missing cells NaN or `missing`), static, programmatic and function-valued bounds (`ibounds`), `preestimation` and `postestimation` hooks and `update`.
- `TMPinviResult` (`full`, `model`, `x`, `data`, `replaced`, `sweeps`), `summary(result, i)` and `TMPinviError` with the messages of pytmpinvi.
- Test suite `test/runtests.jl` (19 tests; references of pytmpinvi 5.0.0), run by `Pkg.test`.
