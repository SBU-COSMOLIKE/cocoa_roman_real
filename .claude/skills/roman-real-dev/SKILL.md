---
name: roman-real-dev
description: >-
  Use for any work in Cocoa/projects/roman_real: likelihoods, yamls,
  notebooks, tests, scripts, READMEs, emulators and FoM checks. Roman Space
  Telescope 3x2pt forecast in real space.
---

# Roman real (roman_real)

Synthetic Roman 3x2pt forecast in real space: cosmic shear $\xi_\pm$,
galaxy-galaxy lensing $\gamma_t$ and galaxy clustering $w(\theta)$, read
through `roman_real_M1_GGL0.05.dataset`. The [README](../../../README.md)
covers running the project, baryonic feedback, the ML emulators and their
training, the hybrid emulators, tests, covariances and notebooks.

## Files an agent needs

- likelihood/: `_cosmolike_prototype_base.py` plus five combos
  (`cosmic_shear`, `combo_2x2pt`, `combo_3x2pt`, `combo_xi_gg`,
  `combo_xi_ggl`), each a .py + .yaml pair, with `params_lens.yaml` and
  `params_source.yaml`. The yaml headers document every accuracy key with its
  measured convergence.
- EXAMPLE files at the project root: `EXAMPLE_EVALUATE1-2.yaml` with the
  notebooks `EXAMPLE_EVALUATE1-3.ipynb`, `EXAMPLE_EVALUATE_COVARIANCE.*`,
  the data-vector-emulator evaluates `EXAMPLE_EMUL_EVALUATE1-4.yaml` and the
  hybrid evaluates `EXAMPLE_EMUL2_EVALUATE1-2.yaml`. The samplers live in
  subfolders: mcmc/ (`EXAMPLE_MCMC1-5`, the EMUL and EMUL2 MCMC yamls,
  NAUTILUS, EMCEE), min/ (MINIMIZE), prof/ (PROFILE) and poly/
  (`EXAMPLE_EMUL_POLY1-2.yaml`).
- emulators/ holds the trained data-vector emulators (`nla_cosmic_shear`,
  `nla_ggl`, `nla_wtheta`); the README's "Training Roman ML emulators"
  section documents the training; `example_chains/` archives reference
  chains.
- interface/: `interface.cpp`, the compiled stub
  `cosmolike_roman_real_interface.py` and one wrappers module
  `cosmolike_roman_real_notebook_wrappers.py` — never a third wrapper file.
- [tests/README.md](../../../tests/README.md) routes the sectors: data_vector/
  (reads only the pinned `frozen/` snapshot plus `manifest_sha256.json`),
  covariance/ (needs the covariance build) and the optional studies/. The
  setting sequences include the galaxy-galaxy lensing exclusion list replaced
  in one process. Run sectors in separate Python invocations, one project at
  a time.
- [covariance/README.md](../../../covariance/README.md) and
  `covariance/compute_covariance.py` build the forecast covariance.

## Differences from lsst_y1, with their reasons

- `nonlimber_accuracyboost: 4.0` and `nonlimber_zmax: 4.5`: the highest
  source bin's n(z) ends at z = 3.99, between boost-1 radial nodes, where its
  non-Limber gamma_t correction is off by up to 60%; 4.5 clears the n(z) end
  that a grid ending at 4.0 truncates (combo yaml headers,
  tests/data_vector/README.md).
- No non-Limber early exit (`nonlimber_tolerance_gg/gs: 0.0`): across the
  example priors the exit errs by up to delta chi2 = 16, almost all in
  gamma_t (combo yaml headers, tests/data_vector/README.md).
- `lmax_nonlimber: 200`: the default cap 150 errs by up to delta chi2 = 48,
  almost all in gamma_t (combo yaml headers, tests/data_vector/README.md).
- The project keeps the `use_emulator: 1` data-vector-emulator route with its
  own trained emulators in emulators/ — the Roman forecast's fast-sampling
  path (README).

## Shared guidance

- Emulator accuracy and cheap FoM tests follow Cocoa's
  [emulator accuracy and cheap FoM guidance](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate);
  the benchmark and FoM recipes live only there.
- Check every change against the
  [golden rules](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#golden-rules-check-every-change-against-these).
- Before any expensive test run (FoM ladder, Fisher reference, E5, N-models,
  refreeze), check every configuration it reads twice against the current
  standard (golden rule 13): HMCode2020, N_eff 3.046, the pinned CAMB set,
  MCMC accuracy for route comparisons, Fisher settings only for derivatives.
- C, interface and performance work follows the core
  [cosmolike-dev skill](../../../../../external_modules/code/cosmolike_core/.claude/skills/cosmolike-dev/SKILL.md).
