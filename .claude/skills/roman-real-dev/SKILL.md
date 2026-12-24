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
through `example1.dataset`. The [README](../../../README.md)
covers running the project, baryonic feedback, the ML emulators and their
training, the hybrid emulators, tests, covariances and notebooks.

## Files an agent needs

- likelihood/: `_cosmolike_prototype_base.py` plus five combos
  (`cosmic_shear`, `combo_2x2pt`, `combo_3x2pt`, `combo_xi_gg`,
  `combo_xi_ggl`), each a .py + .yaml pair, with `params_lens.yaml` and
  `params_source.yaml`. The YAML files define the ordinary accuracy controls. Consult the
  measured tests before drawing conclusions about convergence.
- EXAMPLE files at the project root: `EXAMPLE_EVALUATE1-2.yaml` with the
  notebooks `EXAMPLE_EVALUATE1-3.ipynb`, `EXAMPLE_EVALUATE_COVARIANCE.*`,
  the data-vector-emulator evaluates `EXAMPLE_EMUL_EVALUATE1-4.yaml` and the
  hybrid evaluates `EXAMPLE_EMUL2_EVALUATE1-2.yaml`. The samplers live in
  subfolders: mcmc/ (`EXAMPLE_MCMC1-4`, the EMUL and EMUL2 MCMC yamls,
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
  (reads frozen regressions, the named accuracy input table, and production
  examples for runtime provider checks),
  covariance/ (needs the covariance build) and the optional studies/. The
  setting sequences include the galaxy-galaxy lensing exclusion list replaced
  in one process. Run sectors in separate Python invocations, one project at
  a time.
- [covariance/README.md](../../../covariance/README.md) and
  `covariance/compute_covariance.py` build the forecast covariance.

## Roman projection and accuracy settings

- The Roman 3x2pt and 2x2pt MCMC settings use `lmax_nonlimber: 225`,
  `nonlimber_accuracyboost: 1`, `nonlimber_tolerance_gg: 0.001` and
  `nonlimber_tolerance_gs: 0.0002`. The other class files
  `combo_xi_gg`, `combo_xi_ggl` and `cosmic_shear` keep boost 1
  with both galaxy tolerances at zero.
- For 3x2pt postprocessing, use cap 600 for LCDM or 800 for w0waCDM
  with radial boost 1 and both galaxy early exits disabled. Fisher
  derivatives use cap 225 with radial boost 4 and disable all active
  non-Limber early exits (Cocoa maintenance golden rule 2). Keep
  `nonlimber_zmax: 4.5` above the highest source bin at redshift 3.99.
- Roman ordinary integration is at level 0 with unit local multipliers.
  The six-family native comparison and the prior-wide cap comparison both
  exceed Δχ² = 0.2 at some accepted points. Use the
  [measured comparisons](../../../tests/data_vector/README.md#native_integration_accuracy)
  when describing the limits of the settings.
- Ordinary Roman CAMB examples use `AccuracyBoost: 1.05`, `k_per_logint: 10`,
  `kmax: 10` Mpc⁻¹, HMCode2020 and effective neutrino number 3.046. Respect
  explicit baryonic-feedback configurations and covariance-only settings.
  The 50-row input in `tests/nmodels_points_example2.npz` includes every
  original draw satisfying the updated prior and reproducible replacements
  for the excluded draws. Check coordinates and provenance when refreshing.
- The project keeps the `use_emulator: 1` data-vector-emulator route with its
  own trained emulators in emulators/ — the Roman forecast's fast-sampling
  path (README).

## Shared guidance

- Emulator accuracy and cheap FoM tests follow Cocoa's
  [emulator accuracy and cheap FoM guidance](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate);
  the benchmark and FoM recipes live only there.
- For ordinary MCMC, evaluate, Nautilus, minimization and profiles, save
  25 focused and 25 broad draws per configuration. Vary cosmology and nuisance
  parameters together, reuse fixed-seed points and keep known failures as
  separate checks. Use posterior or Fisher draws for the focus. Keep every
  point, focused or broad, inside the emulator-friendly region (Cocoa
  maintenance skill, section "The emulator-friendly region for tests").
  Require $\Delta\chi^2<0.2$ there with the full retained covariance. Broad
  misses guide postprocessing. Broad-prior failures, however many, do not by
  themselves justify higher ordinary defaults. Select by golden rule 1 of the
  Cocoa maintenance skill (fixed scripted order, local controls first, 10%
  rule on committed times); timings taken during a run never select.
  Timings are descriptive across machines; apply YAML changes explicitly.
  Start the Fisher screen at those ordinary controls with the same cap and
  all active non-Limber early exits disabled (Cocoa maintenance golden
  rule 2). Use a short global High/Higher/Highest ladder and the
  approximate FoM from selected refined derivatives only.
- Check every change against the
  [golden rules](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#golden-rules-check-every-change-against-these).
- Before any expensive test run (FoM ladder, Fisher reference, E5, N-models,
  refreeze), check every configuration it reads twice against the current
  standard (golden rule 13): HMCode2020, N_eff 3.046, each example's pinned
  CAMB set,
  MCMC accuracy for route comparisons, Fisher settings only for derivatives.
- C, interface and performance work follows the core
  [cosmolike-dev skill](../../../../../external_modules/code/cosmolike_core/.claude/skills/cosmolike-dev/SKILL.md).

## LaTeX notes: check every build

Before installing a note's PDF (`notes/<note>/`), check the build:
- The log has no errors and no undefined references or citations, and
  it reports `Output written on <note>.pdf (N pages ...)`.
- The PDF text has no `??`. This command prints nothing:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite -o - <note>.pdf | grep -n '??'`
  (`pdftotext <note>.pdf -` works too where poppler is installed).
- Render every page and look at them:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -o page-%03d.png <note>.pdf`.
  No page holds only a figure and white space, and each float sits near
  its first reference.
- The file starts with `%PDF` and ends with `%%EOF`; a build cut short
  leaves a truncated PDF.
