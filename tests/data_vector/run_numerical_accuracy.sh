#!/bin/bash
# ------------------------------------------------------------------------------
# run_numerical_accuracy.sh: the numerical accuracy part of the roman_real
# end-to-end test run (README sections "Numerical accuracy in LCDM" and
# "Numerical accuracy in w0waCDM"). It asks whether the numerical
# settings of the yamls (integration, non-Limber and grid settings) are
# accurate enough, and writes the chosen settings into the working
# copies. Its stages:
#   1  samples: the Fisher summaries (with --with-fisher, or when one is
#      missing) and the test points drawn from them
#   2  selections: native integration, non-Limber, Limber, radial, bias
#      study and grid checks
#   4  the N-random-models check
#   5  the complete-model cost search and its table
#   6  LCDM against w0wa per probe, CosmoLike postprocessing, Table 1
#   9  the figures of these checks
#
# Sourced by run_end_to_end.sh, which first sets up everything the steps
# need: the options, the run folder, the working copies and the helpers
# (run_step, begin_stage, ...). Its header explains the options and the
# words step, stage, setup step and test, progress.txt and run folder.
# ------------------------------------------------------------------------------

# This file holds only the steps of one part; it needs the options, the
# run folder and the helpers that run_end_to_end.sh sets up first.
# run_end_to_end.sh sets RUN_DIR before it sources this part.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

# the scripts the steps of this part run
GENERATE="${TESTS_DIR:?}/generate_frozen_reference.py"
CHECK_FROZEN="${TESTS_DIR:?}/check_frozen_inputs.py"
REGION="${TESTS_DIR:?}/fisher_region.py"
ACCURACY="${DATA_VECTOR_DIR:?}/test_accuracy.py"
NONLIMBER="${DATA_VECTOR_DIR:?}/test_nonlimber.py"
SCAN="${DATA_VECTOR_DIR:?}/nonlimber_settings_scan.py"
LIMBER="${DATA_VECTOR_DIR:?}/nonlimber_limber_scan.py"
BOOST="${DATA_VECTOR_DIR:?}/nonlimber_boost_scan.py"
GRID="${DATA_VECTOR_DIR:?}/accuracy_grid_scan.py"
W0WA_SCRIPT="${DATA_VECTOR_DIR:?}/test_w0wa_accuracy.py"

# Timing threads: the steps that measure run times use a fixed number of
# OpenMP threads, 5 (fewer on a small machine), so their times compare
# between machines and runs. getconf _NPROCESSORS_ONLN prints the number
# of cores that are online.
TIMING_THREADS=5

CORES="$(getconf _NPROCESSORS_ONLN)"

if [ "${CORES}" -lt 5 ]; then
  TIMING_THREADS="${CORES}"
fi

# The refinement has two independent grids. A third grid is needed
# only if the first pair disagrees.
COST_RANKS="${RANKS}"

if [ "${RANKS}" -gt 2 ]; then
  COST_RANKS=2
fi

# ------------------------------------------------------------------------------
# STAGE 1: SAMPLES -------------------------------------------------------------
# ------------------------------------------------------------------------------
# The test points: the Fisher summaries (with --with-fisher, or when one
# is missing), then the focused points drawn from them, written into the
# run's copy of tests/.

if begin_stage 1 "samples"; then
  # archive_incomplete_step.sh (shared_test_units/ of cosmolike_core)
  # defines the two resume helpers of stages 1 and 2. Only these two
  # stages call them, so only they source the file:
  #   - archive_incomplete_step STEP FOLDER: when progress.txt does not
  #     mark STEP finished and FOLDER exists, it moves FOLDER to
  #     RUN/incomplete/STEP_YYYYMMDDTHHMMSS (_1, _2, ... added when that
  #     name exists). fisher_region.py compute refuses an existing
  #     output folder, so a folder left by an interrupted summary would
  #     stop the resume. The moved folder stays for inspection.
  #   - invalidate_if_incomplete STEP INPUT ...: stage 2 calls it; its
  #     first call there explains it.
  # Example: the job stopped inside fisher_summary_nmodels, so the last
  # line of that step in progress.txt is "fisher_summary_nmodels 0":
  #   RUN/fisher_nmodels moves to
  #     RUN/incomplete/fisher_summary_nmodels_YYYYMMDDTHHMMSS,
  #   then run_step computes the summary again into RUN/fisher_nmodels
  source "${CORE_DIR:?}/shared_test_units/archive_incomplete_step.sh" || return 1
  # fisher_resume.sh (same folder) defines run_fisher_step STEP FOLDER
  # KIND ARGS..., which every Fisher summary below calls in place of
  # run_step. KIND names the files of a complete FOLDER: contours (the
  # E5 summary, with reference/) or nmodels (N-models and TATT). A
  # complete FOLDER whose FoM verdict failed (a "failed" line in
  # fisher/fom_accuracy.tsv: the last two settings differ by 1% or more)
  # is a failed test, not a stopped run:
  #   - on --resume, when STEP is unfinished and FOLDER is complete and
  #     failed: keep FOLDER, add a failed line for STEP to summary.txt
  #     when it has none, and go on without running STEP again;
  #   - otherwise: archive_incomplete_step STEP FOLDER, then run_step;
  #   - run_step fails, but FOLDER is complete and failed: a warning,
  #     and the run goes on;
  #   - any other failure: "STEP FAILED", and the run stops.
  # In each failed case progress.txt keeps "STEP 0", so the run ends
  # with status 1.
  source "${CORE_DIR:?}/shared_test_units/fisher_resume.sh" || return 1

  STEP_THREADS="${THREADS:?}"

  # --launcher passes the mpirun line to fisher_region.py as one text
  set_launcher "${RANKS:?}"

  LAUNCHER_TEXT="${MPIRUN}"

  # the N-models and hybrid-emulator-test summaries; --install replaces
  # the summaries in the run's copy and writes their pins
  if [ "${WITH_FISHER}" = 1 ]; then

    # BIND_NONE=1: this step starts its own mpirun (--launcher); its
    # ranks must not be squeezed onto the cores of this one-rank launch
    BIND_NONE=1 run_fisher_step fisher_summary_nmodels "${RUN_DIR:?}/fisher_nmodels" nmodels \
      1 "${REGION:?}" compute \
      --kind nmodels \
      --probe 3x2pt \
      --output "${RUN_DIR:?}/fisher_nmodels" \
      --launcher "${LAUNCHER_TEXT:?}" \
      --install || return 1

    BIND_NONE=1 run_fisher_step fisher_summary_lcdm_shear "${RUN_DIR:?}/fisher_lcdm_shear" nmodels \
      1 "${REGION:?}" compute \
      --kind nmodels \
      --probe shear \
      --output "${RUN_DIR:?}/fisher_lcdm_shear" \
      --launcher "${LAUNCHER_TEXT:?}" \
      --install || return 1

    for PROBE in shear 3x2pt; do

      # BIND_NONE=1: this step starts its own mpirun (--launcher); its
      # ranks must not be squeezed onto the cores of this one-rank launch
      BIND_NONE=1 run_fisher_step "fisher_summary_emulator_${PROBE:?}" "${RUN_DIR:?}/fisher_e5_${PROBE:?}" contours \
        1 "${REGION:?}" compute \
        --kind e5 \
        --probe "${PROBE:?}" \
        --output "${RUN_DIR:?}/fisher_e5_${PROBE:?}" \
        --launcher "${LAUNCHER_TEXT:?}" \
        --install \
        || return 1

    done

  fi

  # the TATT summary of each probe (the TATT focused points), with
  # --with-fisher or when it is missing
  for PROBE in shear 3x2pt; do

    TATT="${WITH_FISHER}"

    if [ ! -f "${FISHER_DIR:?}/lcdm_forecast/${PROBE:?}_tatt.json" ]; then
      TATT=1
    fi

    if [ "${TATT}" = 1 ]; then

      # BIND_NONE=1: this step starts its own mpirun (--launcher); its
      # ranks must not be squeezed onto the cores of this one-rank launch
      BIND_NONE=1 run_fisher_step "fisher_summary_tatt_${PROBE:?}" "${RUN_DIR:?}/fisher_tatt_${PROBE:?}" nmodels \
        1 "${REGION:?}" compute \
        --kind nmodels \
        --model tatt \
        --probe "${PROBE:?}" \
        --output "${RUN_DIR:?}/fisher_tatt_${PROBE:?}" \
        --launcher "${LAUNCHER_TEXT:?}" \
        --install \
        || return 1

    fi

  done

  # joint_points.json of each hybrid-emulator-test folder, built when
  # missing (no model)
  JOINT_MISSING=0

  if [ ! -f "${FISHER_DIR:?}/joint_points.json" ]; then
    JOINT_MISSING=1
  fi

  if [ ! -f "${FISHER_DIR:?}/3x2pt/joint_points.json" ]; then
    JOINT_MISSING=1
  fi

  if [ "${JOINT_MISSING}" = 1 ]; then

    run_step joint_points 1 "${REGION:?}" joint-points \
      --install || { error "STEP FAILED: joint_points"; return 1; }

  fi

  # the focused redraws (hybrid-emulator test: one CAMB model per probe;
  # N-models: none)
  run_step focused_draws "${RANKS:?}" "${REGION:?}" draw \
    --mpi \
    --tables e5,nmodels \
    --install || { error "STEP FAILED: focused_draws"; return 1; }

  # the frozen N-models state must follow from the new focused draws
  run_step nmodels_replay 1 "${CHECK_FROZEN:?}" \
    --replay-focused-draws example2 \
    || { error "STEP FAILED: nmodels_replay"; return 1; }

  # the native focused tables (no model): NLA rows from the LCDM summaries,
  # TATT rows from the TATT summaries, same seed
  run_step integration_draws 1 "${REGION:?}" draw \
    --tables native \
    --install || { error "STEP FAILED: integration_draws"; return 1; }

  # The agreement check reads the TATT rows drawn above.
  run_step reference_store_agreement 1 \
    "${DATA_VECTOR_DIR:?}/test_accuracy.py" \
    --check-reference-store \
    || { error "STEP FAILED: reference_store_agreement"; return 1; }

fi

# ------------------------------------------------------------------------------
# STAGE 2: SELECTIONS ----------------------------------------------------------
# ------------------------------------------------------------------------------
# The accuracy settings. The MCMC defaults come first (non-Limber, then
# native per probe); each choice goes into the working copies before the
# next selection runs. Then the postprocessing scans, the Limber,
# radial-grid and bias studies and the grid checks.

if begin_stage 2 "selections"; then
  # the resume helpers of stage 1 (archive_incomplete_step.sh); this
  # stage calls invalidate_if_incomplete before the install and plot
  # steps that read the records of earlier steps
  source "${CORE_DIR:?}/shared_test_units/archive_incomplete_step.sh" || return 1

  STEP_THREADS="${THREADS:?}"

  # the non-Limber MCMC setting on the 25 focused N-models points
  #
  # ${RECOMPUTE_OPTION} is unquoted on purpose, here and in every step
  # below: it holds no word or one word (read_options in
  # run_end_to_end.sh). Unquoted, an empty value adds no word to the
  # command; quoted, it would add an empty word '' that argparse
  # rejects ("unrecognized arguments"):
  #   RECOMPUTE_OPTION=""                       -> ... --record FILE
  #   RECOMPUTE_OPTION="--recompute-references" -> ... --record FILE
  #                                                --recompute-references
  #   "${RECOMPUTE_OPTION}", quoted, with ""    -> ... --record FILE ''
  run_step nonlimber_focused "${RANKS:?}" "${SCAN:?}" \
    --mpi \
    --bank focused \
    --record "${RUN_DIR:?}/nonlimber_settings_scan_focused.txt" \
    ${RECOMPUTE_OPTION} || { error "STEP FAILED: nonlimber_focused"; return 1; }

  run_step nonlimber_default 1 "${SCAN:?}" \
    --apply-selection "${RUN_DIR:?}/nonlimber_settings_scan_focused.txt" \
    --yamls "${YAMLS:?}" \
    --change-log "${WORKING_LOG:?}" \
    || { error "STEP FAILED: nonlimber_default"; return 1; }

  # the native MCMC setting of each probe on its 25 focused
  # hybrid-emulator-test points
  for PROBE in shear 3x2pt; do

    run_step "integration_focused_${PROBE:?}" \
      "${RANKS:?}" "${ACCURACY:?}" \
      --select-focused-native \
      --mpi \
      --probe "${PROBE:?}" \
      --output "${RUN_DIR:?}/integration_focused_${PROBE:?}" \
      ${RECOMPUTE_OPTION} \
      || { error "STEP FAILED: integration_focused_${PROBE}"; return 1; }

    run_step "integration_default_${PROBE:?}" 1 \
      "${ACCURACY:?}" \
      --apply-focused-native "${RUN_DIR:?}/integration_focused_${PROBE:?}" \
      --probe "${PROBE:?}" \
      --yamls "${YAMLS:?}" \
      --change-log "${WORKING_LOG:?}" \
      || { error "STEP FAILED: integration_default_${PROBE}"; return 1; }

  done

  # The working copies now hold the MCMC non-Limber and native settings.

  # the native scan: the postprocessing setting at the broad points (timed)
  STEP_THREADS="${TIMING_THREADS:?}"

  # invalidate_if_incomplete INSTALL SCAN ...: on a resume, a scan that
  # did not finish runs again and writes new records, so a finished
  # install of its records must run again too. The helper appends
  # "INSTALL 0" to progress.txt before run_step marks the scan finished.
  # With the last line of each step in progress.txt:
  #   integration_install 1, integration_scan 0 -> "integration_install 0"
  #   integration_install 1, integration_scan 1 -> nothing appended
  #   no line for integration_install           -> nothing appended
  #                                                (it runs after the scan)
  # The same call comes before nonlimber_install, nonlimber_limber_install,
  # bias_install, grid_install and grid_plot below.
  invalidate_if_incomplete integration_install integration_scan || return 1
  run_step integration_scan \
    "${RANKS:?}" "${ACCURACY:?}" \
    --native-mpi \
    --native-output "${RUN_DIR:?}/native" \
    ${RECOMPUTE_OPTION} || warning "TEST FAILED: integration_scan"

  run_step integration_install 1 "${ACCURACY:?}" \
    --install-native "${RUN_DIR:?}/native" \
    || { error "STEP FAILED: integration_install"; return 1; }

  # the non-Limber scan at the broad points: the postprocessing choice
  # among the rows at least as strict as the MCMC default
  invalidate_if_incomplete nonlimber_install nonlimber_scan || return 1
  run_step nonlimber_scan "${RANKS:?}" "${SCAN:?}" \
    --mpi \
    --bank broad \
    --record "${RUN_DIR:?}/nonlimber_settings_scan.txt" \
    ${RECOMPUTE_OPTION} || warning "TEST FAILED: nonlimber_scan"

  run_step nonlimber_install 1 "${SCAN:?}" \
    --install-record "${RUN_DIR:?}/nonlimber_settings_scan.txt" \
    --record "${RUN_FIGURES_DIR:?}/nonlimber_settings_scan.txt" \
    || { error "STEP FAILED: nonlimber_install"; return 1; }

  # Limber at every multipole, per observable, on the focused then the
  # broad points; --install copies both records into the run's figures/
  STEP_THREADS="${THREADS:?}"

  LIMBER_OUT="${RUN_DIR:?}/nonlimber_limber_scan"

  invalidate_if_incomplete nonlimber_limber_install nonlimber_limber_focused nonlimber_limber_broad || return 1
  run_step nonlimber_limber_focused "${RANKS:?}" "${LIMBER:?}" \
    --mpi \
    --bank focused \
    --output-dir "${LIMBER_OUT:?}" \
    || warning "TEST FAILED: nonlimber_limber_focused"

  run_step nonlimber_limber_broad "${RANKS:?}" "${LIMBER:?}" \
    --mpi \
    --bank broad \
    --output-dir "${LIMBER_OUT:?}" \
    || warning "TEST FAILED: nonlimber_limber_broad"

  run_step nonlimber_limber_install 1 "${LIMBER:?}" \
    --install \
    --output-dir "${LIMBER_OUT:?}" \
    || { error "STEP FAILED: nonlimber_limber_install"; return 1; }

  # the radial grid density scan (Table 10, timed): the focused choice
  # goes into the working copies, then the broad points. A failed focused
  # scan stops the run, as the other focused selections of this stage do:
  # the step after it writes the choice as an MCMC default.
  STEP_THREADS="${TIMING_THREADS:?}"

  run_step nonlimber_boost_focused "${RANKS:?}" "${BOOST:?}" \
    --mpi \
    --bank focused \
    --output-dir "${RUN_FIGURES_DIR:?}" \
    ${RECOMPUTE_OPTION} || { error "STEP FAILED: nonlimber_boost_focused"; return 1; }

  run_step nonlimber_boost_default 1 "${BOOST:?}" \
    --apply-selection "${RUN_FIGURES_DIR:?}/nonlimber_boost_scan_focused.txt" \
    --yamls "${YAMLS:?}" \
    --change-log "${WORKING_LOG:?}" \
    || { error "STEP FAILED: nonlimber_boost_default"; return 1; }

  run_step nonlimber_boost_broad "${RANKS:?}" "${BOOST:?}" \
    --mpi \
    --bank broad \
    --output-dir "${RUN_FIGURES_DIR:?}" \
    ${RECOMPUTE_OPTION} || warning "TEST FAILED: nonlimber_boost_broad"

  # The grid checks (timed): per grid and probe the MCMC setting on the
  # focused points, into the working copies; then the broad points.
  STEP_THREADS="${TIMING_THREADS:?}"

  GRID_OUT="${RUN_DIR:?}/accuracy_grid_scan"

  for EFFECT in pk_z pk_k lensing_efficiency fastpt; do

    for PROBE in shear 3x2pt; do

      run_step "grid_focused_${EFFECT:?}_${PROBE:?}" \
        "${RANKS:?}" "${GRID:?}" \
        --mpi \
        --effect "${EFFECT:?}" \
        --likelihood "${PROBE:?}" \
        --bank focused \
        --output-dir "${GRID_OUT:?}" \
        || { error "STEP FAILED: grid_focused_${EFFECT}_${PROBE}"; return 1; }

      run_step "grid_default_${EFFECT:?}_${PROBE:?}" \
        1 "${GRID:?}" \
        --apply-selection "${GRID_OUT:?}/${EFFECT:?}_${PROBE:?}_focused.txt" \
        --yamls "${YAMLS:?}" \
        --change-log "${WORKING_LOG:?}" \
        || { error "STEP FAILED: grid_default_${EFFECT}_${PROBE}"; return 1; }

    done

  done

  for EFFECT in pk_z pk_k lensing_efficiency fastpt; do

    for PROBE in shear 3x2pt; do

      # grid_install and grid_plot (after these loops) use the records
      # of every broad grid scan, so each scan is an input of both
      invalidate_if_incomplete grid_install "grid_broad_${EFFECT:?}_${PROBE:?}" || return 1
      invalidate_if_incomplete grid_plot "grid_broad_${EFFECT:?}_${PROBE:?}" || return 1
      run_step "grid_broad_${EFFECT:?}_${PROBE:?}" \
        "${RANKS:?}" "${GRID:?}" \
        --mpi \
        --effect "${EFFECT:?}" \
        --likelihood "${PROBE:?}" \
        --bank broad \
        --output-dir "${GRID_OUT:?}" \
        || warning "TEST FAILED: grid_broad_${EFFECT}_${PROBE}"

    done

  done

  # the records and their figure go to the run's figures/
  run_step grid_install 1 "${GRID:?}" \
    --install "${GRID_OUT:?}" \
    || { error "STEP FAILED: grid_install"; return 1; }

  run_step grid_plot 1 "${DATA_VECTOR_DIR:?}/plot_accuracy_grid_scans.py" \
    --input "${RUN_FIGURES_DIR:?}" \
    --prefix accuracy_grid_ \
    --output "${RUN_FIGURES_DIR:?}" || warning "TEST FAILED: grid_plot"

  # The quadratic-bias engine study: FKEM against SVD at the study cap,
  # the MCMC cap, 600 and 800, installed into the run's figures/.
  STEP_THREADS="${THREADS:?}"

  BIAS="${RUN_DIR:?}/nonlimber_bias225"
  # bias_install depends on every bias step that runs before it; without
  # --with-fisher the preflight, steps, fisher and contours steps do not
  # run, so they are not among its inputs
  if [ "${WITH_FISHER}" = 1 ]; then
    invalidate_if_incomplete bias_install bias_preflight bias_steps bias_fisher bias_points bias_contours bias_windows bias_compare bias_radial || return 1
  else
    invalidate_if_incomplete bias_install bias_points bias_windows bias_compare bias_radial || return 1
  fi

  if [ "${WITH_FISHER}" = 1 ]; then

    # the study's Fisher matrix again, then new points drawn from it and
    # their contours
    run_step bias_preflight \
      1 "${NONLIMBER:?}" \
      --bias-study preflight \
      --output "${BIAS:?}" || warning "TEST FAILED: bias_preflight"

    run_step bias_steps "${RANKS:?}" "${NONLIMBER:?}" \
      --bias-study steps \
      --mpi \
      --output "${BIAS:?}" || warning "TEST FAILED: bias_steps"

    run_step bias_fisher "${RANKS:?}" "${NONLIMBER:?}" \
      --bias-study fisher \
      --output "${BIAS:?}" \
      --mpi || warning "TEST FAILED: bias_fisher"

    run_step bias_points "${RANKS:?}" "${NONLIMBER:?}" \
      --bias-study points \
      --mpi \
      --output "${BIAS:?}" || warning "TEST FAILED: bias_points"

    run_step bias_contours 1 "${NONLIMBER:?}" \
      --bias-study contours \
      --output "${BIAS:?}" || warning "TEST FAILED: bias_contours"

  else

    # without --with-fisher the points come from the published Fisher
    # matrix
    run_step bias_points \
      "${RANKS:?}" "${NONLIMBER:?}" \
      --bias-study points \
      --mpi \
      --output "${BIAS:?}" \
      --seed-published || warning "TEST FAILED: bias_points"

  fi

  # the clustering windows of the study (Figure 18), at its fiducial
  # --samples 513: the number of wavenumber cuts k_cut, spaced evenly in
  # log k from 0.015 to 4 h/Mpc, np.geomspace(0.015, 4, 513); 513 is the
  # default of the shared study (shared_test_units/nonlimber_bias.py of
  # cosmolike_core), and 129 its minimum. Two neighbouring cuts differ
  # by 1.1%:
  #   k_cut = 0.0150, 0.0152, 0.0153, ..., 3.957, 4.000 h/Mpc
  # Figure 18 plots the high-wavenumber (UV) fraction of the clustering
  # signal at each cut.
  run_step bias_windows "${RANKS:?}" "${NONLIMBER:?}" \
    --bias-study windows \
    --mpi \
    --samples 513 \
    --output "${BIAS:?}" || warning "TEST FAILED: bias_windows"

  run_step bias_compare "${RANKS:?}" "${NONLIMBER:?}" \
    --bias-study compare \
    --output "${BIAS:?}" \
    --mpi || warning "TEST FAILED: bias_compare"

  # the radial grid doubled at two points; records stay in the run folder
  run_step bias_radial "${RANKS:?}" "${NONLIMBER:?}" \
    --bias-study radial \
    --mpi \
    --output "${BIAS:?}" || warning "TEST FAILED: bias_radial"

  run_step bias_install 1 "${NONLIMBER:?}" \
    --bias-study redraw-comparison \
    --output "${BIAS:?}" \
    --install || warning "TEST FAILED: bias_install"

  # The working copies now hold every MCMC default this stage selects.
  #
  # run_joint_refinement.sh (in shared_test_units/ of cosmolike_core,
  # shared by the projects) adds one step, nonlimber_joint: the joint
  # refinement of the non-Limber cap and the integration level (README
  # section "The joint refinement"), on these final settings. source
  # runs it in this shell, so it uses run_step, PROGRESS and the other
  # names of run_end_to_end.sh. When the step finished in an earlier
  # attempt, it first checks the saved record against these settings:
  #   record matches -> "nonlimber_joint 1" stays; run_step skips the step
  #   record differs -> it appends "nonlimber_joint 0"; the step runs again
  source "${CORE_DIR:?}/shared_test_units/run_joint_refinement.sh" || return 1

fi

# ------------------------------------------------------------------------------
# STAGE 4: N-RANDOM-MODELS CHECK -----------------------------------------------
# ------------------------------------------------------------------------------
# The frozen vectors take the defaults that stage 2 wrote into the working
# copies, so they are recomputed first (broad and held rows, then focused
# rows); then the scores and Figure 8.

if begin_stage 4 "N-random-models check"; then

  STEP_THREADS="${THREADS:?}"

  run_step nmodels_frozen_broad "${RANKS:?}" "${GENERATE:?}" \
    --nmodels example2 \
    --mpi \
    || { error "STEP FAILED: nmodels_frozen_broad"; return 1; }

  run_step nmodels_frozen "${RANKS:?}" "${GENERATE:?}" \
    --nmodels-focused example2 \
    --mpi || { error "STEP FAILED: nmodels_frozen"; return 1; }

  # The check itself is a test: a failure gives a warning, the later
  # stages still run, and progress.txt keeps "nmodels 0", so the run
  # ends with status 1.
  COCOA_ACCURACY_NMODELS_FIGURES="${RUN_FIGURES_DIR:?}" \
    run_step nmodels "${RANKS:?}" -m pytest \
    --mpi-nmodels \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${ACCURACY:?}" \
    -k nmodels || warning "TEST FAILED: nmodels"

fi

# ------------------------------------------------------------------------------
# STAGE 5: ACCURACY CHECKS -----------------------------------------------------
# ------------------------------------------------------------------------------
# The complete-model cost diagnostic: a base search on every rank, a
# refined search from it, its figure, the install and Table 17 (timed).

if begin_stage 5 "accuracy checks"; then

  STEP_THREADS="${TIMING_THREADS:?}"

  COST_POINT=largest

  SELECTION="${RUN_FIGURES_DIR:?}/native_integration_selection.txt"


  run_step cost_dry_run 1 "${ACCURACY:?}" diagnose \
    --cost-point "${COST_POINT:?}" \
    --native-selection "${SELECTION:?}" \
    --dry-run || { error "STEP FAILED: cost_dry_run"; return 1; }

  run_step cost_base \
    "${RANKS:?}" "${ACCURACY:?}" diagnose \
    --mpi \
    --cost-point "${COST_POINT:?}" \
    --native-selection "${SELECTION:?}" \
    --output "${RUN_DIR:?}/cost_base" || { error "STEP FAILED: cost_base"; return 1; }

  run_step cost_refined \
    "${COST_RANKS:?}" "${ACCURACY:?}" diagnose \
    --mpi \
    --cost-point "${COST_POINT:?}" \
    --refine-from "${RUN_DIR:?}/cost_base" \
    --native-selection "${SELECTION:?}" \
    --output "${RUN_DIR:?}/cost_refined" \
    ${RECOMPUTE_OPTION} || { error "STEP FAILED: cost_refined"; return 1; }

  run_step cost_plot 1 "${ACCURACY:?}" diagnose \
    --replot "${RUN_DIR:?}/cost_refined" || { error "STEP FAILED: cost_plot"; return 1; }

  run_step cost_install 1 "${ACCURACY:?}" diagnose \
    --install "${RUN_DIR:?}/cost_refined" \
    --cost-point "${COST_POINT:?}" \
    --native-selection "${SELECTION:?}" \
    || { error "STEP FAILED: cost_install"; return 1; }

  # the table of the search (Table 17), from the installed record
  run_step cost_table 1 "${DATA_VECTOR_DIR:?}/cost_diagnostic_table.py" \
    --record "${RUN_FIGURES_DIR:?}/accuracy_diagnostic/diagnostic.json" \
    || warning "TEST FAILED: cost_table"

fi

# ------------------------------------------------------------------------------
# STAGE 6: LCDM VS W0WA --------------------------------------------------------
# ------------------------------------------------------------------------------
# Per probe: the w0wa check (preflight, timing, run), its setting written
# into the working copy of the w0wa example, the CosmoLike postprocessing
# scan, the LCDM baseline and the Table 1 column.

if begin_stage 6 "LCDM vs w0wa"; then

  # --retime requires the timing thread count
  STEP_THREADS="${TIMING_THREADS:?}"

  # Each step below reads the previous step's results. Stop on a missing
  # prerequisite so a failed check cannot leave an older selection in use.
  run_step w0wa_preflight "${RANKS:?}" "${W0WA_SCRIPT:?}" \
    --probe both \
    --preflight \
    --mpi \
    --output "${RUN_W0WA_DIR:?}" \
    || { error "STEP FAILED: w0wa_preflight"; return 1; }

  # Pair baseline and candidate times by point on the same MPI rank.
  run_step w0wa_retime_both "${RANKS:?}" "${W0WA_SCRIPT:?}" \
    --probe both \
    --retime \
    --mpi \
    --output "${RUN_W0WA_DIR:?}" \
    || { error "STEP FAILED: w0wa_retime_both"; return 1; }

  for PROBE in shear 3x2pt; do

    # the working copy of the w0wa example of the probe
    EXAMPLE="${YAMLS:?}/mcmc/EXAMPLE_MCMC3.yaml"

    if [ "${PROBE}" = "3x2pt" ]; then
      EXAMPLE="${YAMLS:?}/mcmc/EXAMPLE_MCMC4.yaml"
    fi

    run_step "w0wa_run_${PROBE:?}" \
      "${RANKS:?}" "${W0WA_SCRIPT:?}" \
      --probe "${PROBE:?}" \
      --run \
      --mpi \
      --output "${RUN_W0WA_DIR:?}" \
      ${RECOMPUTE_OPTION} \
      || { error "STEP FAILED: w0wa_run_${PROBE}"; return 1; }

    run_step "w0wa_apply_${PROBE:?}" 1 "${W0WA_SCRIPT:?}" \
      --probe "${PROBE:?}" \
      --apply-selection \
      --output "${RUN_W0WA_DIR:?}" \
      --yaml "${EXAMPLE:?}" \
      --write-yamls \
      --change-log "${WORKING_LOG:?}" \
      || { error "STEP FAILED: w0wa_apply_${PROBE}"; return 1; }

    # the CosmoLike postprocessing scan at the 25 broad points (CAMB at the
    # MCMC setting), on the working copy written by w0wa_apply
    run_step "w0wa_cosmolike_post_${PROBE:?}" \
      "${RANKS:?}" "${W0WA_SCRIPT:?}" \
      --probe "${PROBE:?}" \
      --cosmolike-postprocessing \
      --mpi \
      --output "${RUN_W0WA_DIR:?}" \
      ${RECOMPUTE_OPTION} || { error "STEP FAILED: w0wa_cosmolike_post_${PROBE}"; return 1; }

    # the LCDM baseline on the broad w0wa points
    run_step "w0wa_lcdm_baseline_${PROBE:?}" \
      "${RANKS:?}" "${DATA_VECTOR_DIR:?}/score_w0wa_broad_baseline.py" \
      --mpi \
      --probe "${PROBE:?}" \
      --output "${RUN_W0WA_DIR:?}" \
      --install || { error "STEP FAILED: w0wa_lcdm_baseline_${PROBE}"; return 1; }

    # the w0waCDM postprocessing column of Table 1 (timed)
    run_step "w0wa_table1_${PROBE:?}" "${RANKS:?}" \
      "${DATA_VECTOR_DIR:?}/score_w0wa_table1_post.py" \
      --mpi \
      --probe "${PROBE:?}" \
      --output "${RUN_W0WA_DIR:?}" \
      || warning "TEST FAILED: w0wa_table1_${PROBE}"

  done

fi

# ------------------------------------------------------------------------------
# STAGE 9: PLOTS ---------------------------------------------------------------
# ------------------------------------------------------------------------------
# The figures of the checks above, written into the run's figures/ and
# w0wa_accuracy/.

if begin_stage 9 "plots"; then

  STEP_THREADS="${THREADS:?}"

  # the points of the native, w0wa, N-models and non-Limber checks
  run_step plot_test_points 1 \
    "${DATA_VECTOR_DIR:?}/plot_test_points.py" \
    --output "${RUN_FIGURES_DIR:?}" || warning "TEST FAILED: plot_test_points"

  run_step plot_nmodels_points 1 \
    "${DATA_VECTOR_DIR:?}/plot_nmodels_points.py" \
    --output "${RUN_FIGURES_DIR:?}" \
    || warning "TEST FAILED: plot_nmodels_points"

  run_step plot_nonlimber_points 1 \
    "${DATA_VECTOR_DIR:?}/plot_nonlimber_points.py" \
    --output "${RUN_FIGURES_DIR:?}" \
    || warning "TEST FAILED: plot_nonlimber_points"

  # the LCDM points and contours and the w0wa Fisher of the run's copies
  run_step plot_space 1 "${DATA_VECTOR_DIR:?}/plot_lcdm_w0wa_space.py" \
    --output "${RUN_FIGURES_DIR:?}/lcdm_w0wa_space.png" \
    --lcdm-points "${RUN_TESTS_DIR:?}/nmodels_focused_example2.npz" \
    --lcdm-contours "${FISHER_DIR:?}/3x2pt/lcdm_accuracy_contours.json" \
    --fisher "${FISHER_DIR:?}/mcmc_w0wa/3x2pt" \
    || warning "TEST FAILED: plot_space"

  # the w0wa record of stage 6, with the N-models scores of stage 4
  run_step plot_w0wa_record 1 "${W0WA_SCRIPT:?}" \
    --probe 3x2pt \
    --plot \
    --output "${RUN_W0WA_DIR:?}" || warning "TEST FAILED: plot_w0wa_record"

  run_step plot_lcdm_w0wa 1 \
    "${DATA_VECTOR_DIR:?}/plot_lcdm_w0wa_accuracy.py" \
    --w0wa-record "${RUN_W0WA_DIR:?}/3x2pt/results.json" \
    --output "${RUN_W0WA_DIR:?}/3x2pt/lcdm_w0wa_accuracy.png" \
    || warning "TEST FAILED: plot_lcdm_w0wa"

  # the CosmoLike postprocessing figure from the stage 6 records
  run_step plot_cosmolike_post 1 \
    "${DATA_VECTOR_DIR:?}/plot_cosmolike_postprocessing.py" \
    --records "${RUN_W0WA_DIR:?}" \
    --output "${RUN_W0WA_DIR:?}" || warning "TEST FAILED: plot_cosmolike_post"

fi

# ------------------------------------------------------------------------------
# END OF THIS PART -------------------------------------------------------------
# ------------------------------------------------------------------------------
# Forget the variables of this part; the shared ones belong to
# run_end_to_end.sh, which forgets them at its end.
unset -v CHECK_FROZEN GENERATE REGION ACCURACY NONLIMBER SCAN
unset -v LIMBER BOOST GRID W0WA_SCRIPT
unset -v TIMING_THREADS CORES COST_RANKS LAUNCHER_TEXT TATT JOINT_MISSING
unset -v LIMBER_OUT BIAS GRID_OUT COST_POINT SELECTION EXAMPLE
unset -v PROBE EFFECT
