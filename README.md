# Table of contents <a name="table_of_contents"></a>

1. [Running Cosmolike projects (Basic instructions)](#roman_running_cosmolike_projects)
    1. [Jupyter notebooks](#running_notebooks)
    2. [Running the examples](#running_examples)
2. [Baryonic feedback on EXAMPLE_EVALUATE1](#roman_baryonic_feedback)
3. [Running ML emulators](#roman_examples_emul)
    1. [MCMC (Metropolis-Hastings Algorithm)](#emul_mcmc)
    2. [Halofit Comparison](#emul_halofit_comparison)
    3. [Before the large MPI examples](#emul_large_mpi)
    4. [PolyChord](#emul_polychord)
    5. [Nautilus](#emul_nautilus)
        1. [Nautilus proposal options](#nautilus_proposals)
    6. [Emcee](#emul_emcee)
    7. [Sampler Comparison](#emul_sampler_comparison)
    8. [Global Minimizer](#emul_minimizer)
        1. [Minimizer convergence](#emul_minimizer_convergence)
    9. [Profile](#emul_profile)
        1. [The profile range](#emul_profile_range)
        2. [Slurm scripts for profiles](#emul_profile_slurm)
        3. [Profile figures](#emul_profile_figures)
        4. [Priors for profiles](#emul_profile_priors)
4. [Running Hybrid Cosmolike-ML emulators](#roman_examples_emul2)
    1. [Hybrid example files](#emul2_example_files)
    2. [Cobaya MCMC](#emul2_mcmc)
    3. [Minimization and profiles](#emul2_min_profiles)
    4. [Nautilus](#emul2_nautilus)
    5. [Emulator design and optional approximations](#emul2_design)
    6. [MPI across nodes](#mpi_across_nodes)
5. [Training Roman ML emulators](#roman_train__emul)
6. [Unit tests](#unit_tests)
7. [Computing covariances](#computing_covariances)
8. [Exploring notebooks](#notebooks)
9. [Appendix: Which accuracy settings are available?](#accuracy)
10. [Appendix: Which prior cuts do the examples apply?](#accuracy_prior_cuts)
11. [Appendix: Which priors does EuclidEmulator2 need?](#ee2_priors)

## Running Cosmolike projects (Basic instructions) <a name="roman_running_cosmolike_projects"></a> 

From `Cocoa/Readme` instructions:

> [!Note]
> `setup_cocoa.sh` and `compile_cocoa.sh` install the cosmolike projects that `set_installation_options.sh` selects: a commented `IGNORE_*_CODE` key enables a project, and an active key skips it. The shipped file enables roman_real:
> 
>     [Adapted from Cocoa/set_installation_options.sh shell script]
>     #export IGNORE_COSMOLIKE_LSST_Y1_CODE=1
>     #export IGNORE_COSMOLIKE_DES_3PCF_CODE=1
>     export IGNORE_COSMOLIKE_DES_Y3_CODE=1
>     #export IGNORE_COSMOLIKE_DESXPLANCK_CODE=1
>     export IGNORE_COSMOLIKE_ROMAN_FOURIER_CODE=1
>     #export IGNORE_COSMOLIKE_ROMAN_REAL_CODE=1
>     # WARNING: des_y6 is not production ready.
>     #export IGNORE_COSMOLIKE_DES_Y6_CODE=1
>     (...)
>     # Private CosmoLike projects
>     #export IGNORE_COSMOLIKE_LSSTY1XDESI_CODE=1
>     export IGNORE_COSMOLIKE_ROMAN_KL_CODE=1
>     # Generic project for testing CosmoLike cluster code.
>     # DES cluster data are maintained in the DES Y6 project.
>     export IGNORE_COSMOLIKE_DES_CLUSTER_CODE=1
>     (...)
>     export ROMAN_REAL_URL="https://github.com/SBU-COSMOLIKE/cocoa_roman_real.git"
>     export ROMAN_REAL_NAME="roman_real"
>     export ROMAN_REAL_GIT_BRANCH="lowrank_fftlog"
>
> The shipped file pins each project to a branch. To select another revision, set
> only one of its `GIT_COMMIT`, `GIT_BRANCH` or `GIT_TAG` keys: a commit takes
> precedence over a branch, and a branch over a tag.


> [!NOTE]
> If users want to recompile cosmolike, there is no need to rerun the Cocoa general scripts. Instead, run the following three commands:
>
>      source start_cocoa.sh
>
> and
> 
>      source ./installation_scripts/setup_cosmolike_projects.sh
>
> and
> 
>       source ./installation_scripts/compile_all_projects.sh
> 
> or (in case users just want to compile roman_real project)
>
>       source ./projects/roman_real/scripts/compile_roman_real.sh

### Jupyter notebooks <a name="running_notebooks"></a>

> [!TIP]
> Assuming Cocoa is installed on a local (not remote!) machine, type the command below after Step :two: of [Running the examples](#running_examples) to run Jupyter Notebooks.
>
>     jupyter notebook --no-browser --port=8888
>
> The terminal will then show a message similar to the following template:
>
>     (...)
>     [... NotebookApp] Jupyter Notebook 6.1.1 is running at:
>     [... NotebookApp] http://f0a13949f6b5:8888/?token=XXX
>     [... NotebookApp] or http://127.0.0.1:8888/?token=XXX
>     [... NotebookApp] Use Control-C to stop this server and shut down all kernels (twice to skip confirmation).
>
> Now go to the local internet browser and type `http://127.0.0.1:8888/?token=XXX`, where XXX is the previously saved token displayed on the line
> 
>     [... NotebookApp] or http://127.0.0.1:8888/?token=XXX
>
> The project roman_real contains jupyter notebook examples located at `projects/roman_real`.

> [!NOTE]
> The example notebooks load their shared support functions from
> `Cocoa/external_modules/code/cosmolike_core/cosmolike_notebook_utils/`:
> the CAMB run packaged for cosmolike, the data-vector plots, and the
> Fisher-forecast helpers. The notebooks keep only what is specific to
> this project: fiducial values, the compiled-interface calls, and thin
> wrappers binding them to the shared functions.

### Running the examples <a name="running_examples"></a>

To run the example

 **Step :one:**: activate the cocoa Conda environment,  and the private Python environment 

      conda activate cocoa

and

      source start_cocoa.sh
 
 **Step :two:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux
    
        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)
    
        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

 **Step :three:**: The folder `projects/roman_real` contains examples. So, run the `cobaya-run` on the first example following the commands below.

> [!Warning] 
> (Linux only) In some HPC nodes, `numa` can cause you problems. If that is the case,
> replace `numa` with `slot`

- **One model evaluation**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/roman_real/EXAMPLE_EVALUATE1.yaml -f

  - macOS (arm)

         mpirun -n 1 --oversubscribe \
          cobaya-run ./projects/roman_real/EXAMPLE_EVALUATE1.yaml -f

- **MCMC (Metropolis-Hastings Algorithm)**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/roman_real/mcmc/EXAMPLE_MCMC1.yaml -f

  - macOS (arm)
     
          mpirun -n 4 --oversubscribe \
            cobaya-run ./projects/roman_real/mcmc/EXAMPLE_MCMC1.yaml -f


# Baryonic feedback on EXAMPLE_EVALUATE1 <a name="roman_baryonic_feedback"></a>

`EXAMPLE_EVALUATE1.yaml` can apply an external baryonic feedback suppression to the
matter power spectrum via the `bfmt` theory block (SP(k), BCEmu, Flamingo, BACCOemu,
or BCemu2025). By default, the example runs without feedback.

**Step :one:**: ensure the lines below are commented out in `set_installation_options.sh`
before running `setup_cocoa.sh` and `compile_cocoa.sh`. *By default, these lines should
be commented out, but it is worth checking*.

      [Adapted from Cocoa/set_installation_options.sh shell script]
      #export IGNORE_PYSPK_CODE=1     # SP(k)
      #export IGNORE_BCEMU_CODE=1     # BCEmu
      #export IGNORE_FBRE_CODE=1      # FlamingoBaryonResponseEmulator
      #export IGNORE_BACCOEMU_CODE=1  # BACCOemu
      #export IGNORE_BFMT_CODE=1      # Baryon Feedback Theory Block

**Step :two:**: in `EXAMPLE_EVALUATE1.yaml`, uncomment the `bfmt` theory block and select
the model:

      theory:
        bfmt:
          baryon_model: 2 # 1 = SP(k), 2 = BCEmu, 3 = FlamingoEmulator, 4 = BACCOemu, 5 = BCemu2025

**Step :three:**: set `external_baryon_suppression: True` on the `roman_real.cosmic_shear`
likelihood block.

**Step :four:**: uncomment the selected model's parameters in the `params` block and in
the `sampler: evaluate: override` block (the example carries a commented block for each
model).

> [!TIP]
> For the sampled parameters of each model, their validity ranges, and the `bfmt`
> options, see `Cocoa/external_modules/code/baryon_suppression/README.md`.

> [!NOTE]
> [EXAMPLE_EVALUATE3.ipynb](EXAMPLE_EVALUATE3.ipynb) runs six of these methods
> (the three SP(k) relations, BCEmu, Flamingo and BCemu2025) through the `bfmt`
> block on the 3x2pt data vector. It needs the packages of the first step above;
> see [Exploring notebooks](#notebooks).

# Running ML emulators <a name="roman_examples_emul"></a>

Cocoa contains a few transformer- and CNN-based neural network emulators capable of simulating the CMB, cosmolike outputs, matter power spectrum, and distances. The scripts below exemplify their API. To run them, keep the following lines commented out in `set_installation_options.sh` before running `setup_cocoa.sh` and `compile_cocoa.sh`; they are commented out by default.

The data-vector networks in `emulators/` come in two families.
The `*_takahashi_*` networks were trained on CAMB `takahashi` halofit
vectors; the project's CAMB and EMUL2 examples and its synthetic data use
`mead2020`, so chains from the Takahashi-trained examples are not
comparable to them at accuracy-test precision. The `*_hmcode2020_*`
networks were trained on CAMB `mead2020` (HMCode-2020) vectors, the same
nonlinear matter power model as those examples.

      [Adapted from Cocoa/set_installation_options.sh shell script] 
      # keep the # symbol (i.e., leave these environmental keys unset in `set_installation_options.sh`)
      #export IGNORE_EMULTRF_CODE=1              # SaraivanovZhongZhu (SZZ) transformer/CNN-based emulators
      #export IGNORE_EMULTRF_DATA=1              # distance and power networks (EXAMPLE_EMUL_EVALUATE[2,4].yaml and hybrid examples)
      #export IGNORE_NAUTILUS_SAMPLER_CODE=1     # mcmc/EXAMPLE_EMUL_NAUTILUS[1-2].py
      #export IGNORE_POLYCHORD_SAMPLER_CODE=1    # poly/EXAMPLE_EMUL_POLY[1-2].yaml
      #export IGNORE_GETDIST_CODE=1              # Emcee, minimizer and profile scripts, scripts/EXAMPLE_PLOT_COMPARE_CHAINS_EMUL*.py

> [!TIP]
> If one of these keys was active when `setup_cocoa.sh` ran, see the Cocoa
> [FAQ: How can users compile a single external module (not involving Cosmolike)?](https://github.com/CosmoLike/cocoa#appendix_compile_separately)

Now, users must follow all the steps below.

 **Step :one:**: Activate the private Python environment by sourcing the script `start_cocoa.sh`

    source start_cocoa.sh

 **Step :two:**: Ensure OpenMP is **OFF**.

    export OMP_NUM_THREADS=1

 **Step :three:** Run `cobaya-run` on the first emulator example following the commands below.

- **One model evaluation**:

  - Linux
    
        "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by slot \
          cobaya-run ./projects/roman_real/EXAMPLE_EMUL_EVALUATE1.yaml -f

  - macOS (arm)
 
        mpirun -n 1 --oversubscribe \
          cobaya-run ./projects/roman_real/EXAMPLE_EMUL_EVALUATE1.yaml -f

## MCMC (Metropolis-Hastings Algorithm) <a name="emul_mcmc"></a>

We assume Cocoa is activated (`source start_cocoa.sh`), the shell is
Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Ensure OpenMP is **OFF**.

    export OMP_NUM_THREADS=1

**Step :two:**: run `cobaya-run` on the MCMC example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by slot \
        cobaya-run ./projects/roman_real/mcmc/EXAMPLE_EMUL_MCMC1.yaml -r

- macOS (arm)

      mpirun -n 4 --oversubscribe \
        cobaya-run ./projects/roman_real/mcmc/EXAMPLE_EMUL_MCMC1.yaml -r

## Halofit Comparison <a name="emul_halofit_comparison"></a>

The scripts that generated the plots below are provided at `scripts/EXAMPLE_PLOT_COMPARE_CHAINS_EMUL[1-4].py`.

<p align="center">
<img width="750" height="750" alt="project_roman_real_plot_halofit_comparison_1" src="https://github.com/user-attachments/assets/e9779555-e27c-4d19-a1f0-0533267762ab" />
</p>

## Before the large MPI examples <a name="emul_large_mpi"></a>

For multi-node runs, see [MPI across nodes](#mpi_across_nodes).

> [!NOTE]
> **Note on core oversubscription**: an MPI process that is waiting still burns 100% of its
> core, checking for messages in a loop. With more processes than cores, this stalls the
> processes doing real work. Open MPI usually detects this and makes waiting processes give
> up the CPU, but its detection can be fooled. Adding `--mca mpi_yield_when_idle 1` forces
> that behavior; it is harmless otherwise.

## PolyChord <a name="emul_polychord"></a>

We assume Cocoa is activated (`source start_cocoa.sh`), the shell is
Bash, and the current folder is `cocoa/Cocoa/`.

See [Before the large MPI examples](#emul_large_mpi) first.

**Step :one:**: Ensure OpenMP is **OFF**.

    export OMP_NUM_THREADS=1

**Step :two:**: run `cobaya-run` on the PolyChord example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x OMP_DYNAMIC \
        -x ROOTDIR -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES \
        -x CLIK_PLUGIN -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH \
         -x CLIK_DATA --mca mpi_yield_when_idle 1 --rank-by slot --map-by slot \
        --mca pml ob1 --mca btl vader,tcp,self --bind-to core:overload-allowed \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 --report-bindings \
          cobaya-run ./projects/roman_real/poly/EXAMPLE_EMUL_POLY1.yaml -r

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        cobaya-run ./projects/roman_real/poly/EXAMPLE_EMUL_POLY1.yaml -r

## Nautilus <a name="emul_nautilus"></a>

We assume Cocoa is activated (`source start_cocoa.sh`), the shell is
Bash, and the current folder is `cocoa/Cocoa/`.

See [Before the large MPI examples](#emul_large_mpi) first.

**Step :one:**: Ensure OpenMP is **OFF**.

    export OMP_NUM_THREADS=1

**Step :two:**: run the Nautilus example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x OMP_DYNAMIC \
        -x ROOTDIR -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES \
        -x CLIK_PLUGIN -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH \
         -x CLIK_DATA --mca mpi_yield_when_idle 1 --rank-by slot --map-by slot \
        --mca pml ob1 --mca btl vader,tcp,self --bind-to core:overload-allowed \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 --report-bindings \
        python ./projects/roman_real/mcmc/EXAMPLE_EMUL_NAUTILUS1.py \
          --root ./projects/roman_real/ \
          --outroot "EXAMPLE_EMUL_NAUTILUS1" \
          --nlive 2048 \
          --neff 15000 \
          --flive 0.01 \
          --nnetworks 5

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_real/mcmc/EXAMPLE_EMUL_NAUTILUS1.py \
          --root ./projects/roman_real/ \
          --outroot "EXAMPLE_EMUL_NAUTILUS1" \
          --nlive 2048 \
          --neff 15000 \
          --flive 0.01 \
          --nnetworks 5

### Nautilus proposal options <a name="nautilus_proposals"></a>

> [!Warning]
> A Nautilus proposal is a candidate parameter point. Nautilus can reject
> proposals before evaluating the likelihood. These rejections can dominate
> runtime when sampling many parameters and leave the evaluation count flat.
>
> For roughly 50 or more sampled parameters (`N_dim`), the original paper
> cautions that “we do not expect the current version of nautilus to work well”.
> The paper tested version 0.7 and describes a practical limit that depends
> on the likelihood. [Original Nautilus paper, §5.3](https://arxiv.org/html/2306.16923v1#S5.SS3)
>
> - `--split-threshold 20` is an example below the default of `100`.
>   Nautilus tries more subdivisions of its proposal region, which can reduce
>   wasted draws. Tighter regions can miss parts of the posterior. Check
>   convergence and compare posterior estimates across independent runs.
> - `--parallel-sampler` lets MPI workers train proposal networks and draw
>   proposals between batches of likelihood evaluations.
>
> `--resume` inherits these options unless explicitly overridden, and
> restores saved bounds. The split threshold applies to newly built bounds.
> Both options control proposal generation. Nautilus checks that the
> likelihood and priors match the saved input on resume.

## Emcee <a name="emul_emcee"></a>

We assume Cocoa is activated (`source start_cocoa.sh`), the shell is
Bash, and the current folder is `cocoa/Cocoa/`.

See [Before the large MPI examples](#emul_large_mpi) first.

**Step :one:**: Ensure OpenMP is **OFF**.

    export OMP_NUM_THREADS=1

**Step :two:**: run the Emcee example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 51 --oversubscribe \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x OMP_DYNAMIC \
        -x ROOTDIR -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES \
        -x CLIK_PLUGIN -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH \
         -x CLIK_DATA --mca mpi_yield_when_idle 1 --rank-by slot --map-by slot \
        --mca pml ob1 --mca btl vader,tcp,self --bind-to core:overload-allowed \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 --report-bindings \
        python ./projects/roman_real/mcmc/EXAMPLE_EMUL_EMCEE1.py \
          --root ./projects/roman_real/ \
          --outroot "EXAMPLE_EMUL_EMCEE1" \
          --maxfeval 1000000

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_real/mcmc/EXAMPLE_EMUL_EMCEE1.py \
          --root ./projects/roman_real/ \
          --outroot "EXAMPLE_EMUL_EMCEE1" \
          --maxfeval 1000000


The number of steps per MPI worker is $n_{\rm sw} =  {\rm maxfeval}/n_{\rm w}$,
with the number of walkers being $n_{\rm w}={\rm max}(3n_{\rm params},n_{\rm MPI})$.
For proper convergence, each walker should traverse 50 times the autocorrelation length ($\tau$),
which is provided in the header of the output chain file. A reasonable rule of thumb is to assume
$\tau > 200$ and therefore set ${\rm maxfeval} > 10,000 \times n_{\rm w}$.
Finally, the script sets burn-in (per walker) at $5 \times \tau$.

With these numbers, users may ask when `Emcee` is preferable to `Metropolis-Hastings`?
`Emcee` can require more evaluations in total, but its many walkers share them: with one MPI worker per walker, each worker runs fewer evaluations than one `MH` chain.
Therefore, `Emcee` seems well-suited for chains where the evaluation of a single cosmology is time-consuming (and there is no slow/fast decomposition).

What if the user runs an `Emcee` chain with `--maxfeval` insufficient for convergence? `Emcee` saves the chain checkpoint at `chains/outroot.h5`.

## Sampler Comparison <a name="emul_sampler_comparison"></a>

The scripts that generated the plots below are provided at `scripts/EXAMPLE_PLOT_COMPARE_CHAINS_EMUL[1-4].py`.

<p align="center">
<img width="750" height="750" alt="project_roman_real_plot_sampler_comparison_1" src="https://github.com/user-attachments/assets/bad7e26a-fc2b-4370-a11a-1b6aefd0bab9" />
</p>

## Global Minimizer <a name="emul_minimizer"></a>

We assume Cocoa is activated (`source start_cocoa.sh`), the shell is
Bash, and the current folder is `cocoa/Cocoa/`.

See [Before the large MPI examples](#emul_large_mpi) first.

**Step :one:**: Ensure OpenMP is **OFF**.

    export OMP_NUM_THREADS=1

**Step :two:**: run the minimizer example.

The minimizer reimplements `Procoli`, developed by Karwal et al (arXiv:2401.14225).

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 51 --oversubscribe \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x OMP_DYNAMIC \
        -x ROOTDIR -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES \
        -x CLIK_PLUGIN -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH \
         -x CLIK_DATA --mca mpi_yield_when_idle 1 --rank-by slot --map-by slot \
        --mca pml ob1 --mca btl vader,tcp,self --bind-to core:overload-allowed \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 --report-bindings \
        python ./projects/roman_real/min/EXAMPLE_EMUL_MINIMIZE1.py \
          --root ./projects/roman_real/ \
          --outroot "EXAMPLE_EMUL_MIN1" \
          --nstw 450

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_real/min/EXAMPLE_EMUL_MINIMIZE1.py \
          --root ./projects/roman_real/ \
          --outroot "EXAMPLE_EMUL_MIN1" \
          --nstw 450

### Minimizer convergence <a name="emul_minimizer_convergence"></a>

The number of steps per Emcee walker per temperature is $n_{\rm stw}$,
and the number of walkers is $n_{\rm w}={\rm max}(3n_{\rm params},n_{\rm MPI})$.
The minimum number of total evaluations is $3n_{\rm params} \times n_{\rm T} \times n_{\rm stw}$, which can be distributed among $n_{\rm MPI} = 3n_{\rm params}$ MPI processes for faster results.

The scripts that generated the plots below are provided at `scripts/EXAMPLE_PLOT_MIN_COMPARE_CONV.py`

<p align="center">
<img width="750" height="500" alt="compare_min_roman_real" src="https://github.com/user-attachments/assets/1db89ed7-c186-4967-85a6-1f9b59e1f3ce" />
</p>

In the tests of these examples, $n_{\rm stw} \sim 250$ worked reasonably well up to $n_{\rm param} \sim \mathcal{O}(10)$.

## Profile <a name="emul_profile"></a>

We assume Cocoa is activated (`source start_cocoa.sh`), the shell is
Bash, and the current folder is `cocoa/Cocoa/`.

See [Before the large MPI examples](#emul_large_mpi) first.

The profile reads a chain covariance from the [MCMC](#emul_mcmc)
(`--cov`); run it first.

**Step :one:**: Ensure OpenMP is **OFF**.

    export OMP_NUM_THREADS=1

**Step :two:**: run the profile example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 51 --oversubscribe \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x OMP_DYNAMIC \
        -x ROOTDIR -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES \
        -x CLIK_PLUGIN -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH \
         -x CLIK_DATA --mca mpi_yield_when_idle 1 --rank-by slot --map-by slot \
        --mca pml ob1 --mca btl vader,tcp,self --bind-to core:overload-allowed \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 --report-bindings \
        python ./projects/roman_real/prof/EXAMPLE_EMUL_PROFILE1.py \
          --root ./projects/roman_real/ \
          --cov 'chains/EXAMPLE_EMUL_MCMC1.covmat' \
          --outroot "EXAMPLE_EMUL_PROFILE1" \
          --factor 3 --nstw 450 --numpts 10 \
          --profile ns

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_real/prof/EXAMPLE_EMUL_PROFILE1.py \
          --root ./projects/roman_real/ \
          --cov 'chains/EXAMPLE_EMUL_MCMC1.covmat' \
          --outroot "EXAMPLE_EMUL_PROFILE1" \
          --factor 3 --nstw 450 --numpts 10 \
          --profile ns

The profile minimizes its own posterior, which includes weak Gaussian
priors, to find the grid center. Supply `--minfile` only for a saved
minimum computed with the same likelihood and priors.

### The profile range <a name="emul_profile_range"></a>

The argument `factor` specifies the start and end of the parameter being profiled:

    start value ~ minimum value - factor*np.sqrt(np.diag(cov))
    end   value ~ minimum value + factor*np.sqrt(np.diag(cov))

Use ${\rm factor} \sim 3$ for parameters that are well constrained by the data when a covariance matrix is provided.
If `cov` is not supplied, the code estimates one internally from the prior.
If a parameter is poorly constrained or `cov` is not given, use ${\rm factor} \ll 1$.

### Slurm scripts for profiles <a name="emul_profile_slurm"></a>

The EMUL Slurm scripts for
[UArizona](scripts/random_scripts_used_by_dev/EXAMPLE_EMUL_PROFILEX_UOFA.sbatch)
and [Stony Brook](scripts/random_scripts_used_by_dev/EXAMPLE_EMUL_PROFILEX_SBU.sbatch)
select the model with array task 1 (ΛCDM) or 2 ($w_0w_a$CDM).
Pass `--profile` with a sampled parameter name after the script path.
The defaults are `--profile ns` and `--factor 1`. Each task uses its
matching EMUL covariance and computes the grid center as above.

### Profile figures <a name="emul_profile_figures"></a>

The script of the plot below is provided at `projects/roman_real/scripts/EXAMPLE_PLOT_PROFILE2.py`

Profile 1: `Cosmic Shear only (plus weak Gaussian priors)`

<p align="center">
<img width="750" height="500" alt="example_roman_real_profile1" src="https://github.com/user-attachments/assets/2fea9d3c-524a-49d9-ae89-cb2bb26594e9" />
</p>

### Priors for profiles <a name="emul_profile_priors"></a>

> [!Warning]
> When running Profiles, you should not set flat priors on parameters that are not well constrained by the data. 
> By doing that, you then risk having the minimizer select values near the boundary of parameter space. This is a big problem when using emulators, as volume near the
> boundary will be inevitable outside the training range. You can convert a flat prior to a Gaussian one by setting the standard deviation to be $\sigma^2 = (hi - lo)^2/12$,
> where $(lo, hi)$ are the flat prior boundaries. The profile scripts implement a truncated Gaussian prior by adding the following prior block
>
>      prior:
>        # These priors are meant to prevent the sampler to wander far off training
>        g1: "lambda As_1e9: stats.norm.logpdf(As_1e9, loc=2.35, scale=1.6)"
>        g2: "lambda ns: stats.norm.logpdf(ns, loc=0.96, scale=0.05)"
>        g3: "lambda H0: stats.norm.logpdf(H0, loc=70, scale=10.0)"
>        g4: "lambda omegab: stats.norm.logpdf(omegab, loc=0.045, scale=0.012)"
>        g5: "lambda omegam: stats.norm.logpdf(omegam, loc=0.3 , scale=0.25)"
>        g6: "lambda w0pwa: stats.norm.logpdf(w0pwa, loc=-1.0 , scale=1.44)"
>        g7: "lambda w: stats.norm.logpdf(w, loc=-1.0, scale=1.44)"
>        g8: "lambda roman_A1_1: stats.norm.logpdf(roman_A1_1, loc=0, scale=2.5)"
>        g9: "lambda roman_A1_2: stats.norm.logpdf(roman_A1_2, loc=-1.7, scale=2.5)" 
>
> Running Profile also requires emulators trained on larger volumes of the parameter space. 

# Running Hybrid Cosmolike-ML emulators <a name="roman_examples_emul2"></a>

The examples that vary dark energy use the CPL equation of state
$`w(a)=w_0+w_a(1-a)`$, where $a$ is the scale factor, so $`w_0+w_a`$ is
its early-time value. They enforce $`w_0+w_a < -0.4`$, the recommended
upper limit for the linear matter-power emulator. Fixed $\Lambda$CDM uses
$`w_0+w_a=-1`$.

> [!NOTE]
> In the [Roman comparison](tests/data_vector/README.md#emulator_figures),
> full hybrid predictions met the distance target at 24 of 25 focused
> shear draws and 1 of 25 focused 3×2pt draws. A working sampler alone
> does not establish prediction accuracy or posterior convergence.

The `EXAMPLE_EMUL2` examples emulate the background expansion and matter
power spectra. CosmoLike still computes the survey projections, bias and
intrinsic-alignment contributions. Changing n(z) or nuisance parameters does
not require retraining a survey data-vector network.

The shared theory networks live in `external_modules/data/emultrf`. Install
them through the [main Cocoa emulator recipe](https://github.com/CosmoLike/cocoa#cobaya_base_code_examples_emul2).
These networks assume **mnu = 0.06 eV**; do not sample neutrino mass. Their
cold-matter power approximation is not a calibrated massive-neutrino halo
model. Check their training range before widening cosmological priors.

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 4).

  - Linux

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=4; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :four:**: evaluate the first hybrid example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/roman_real/EXAMPLE_EMUL2_EVALUATE1.yaml --force

- macOS (arm)

      mpirun -n 1 --oversubscribe \
        cobaya-run ./projects/roman_real/EXAMPLE_EMUL2_EVALUATE1.yaml --force


The YAML selects the CPU for the distance emulator. Keep BLAS at one thread
per MPI rank (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`); on macOS also
use `VECLIB_MAXIMUM_THREADS=1`. The Python sampler entry points set these
BLAS limits before importing numerical libraries.

### Hybrid example files <a name="emul2_example_files"></a>

| Example | Configuration 1 | Configuration 2 |
|---|---|---|
| Fixed evaluation | [EXAMPLE_EMUL2_EVALUATE1.yaml](EXAMPLE_EMUL2_EVALUATE1.yaml) | [EXAMPLE_EMUL2_EVALUATE2.yaml](EXAMPLE_EMUL2_EVALUATE2.yaml) |
| Cobaya MCMC | [EXAMPLE_EMUL2_MCMC1.yaml](mcmc/EXAMPLE_EMUL2_MCMC1.yaml) | [EXAMPLE_EMUL2_MCMC2.yaml](mcmc/EXAMPLE_EMUL2_MCMC2.yaml) |
| Annealed minimization | [EXAMPLE_EMUL2_MINIMIZE1.py](min/EXAMPLE_EMUL2_MINIMIZE1.py) | [EXAMPLE_EMUL2_MINIMIZE2.py](min/EXAMPLE_EMUL2_MINIMIZE2.py) |
| Parameter profile | [EXAMPLE_EMUL2_PROFILE1.py](prof/EXAMPLE_EMUL2_PROFILE1.py) | [EXAMPLE_EMUL2_PROFILE2.py](prof/EXAMPLE_EMUL2_PROFILE2.py) |
| Nautilus sampling | [EXAMPLE_EMUL2_NAUTILUS1.py](mcmc/EXAMPLE_EMUL2_NAUTILUS1.py) | [EXAMPLE_EMUL2_NAUTILUS2.py](mcmc/EXAMPLE_EMUL2_NAUTILUS2.py) |

Configuration **1** uses `roman_real.cosmic_shear`, NLA, and `example1.dataset`.
Configuration **2** uses `roman_real.combo_3x2pt`, NLA, and `example1.dataset`,
and samples w0waCDM dark energy (`w` ($`w_0`$) in $`U[-2, -0.01]`$ and `w0pwa`
($`w_0+w_a`$) in $`U[-3, -0.4)`$); configuration 1 fixes $`w_0 = -1`$ and
$`w_a = 0`$.

The minimization, profile and Nautilus scripts live in `min/`, `prof/` and
`mcmc/` and read the corresponding `EXAMPLE_EMUL2_EVALUATE1.yaml` or `2.yaml`
at the project root; `--input` selects another evaluate YAML. They require `cocoa_hybrid_sampling.py` from the matching shared core
revision. They do not maintain separate embedded cosmologies. `--check` evaluates
the specified fiducial and prints the sampled parameter order without sampling.
Use an unused `--outroot` for a new run. Nautilus can continue a matching
unfinished checkpoint at the same prefix with `--resume`.

### Cobaya MCMC <a name="emul2_mcmc"></a>

With Cocoa activated in Bash from `cocoa/Cocoa/`, run the first MCMC
example. Use configuration
2 for the second likelihood listed above. Check chain convergence before
interpreting posterior constraints.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: start Cobaya's hybrid MCMC.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        cobaya-run ./projects/roman_real/mcmc/EXAMPLE_EMUL2_MCMC1.yaml

- macOS (arm)

      mpirun -n 4 --oversubscribe \
        cobaya-run ./projects/roman_real/mcmc/EXAMPLE_EMUL2_MCMC1.yaml


### Minimization and profiles <a name="emul2_min_profiles"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: check the hybrid setup before a long run.

```bash
python ./projects/roman_real/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :four:**: search for a minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/roman_real/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_real/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_min1


**Step :five:**: profile `ns` using that saved minimum.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 21 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/roman_real/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/roman_real/chains/hybrid_min1.json --outroot hybrid_profile1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_real/prof/EXAMPLE_EMUL2_PROFILE1.py --profile ns --nstw 200 --numpts 11 --factor 1 --minfile ./projects/roman_real/chains/hybrid_min1.json --outroot hybrid_profile1


The annealed Emcee search follows the DES × Planck template. Its objective
is **−2 log posterior**, including nuisance and cosmological priors; the
profile is therefore a penalized profile, not a pure likelihood profile.
`--nstw` sets steps per walker per temperature. More steps and independent
starts are needed to assess whether a minimum is reliable.

Pass a sampled parameter name with `--profile`, such as `--profile ns`.
`--factor` gives the half-width in proposal standard deviations, clipped to
the prior bounds. `--cov` accepts a covariance whose header lists the sampled
parameters in order; without it, the prior covariance sets the proposal.
The minimum JSON must come from the same evaluate YAML and parameter order.
Older plain-text minimum files are not accepted. Set any additional priors
in the input YAML; these scripts do not insert hidden cosmological priors.

### Nautilus <a name="emul2_nautilus"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: remove GPU access on Linux; these examples use the CPU.

```bash
export CUDA_VISIBLE_DEVICES=""
```

**Step :three:**: run Nautilus as an independent sampling example.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
        -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
        -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
        -x CLIK_PLUGIN -x CUDA_VISIBLE_DEVICES --mca mpi_yield_when_idle 1 \
        --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
        --bind-to core:overload-allowed --report-bindings \
        --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
        python ./projects/roman_real/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

- macOS (arm)

      mpirun -n 12 --oversubscribe \
        python ./projects/roman_real/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000 --outroot hybrid_nautilus1

The [Nautilus proposal options](#nautilus_proposals) also apply here.

Nautilus writes weighted GetDist-compatible rows and a YAML convergence
record. Reaching `--maxfeval` is not convergence. If the budget ends before
any posterior samples are retained, only the checkpoint and a YAML record
with `converged: false` are saved. Its prior transform uses
Cobaya's one-dimensional prior distributions; external prior factors enter
once as additional log weight. Evidence with unnormalized external priors
has that normalization limitation. These examples do not certify emulator
accuracy or posterior convergence.

### Emulator design and optional approximations <a name="emul2_design"></a>

Details on the matter power spectrum emulator designs will be presented in the [emulator_code](https://github.com/CosmoLike/emulators_code) repository.

The networks apply standard neural network techniques to generalize the *syren-new* Eq. 6 of [arXiv:2410.14623](https://arxiv.org/abs/2410.14623) formula for the linear power spectrum (w0waCDM with a fixed neutrino mass of $0.06$ eV) to new models, extended ranges, or higher precision. Similar networks generalize the *syren-Halofit* LCDM nonlinear boost fit (Eq. 11 of [arXiv:2402.17492](https://arxiv.org/abs/2402.17492)).

The optional uncorrected linear `syren-new` and nonlinear
`syren-Halofit` prescriptions change the predicted matter power.
The [Roman emulator comparison](tests/data_vector/README.md#emulator_benchmarks)
uses the benchmark's trained corrections. Test a different prescription
against CAMB on the cosmologies and nuisance settings used for its analysis.

- **Emulator Comparison**

  The scripts that generated the plots below are provided at `scripts/EXAMPLE_PLOT_COMPARE_CHAINS_EMUL[1-4].py`.

  <p align="center">
  <img width="750" height="750" alt="project_roman_real_plot_sampler_comparison_1" src="https://github.com/user-attachments/assets/a85b3fcc-d82c-4c4a-9341-677445a03dd0" />
  </p>


### MPI across nodes <a name="mpi_across_nodes"></a>

> [!NOTE]
> **Running on more than one node.**
>
> 1. **Network interface.** TCP must use an interface routable between compute
>    nodes. The tested UofA exclusion list is
>    `--mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0`; adapt it to the cluster.
>    On the tested UofA nodes this leaves `enp1s0f1np1` available.
>    Before launching, run `unset OMPI_MCA_btl_tcp_if_include` so an
>    inherited inclusion list cannot conflict with the explicit exclusion.
>    Keep `ib0` if routable IP-over-InfiniBand is the intended network. These
>    examples exchange parameter vectors and scalar scores, so communication
>    volume is small; actual scaling still depends on the machine.
> 2. **Environment.** Remote ranks need the same Cocoa paths and libraries:
>    `ROOTDIR`, `PATH`, `LD_LIBRARY_PATH`, `PYTHONPATH`, `CONDA_PREFIX`, OpenMP
>    and BLAS settings, and `CLIK_PATH`/`CLIK_DATA`/`CLIK_PLUGIN` when used.
>    Slurm normally exports the submitting environment (`--export=ALL`).
>    Explicit `-x` options also forward these variables with SSH launchers.
>    Activate Cocoa before launching; build/download flags do not replace
>    runtime paths. All nodes must see the same files at the same paths.
> 3. **Slurm geometry.** Keep `ntasks-per-node × cpus-per-task` within the
>    allocated physical cores per node. Set `OMP_NUM_THREADS` to
>    `SLURM_CPUS_PER_TASK` and use `--map-by numa:pe=${OMP_NUM_THREADS}`.
>    The minimization, profile and Nautilus pool reserves one MPI rank as
>    coordinator; the remaining ranks evaluate the model.

Within a Slurm allocation, first activate Cocoa in Bash on the launch node.
The following steps assume Open MPI 4 and shared installation/data paths.
Omit optional CLIK exports if those variables are not set.

**Step :one:**: match OpenMP threads to the scheduler allocation.

    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"; export OMP_PROC_BIND=close; \
    export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
    export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: launch the hybrid minimizer across the allocated ranks.

```bash
"${CONDA_PREFIX}"/bin/mpirun -n "${SLURM_NTASKS}" \
  --mca pml ob1 --mca btl vader,tcp,self \
  --mca btl_tcp_if_exclude lo,docker0,virbr0 \
  --map-by numa:pe=${OMP_NUM_THREADS} --bind-to core --report-bindings \
  -x ROOTDIR -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX \
  -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
  -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CUDA_VISIBLE_DEVICES \
  python ./projects/roman_real/min/EXAMPLE_EMUL2_MINIMIZE1.py --nstw 200 --outroot hybrid_multinode
```

For a Planck likelihood add `-x CLIK_PATH -x CLIK_DATA -x CLIK_PLUGIN` when
those variables are defined. Follow the cluster's MPI module and Slurm
launch policy; do not oversubscribe a production allocation. Outside Slurm,
supply the hosts and slots with the cluster's `--hostfile` or `--host` recipe.

# Training Roman ML emulators <a name="roman_train__emul"></a>

Emulators for Roman are stored on `emulators/`, usually next to the YAML files used to train them. For example, datavectors required to train an emulator 
with settings similar to

    nla_cosmic_shear/w0wa_hmcode2020_cs_cnn.h5

can be found at

    nla_cosmic_shear/w0wa_hmcode2020_cs_cnn.yaml

The repository `emulators_code` provides the script `dataset_generator_lensing.py` that can generate data vectors for any cosmological project. 

## Compute data vectors to train a cosmic shear data vector emulator

   The script below computes data vectors for cosmic shear (NLA, $w_0w_a$ model, and HMCode2020).

    "${CONDA_PREFIX}"/bin/mpirun -n 10 --oversubscribe \
    -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x OMP_DYNAMIC \
    -x ROOTDIR -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES \
    -x CLIK_PLUGIN -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH \
     -x CLIK_DATA --mca mpi_yield_when_idle 1 --rank-by slot --map-by slot \
    --mca pml ob1 --mca btl vader,tcp,self --bind-to core:overload-allowed \
    --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 --report-bindings \
    python external_modules/code/emulators/emultrf/emultraining/dataset_generator_lensing.py \
      --root projects/roman_real/  \
      --fileroot emulators/nla_cosmic_shear/ \
      --nparams 10000 \
      --yaml 'w0wa_hmcode2020_cs_cnn.yaml' \
      --datavsfile 'w0wa_hmcode2020_dvs_train' \
      --paramfile 'w0wa_hmcode2020_params_train' \
      --failfile  'w0wa_hmcode2020_params_failed_train' \
      --chain 0 \
      --unif 0 \
      --temp 64 \
      --maxcorr 0.15 \
      --freqchk 2000 \
      --loadchk 0 \
      --append 1

- The requested number of data vectors is given by the `--nparams` flag.

- There are two possible samplings.
  - The option `--unif 1` sets the sampling to follow a uniform distribution (respecting parameter boundaries set in the YAML file)
  - The option `--unif 0` sets the sampling to follow a Gaussian distribution with the following options
    -  The covariance matrix is set in the YAML file (keyword `params_covmat_file` inside the `train_args` block).
       For example, the provided YAML selects the Fisher-based *w0wa_fisher_covmat.txt* covariance matrix
    -  Temperature reduces the curvature of the likelihood (`cov = cov/T`) and is set by `--temp` flag 
    -  The correlations of the original covariance matrix are reduced to be less than `--maxcorr`.

- For visualization purposes, setting `--chain 1` sets the script to generate the training parameters without computing the data vectors.

- The output files, in `projects/roman_real/chains/`, are

      # Distribution of training points ready to be plotted by GetDist
      w0wa_hmcode2020_params_train_cs_64.1.txt
      w0wa_hmcode2020_params_train_cs_64.covmat
      w0wa_hmcode2020_params_train_cs_64.paramnames
      w0wa_hmcode2020_params_train_cs_64.ranges

      # Corresponding data vectors
      w0wa_hmcode2020_dvs_train_cs_64.npy
      # Training parameters in which the data vector computation failed
      w0wa_hmcode2020_params_failed_train_cs_64.txt

- The flags `--freqchk`, `--loadchk`, and `--append` are related to checkpoints. 
  - The option `--freqchk` sets the frequency at which the code saves checkpoints (chk).
  - The options `--loadchk` and `--append` specify whether the code loads the parameters and data vectors from a chk.
    In the two cases below, the code determines which remaining data vectors to compute based on the flags saved in the `--failfile` file.
      - Case 1 (`--loadchk 1` and `--append 1`): the code loads params from the chk and appends `~nparams` models to it. 
      - Case 2 (`--loadchk 1` and `--append 0`): the code loads the params.

 

# Unit tests <a name="unit_tests"></a>

The `tests/` folder compares likelihood predictions against stored reference
values, checks for race conditions from OpenMP threading, and measures the
numerical error of the default accuracy settings.
[tests/README.md](tests/README.md) describes the checks, how to run them,
the input data snapshots, and how to refresh them.

# Exploring notebooks <a name="notebooks"></a>

**Armadillo** was chosen to make a convenient Python API for notebook
exploration. This C++ library provides vectors, matrices and three-dimensional
arrays called cubes. A small interface layer connects them to NumPy through
**pybind11**, with **CARMA** handling array conversion. The notebooks expose
intermediate quantities; production calculations use the CLI interfaces.

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Compile the project first; the covariance notebook also needs the optional
covariance build described [below](#computing_covariances).

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: start Jupyter.

```bash
jupyter notebook --no-browser --port=8888
```

**Step :four:**: open the printed URL and choose a notebook below.

**Step :five:**: select **Kernel → Restart Kernel and Run All Cells**.

| Notebook | Contents |
|---|---|
| [EXAMPLE_EVALUATE1.ipynb](EXAMPLE_EVALUATE1.ipynb) | Cosmic shear of `EXAMPLE_EVALUATE1.yaml`: how $`C_\ell^{EE}`$ and $`\xi_\pm`$ respond to cosmology, intrinsic alignment, angular binning, tabulated hydrodynamical feedback and accuracy settings; the likelihood $`\chi^2`$, halofit against EuclidEmulator2, Fisher forecasts, and the wavenumbers each measurement responds to. |
| [EXAMPLE_EVALUATE2.ipynb](EXAMPLE_EVALUATE2.ipynb) | Galaxy–galaxy lensing and clustering of the 3x2pt example `EXAMPLE_EVALUATE2.yaml`: $`C_\ell^{gs}`$, $`\gamma_t`$, $`C_\ell^{gg}`$ with and without the Limber approximation, $`w(\theta)`$, tabulated hydrodynamical feedback, accuracy settings, the 3x2pt $`\chi^2`$, and halofit against EuclidEmulator2. |
| [EXAMPLE_EVALUATE3.ipynb](EXAMPLE_EVALUATE3.ipynb) | Baryonic feedback from the `bfmt` theory block: six methods applied to the 3x2pt data vector, the $`\chi^2`$ of each prediction against the stored data vector, the table `chains/EXAMPLE_EVALUATE3.datavectors`, and one-parameter sweeps of each method's suppression. |
| [EXAMPLE_EVALUATE_COVARIANCE.ipynb](EXAMPLE_EVALUATE_COVARIANCE.ipynb) | G, SSC, cNG, total, separate 1h–4h matter trispectra and matrix diagnostics. |

> [!NOTE]
> `EXAMPLE_EVALUATE3.ipynb` needs the `bfmt` packages of the
> [baryonic feedback section](#roman_baryonic_feedback). Its parameter
> sweeps run CAMB about 130 times and take tens of minutes.

The three data-vector notebooks call the wrappers in
`interface/cosmolike_roman_real_notebook_wrappers.py`; the covariance
notebook calls the survey adapter `covariance/roman_real_covariance.py`.
Read the notebooks in this order:

```mermaid
flowchart TD
  A["EXAMPLE_EVALUATE1: cosmic shear"] --> B["EXAMPLE_EVALUATE2: 3x2pt"]
  B --> C["EXAMPLE_EVALUATE3: bfmt feedback"]
  B --> D["EXAMPLE_EVALUATE_COVARIANCE: G, SSC, cNG"]
  W["cosmolike_roman_real_notebook_wrappers.py"] --> A
  W --> B
  W --> C
  S["roman_real_covariance.py"] --> D
```

Choose the Python kernel from the activated Cocoa environment and restart it
after recompiling. The [covariance guide](covariance/README.md) explains the
forecast files, figures and refinement workflow.


# Computing covariances <a name="computing_covariances"></a>

The covariance tools compute Gaussian (G), super-sample (SSC), connected
non-Gaussian (cNG) and total matrices before scale cuts.
[covariance/README.md](covariance/README.md) explains compilation, the production
CLI, exploratory notebooks, accuracy settings and output files.

# Appendix <a name="appendix"></a>

## FAQ: Which accuracy settings are available? <a name="accuracy"></a>

Data-vector options belong to the selected `likelihood` block. Covariance
options belong to the evaluate YAML's `covariance` block. They use separate
names and settings; changing one does not refine the other.

| Data-vector setting | What it changes |
|---|---|
| `accuracyboost` | Overall interpolation-table resolution. |
| `integration_accuracy` | Quadrature resolution; levels 5/6/7 allow 2048/4096/8192 points per Limber panel. Refine independently of interpolation. |
| `internal_accuracyboost` | C-FAST-PT convolution grid. |
| `nonlimber_accuracyboost` | Non-Limber distance sampling. |
| `pk_z_refinement` | Nested redshift refinement of matter-power inputs. |
| `lmax` | Real-space angular-transform cutoff, where a real-space transform is used. |
| `kmax_boltzmann` | Requested Boltzmann power range; coordinate it with the theory settings. |

`adopt_limber_gg` and `adopt_limber_gs` choose a projection approximation.
`photoz_interpolation_type` chooses how n(z) is interpolated, while
`photoz_zmid_convention` describes the input coordinates. These are modeling
or input-convention choices, not interchangeable accuracy boosts.

`photoz_histogram_akima: 0` retains the original midpoint n(z) reconstruction; `1` selects histogram preparation followed by Akima for source and lens samples. `photoz_histogram_akima_factor` chooses 3 (default), 5 or 7 preparation cells per original uniform bin. See the [reconstruction comparisons and area plots](tests/README.md#optional_studies). The selected first factor never changes with an accuracy boost.


The default data-vector power grid has 1,500 wavenumbers at boost 1.
Covariance alone uses `power_accuracyboost: 8` to prepare 11,993 nodes by
natural cubic interpolation before C linear lookup. Its `accuracy_boost`
refines tables and cutoffs; its `integration_accuracy` independently selects
quadrature levels 0–4. See the complete [covariance accuracy table](covariance/README.md#accuracy-settings).

The MCMC baseline uses integration level 0 and unit shear, lensing and
clustering multipliers. The Roman non-Limber grid uses radial factor 4,
endpoint redshift 4.5 and cap 225, with both early exits disabled. The
CAMB settings for sampling are accuracy boost 1.05, 10 transfer samples per
log interval and a requested maximum wavenumber of 10 Mpc⁻¹. The
[accuracy tests](tests/data_vector/README.md#native_integration) compare
these controls at matched physical points. All 100 focused native-integration
evaluations meet the 0.2 prediction-distance target. Extreme intrinsic-alignment
draws in the broad prior can give much larger differences. The
[75-point comparison](tests/data_vector/README.md#nmodels_results) also
refines the power spectra and native tables.
The [Fisher screen](tests/data_vector/README.md#fom_ladder_results)
selects derivative settings separately.
Check interpolation, quadrature, input-power sampling and transform cutoffs
separately at fixed cosmology and measurement bins. Narrow n(z) overlaps
particularly require a quadrature check; increasing `accuracyboost` alone
is not that check. The [data-vector test guide](tests/data_vector/README.md)
and [covariance test guide](tests/covariance/README.md) state what each set of
tests actually verifies. A passing regression or a larger boost is not a general
claim of survey or Fisher convergence.

## FAQ: Which prior cuts do the examples apply? <a name="accuracy_prior_cuts"></a>

Every example keeps its priors inside the box below, which the unit tests
also use for their parameter points. The EMUL2 examples (the hybrid
emulator) add tighter limits on $`w_0`$ and $`w_0+w_a`$. The neutrino mass
is fixed at $`\Sigma m_\nu = 0.06`$ eV.

| Parameter | CAMB examples | EMUL2 examples |
| --- | --- | --- |
| $`\Omega_m`$ | $`0.2 < \Omega_m < 0.475`$ | same |
| $`A_s`$ | $`1 < 10^9 A_s \le 3.5`$ | same |
| $`H_0`$ | $`H_0 < 85`$ km/s/Mpc | same |
| $`n_s`$ | $`0.89 \le n_s \le 1.04`$ | same |
| $`\Omega_b h^2`$ | $`\Omega_b h^2 < 0.035`$ | same |
| $`w_0`$ | $`-2 < w_0 \le -0.01`$ | $`-1.35 \le w_0 \le -0.01`$ |
| $`w_0+w_a`$ | $`-3 \le w_0+w_a < -0.4`$ | $`-3 \le w_0+w_a \le -0.7`$ |

The YAML `prior` block holds the cuts that a single parameter range cannot
express:

- `emulator_omegabh2_cap`: $`\Omega_b h^2 < 0.035`$;
- `emulator_w_cap` and `emulator_w0pwa_cap`, in the EMUL2 examples: the
  $`w_0`$ and $`w_0+w_a`$ limits;
- `amplitude_cut`: $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8`$ in
  every sampled lens bin, where $`A_s^{\rm fid}`$ and $`b_i^{\rm fid}`$ are
  the fiducial values written in the cut.

A case with a narrower prior keeps that restriction. The analysis cuts and
the trained emulator's support are listed separately in the
[emulator comparison guide](tests/data_vector/README.md#emulator_training_range).

## FAQ: Which priors does EuclidEmulator2 need? <a name="ee2_priors"></a>

The likelihood option `non_linear_emul` selects the nonlinear matter power
spectrum. The examples use `non_linear_emul: 2`, CAMB's HMCode2020. Option 1
multiplies the linear spectrum by the EuclidEmulator2 boost
([Euclid Collaboration: Knabenhans et al. 2021](https://arxiv.org/abs/2010.11288)).

EuclidEmulator2 accepts only the parameter box of its training simulations,
which is much narrower than the
[example priors](#accuracy_prior_cuts). Before you set
`non_linear_emul: 1`, put every sampled prior inside this box:

| Parameter | EuclidEmulator2 range |
| --- | --- |
| $`\Omega_m`$ | $`0.24 \le \Omega_m \le 0.40`$ |
| $`\Omega_b`$ | $`0.04 \le \Omega_b \le 0.06`$ |
| $`A_s`$ | $`1.7 \le 10^9 A_s \le 2.5`$ |
| $`n_s`$ | $`0.92 \le n_s \le 1.00`$ |
| $`h = H_0/100`$ | $`0.61 \le h \le 0.73`$ |
| $`w_0`$ | $`-1.3 \le w_0 \le -0.7`$ |
| $`w_a`$ | $`-0.7 \le w_a \le 0.5`$ |
| $`\Sigma m_\nu`$ | $`0 \le \Sigma m_\nu \le 0.15`$ eV |

> [!Warning]
> Outside this box, EuclidEmulator2 raises an error. With Cobaya's default
> `stop_at_error: False`, the point gets zero likelihood and no message
> appears at the default log level. The box then acts as a hidden prior that
> cuts the posterior at its edges. Keep the fiducial model well inside the
> box, so that Fisher derivatives and test draws around it stay inside too.

The paper validates percent-level accuracy for $`z \le 3`$ and
$`0.01 \le k \le 10\,h/{\rm Mpc}`$. The likelihood asks EuclidEmulator2 only
for $`z < 10`$ and $`8.73\times10^{-3} \le k \le 9.41\,h/{\rm Mpc}`$.
