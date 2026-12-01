#!/bin/bash

#SBATCH --job-name=PR
#SBATCH --output=PR-%A_%a.out
#SBATCH --error PR-%A_%a.out.err
#SBATCH --array=1
#SBATCH --nodes=1
#SBATCH --ntasks=94
#SBATCH --ntasks-per-node=94
#SBATCH --ntasks-per-socket=47
#SBATCH --cpus-per-task=1
#SBATCH --time=15:00:00
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_timeifler
#SBATCH --account=timeifler

echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`
echo Slurm job NAME is $SLURM_JOB_NAME
echo Slurm job ID is $SLURM_JOBID
echo Number of task is $SLURM_NTASKS
echo Number of cpus per task is $SLURM_CPUS_PER_TASK

cd "$SLURM_SUBMIT_DIR" || exit 1
# The array index selects an EMUL model. --profile takes a sampled name.
profile_case="${SLURM_ARRAY_TASK_ID:-1}"
case "$profile_case" in
  1) nstw=400; factor=1 ;;
  2) nstw=450; factor=1 ;;
  *) printf "Choose profile case 1 or 2 (got %s).\n" "$profile_case" >&2; exit 1 ;;
esac
if [ -z "${ROOTDIR}" ]; then
  sleep $((5 + profile_case * 15)) # Stagger Cocoa activation.
  source ~/.bashrc
  conda activate cocoa
  source start_cocoa.sh
fi

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 
export MKL_NUM_THREADS=1

ulimit -u 2000000 # require line when nmpi is high

"${CONDA_PREFIX}"/bin/mpirun -n ${SLURM_NTASKS} --oversubscribe \
  -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR -x OMP_NUM_THREADS \
  -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC -x CLIK_PLUGIN \
  -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS -x CLIK_PATH -x CLIK_DATA \
  --mca mpi_yield_when_idle 1 --rank-by slot --map-by slot \
  --mca pml ob1 --mca btl vader,tcp,self --bind-to core:overload-allowed \
  --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0 --report-bindings \
  python "./projects/roman_real/prof/EXAMPLE_EMUL_PROFILE${profile_case}.py" \
    --root ./projects/roman_real/ \
    --cov "chains/EXAMPLE_EMUL_MCMC${profile_case}.covmat" \
    --outroot "EXAMPLE_EMUL_PROFILE${profile_case}" \
    --factor "$factor" --nstw "$nstw" --numpts 15 --profile ns \
    "$@"
