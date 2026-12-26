#!/bin/bash
#SBATCH --job-name=xor-pilot
#SBATCH --partition=cpu
#SBATCH --gres=gpu:0
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=exploration/runs/logs/%j.log
#SBATCH --open-mode=append
#SBATCH --no-requeue

set -eo pipefail
umask 077
die() { echo "$*" >&2; exit 2; }

[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && -n ${SLURM_SUBMIT_DIR:-} ]] ||
    die "Submit with sbatch from the repository root."
cd "$SLURM_SUBMIT_DIR"
[[ -f run.py && -f exploration/pilot.sbatch && -d exploration/runs/logs ]] ||
    die "Expected the repository root and exploration/runs/logs/."

case ${1:-} in
    existing)  entry=exploration.existing.pilot ;;
    synthetic) entry=exploration.synthetic.pilot ;;
    neural)
        entry=exploration.neural.coverage
        [[ ${2:-} == --session-dir && -d ${3:-} && -r ${3:-} && -x ${3:-} ]] ||
            die "Use neural --session-dir <readable ALF directory> or neural --session-dir <readable ONE parts directory> --one-parts."
        ;;
    *) die "Expected existing, synthetic or neural." ;;
esac
shift
for arg in "$@"; do
    # Reserve --out-dir, including argparse's abbreviated and --key=value forms.
    if [[ $arg == --* && --out-dir == "${arg%%=*}"* ]]; then
        die "The job sets --out-dir; do not pass it or a -- separator."
    fi
done

job_dir="$PWD/exploration/runs/$SLURM_JOB_ID"
mkdir "$job_dir"
mkdir "$job_dir"/{results,tmp,cache}
echo "Job $SLURM_JOB_ID: $entry -> $job_dir/results"

source /usr/share/Modules/init/bash
module load anaconda3-2023.03
eval "$(conda shell.bash hook)"
conda activate xor
set -u

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export TMPDIR="$job_dir/tmp" XDG_CACHE_HOME="$job_dir/cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export HF_HOME="$XDG_CACHE_HOME/hf" HF_DATASETS_CACHE="$XDG_CACHE_HOME/hf/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

exec python -B -u -m "$entry" "$@" --out-dir "$job_dir/results"
