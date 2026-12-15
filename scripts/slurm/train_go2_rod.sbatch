#!/usr/bin/env bash
#SBATCH --job-name=go2-rod
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_geforce_rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00

set -euo pipefail
repo_dir="${SLURM_SUBMIT_DIR:?submit from the robot_lab repository root}"
final_dir="$repo_dir/logs/slurm/$SLURM_JOB_ID"
# Checkpoints and event files go to node-local disk; the run is copied to the NFS repository on exit.
run_dir="${GO2_LOCAL_ROOT:-/scratch/$USER}/go2-rod/$SLURM_JOB_ID"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export TMPDIR="/tmp/$USER-go2-rod"
mkdir -p -m 700 "$TMPDIR"
mkdir -p "$run_dir" "$final_dir"
trap 'cp -a "$run_dir"/. "$final_dir"/ && rm -rf "$run_dir"' EXIT
cd "$run_dir"

payload="${GO2_PAYLOAD:-Rod}"
case "$payload" in
    Rod|NoRod|RodTracking|RodPredictive|RodStride|RodContinue|RodQuiet|RodYaw|RodLift|RodPaced|RodSlow|RodUpright|RodTrot3|RodStraight|RodKnee|RodKneeFirm|RodShank|RodShankFirm|RodDelay|RodDelayWide|RodReach|RodReachTrack|RodReachTrack3|RodReachTrackRodOnly|RodWobble|RodWobbleMirror) ;;
    *) echo "Unknown GO2_PAYLOAD: $payload" >&2; exit 2 ;;
esac
"$repo_dir/.venv/bin/python" "$repo_dir/scripts/reinforcement_learning/rsl_rl/train.py" \
    --task "RobotLab-Isaac-Velocity-Flat-Unitree-Go2-${payload}-v0" --viz none physics=newton_mjwarp "$@"

# Each Slurm job has one run directory. Export the final checkpoint with its observation normalizer.
shopt -s nullglob
checkpoints=(logs/rsl_rl/*/*/model_*.pt)
(( ${#checkpoints[@]} )) || { echo "Training produced no checkpoint" >&2; exit 1; }
final_checkpoint=$(printf '%s\n' "${checkpoints[@]}" | sort -V | tail -n 1)
"$repo_dir/.venv/bin/python" "$repo_dir/scripts/tools/export_go2_locomotion.py" "$final_checkpoint"
