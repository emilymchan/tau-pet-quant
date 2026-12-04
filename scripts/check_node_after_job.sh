#!/bin/bash
# After a job ends, check that its node was freed and is still in service. Slurm queries only,
# so this runs on the login node. Prints OK, or WARNING if the node is drained, down, failing,
# not responding or still cleaning up (e.g. "Kill task failed" makes Slurm drain a node).
#   scripts/check_node_after_job.sh <job id>
job=$1
until ! squeue -j "$job" -h 2>/dev/null | grep -q .; do sleep 30; done
sleep 60  # give Slurm time for its end-of-job clean-up
IFS='|' read -r state nodes <<< "$(sacct -j "$job" -X -n -P -o State,NodeList)"
echo "job $job ended: $state on $nodes"
for node in $(scontrol show hostnames "$nodes"); do
    info=$(scontrol show node "$node")
    node_state=$(grep -oP 'State=\K\S+' <<< "$info")
    reason=$(grep -oP 'Reason=\K.*' <<< "$info")
    ours=$(squeue -w "$node" -u "$USER" -h | wc -l)
    if [[ "$node_state" =~ DRAIN|DOWN|FAIL|NOT_RESPONDING|COMPLETING ]]; then
        echo "WARNING $node: $node_state $reason ($ours of our jobs still on it)"
    else
        echo "OK $node: $node_state, $ours of our jobs still on it"
    fi
done
