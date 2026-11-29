#!/bin/bash
# bg.sh <logfile> <command...> : run detached so it survives the MeshCentral call
log=$1; shift
cd /home/gixadmin/balni_sim
setsid nohup bash -c "$*" > "$log" 2>&1 < /dev/null &
echo "started pid $!"
