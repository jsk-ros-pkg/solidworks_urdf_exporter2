#!/bin/bash
# apt-get install that survives a slow or failing Ubuntu mirror, for the ROS containers in ci.yml.
#
#   .github/scripts/apt-install.sh <package>...
#
# `apt-get update` exits 0 even when every index fetch failed (it only warns), so an outage
# surfaced as "Unable to locate package" from the install. Here update + install are retried
# as a pair. The Ubuntu sources start on the Azure mirror that GitHub-hosted runners use
# themselves (azure.archive.ubuntu.com): archive.ubuntu.com has been slow enough to push a
# job past its time limit without ever failing, so falling back only on failure never helped
# there. Each failed attempt switches to the other mirror. packages.ros.org is untouched.
#
# The Azure mirror can slow down too: a connection that keeps trickling a few kB/s never trips
# Acquire::http::Timeout, and the Gazebo install (567 MB, ~15 s on a normal run) has crawled
# for 14 minutes until the job limit cancelled it. So the packages are downloaded first, and
# that download gets $download_limit seconds per attempt; past it the attempt counts as failed
# and the next one goes to the other mirror. The archives are kept in a directory of our own
# ($archives), so a retry only fetches what is still missing: the Docker images' docker-clean
# hook empties /var/cache/apt/archives after every `apt-get update`. Installing (dpkg) is never
# timed out -- killing it would leave a half-configured system -- and it reads only the
# downloaded archives.
set -u
attempts=5
download_limit=120
archives=/var/cache/apt-install-archives
mkdir -p "$archives/partial"
apt_opts=(-o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o "Dir::Cache::Archives=$archives")
install=(install -y --no-install-recommends)
azure=http://azure.archive.ubuntu.com/ubuntu
archive=http://archive.ubuntu.com/ubuntu

use_mirror() {
  local f
  for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
    [ -f "$f" ] || continue
    sed -i -E "s#https?://(azure\.archive|archive|security)\.ubuntu\.com/ubuntu#$1#g" "$f"
  done
}

mirror=$azure
use_mirror "$mirror"
for i in $(seq 1 "$attempts"); do
  timed_out=false
  if apt-get "${apt_opts[@]}" update; then
    timeout "$download_limit" apt-get "${apt_opts[@]}" "${install[@]}" --download-only "$@"
    status=$?
    if [ "$status" -eq 0 ]; then
      DEBIAN_FRONTEND=noninteractive apt-get "${apt_opts[@]}" "${install[@]}" "$@" && exit 0
    elif [ "$status" -eq 124 ]; then
      timed_out=true
    fi
  fi
  [ "$i" -eq "$attempts" ] && break
  if [ "$mirror" = "$azure" ]; then mirror=$archive; else mirror=$azure; fi
  use_mirror "$mirror"
  if $timed_out; then
    # a slow transfer, not an outage: retry at once
    echo "::warning::apt download attempt $i/$attempts still running after ${download_limit}s; switching Ubuntu sources to $mirror and retrying"
  else
    echo "::warning::apt attempt $i/$attempts failed; switching Ubuntu sources to $mirror and retrying in $((i * 15))s"
    sleep $((i * 15))
  fi
done
echo "::error::apt-get install $* failed after $attempts attempts"
exit 1
