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
set -u
attempts=5
apt_opts=(-o Acquire::Retries=3 -o Acquire::http::Timeout=30)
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
  if apt-get "${apt_opts[@]}" update \
     && DEBIAN_FRONTEND=noninteractive apt-get "${apt_opts[@]}" install -y --no-install-recommends "$@"; then
    exit 0
  fi
  [ "$i" -eq "$attempts" ] && break
  if [ "$mirror" = "$azure" ]; then mirror=$archive; else mirror=$azure; fi
  echo "::warning::apt attempt $i/$attempts failed; switching Ubuntu sources to $mirror and retrying in $((i * 15))s"
  use_mirror "$mirror"
  sleep $((i * 15))
done
echo "::error::apt-get install $* failed after $attempts attempts"
exit 1
