#!/bin/bash
# apt-get install that survives an archive.ubuntu.com outage, for the ROS containers in ci.yml.
#
#   .github/scripts/apt-install.sh <package>...
#
# `apt-get update` exits 0 even when every index fetch failed (it only warns), so an outage
# surfaced as "Unable to locate package" from the install. Here update + install are retried
# as a pair, and from the second attempt on the Ubuntu sources point at the Azure mirror that
# GitHub-hosted runners use themselves (azure.archive.ubuntu.com); packages.ros.org is untouched.
set -u
attempts=5
apt_opts=(-o Acquire::Retries=3 -o Acquire::http::Timeout=30)

use_azure_mirror() {
  local f
  for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
    [ -f "$f" ] || continue
    sed -i -E 's#https?://(archive|security)\.ubuntu\.com/ubuntu#http://azure.archive.ubuntu.com/ubuntu#g' "$f"
  done
}

for i in $(seq 1 "$attempts"); do
  if apt-get "${apt_opts[@]}" update \
     && DEBIAN_FRONTEND=noninteractive apt-get "${apt_opts[@]}" install -y --no-install-recommends "$@"; then
    exit 0
  fi
  [ "$i" -eq "$attempts" ] && break
  echo "::warning::apt attempt $i/$attempts failed; switching Ubuntu sources to azure.archive.ubuntu.com and retrying in $((i * 15))s"
  use_azure_mirror
  sleep $((i * 15))
done
echo "::error::apt-get install $* failed after $attempts attempts"
exit 1
