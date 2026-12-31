#!/usr/bin/env bash
# Usage: build.sh BAZEL_COMMAND ARGS...   runs Bazel for the probe with its files kept in the scratchpad.
cd /home/blewf/git/xla-sched-probe
OUT=/tmp/claude-1000/s/451842053319/scratchpad/xla_probe/bazel
export USE_BAZEL_VERSION=9.3.3 BAZELISK_HOME=/tmp/claude-1000/s/451842053319/scratchpad/xla_probe/bazelisk
cmd=$1; shift
/nix/store/v20hic8n6817zkg40zfd2k2n7bilmaxj-bazelisk-1.31.0/bin/bazelisk --output_user_root=$OUT $cmd "$@"
