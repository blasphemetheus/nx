#!/usr/bin/env bash
# Builds the probe with the clang of the surrounding shell. Run inside devenv shell.
P=/tmp/claude-1000/s/451842053319/scratchpad/xla_probe
bash $P/build.sh build -c opt --config=clang_local \
  --@rules_ml_toolchain//common:stdlib=libstdc++ --@rules_ml_toolchain//common:static_libcxx=false \
  --repo_env=CLANG_COMPILER_PATH=$(which clang) --repo_env=CC=$(which clang) \
  --noincompatible_strict_action_env --action_env=PATH="$PATH" --host_action_env=PATH="$PATH" \
  --@com_google_protobuf//bazel/toolchains:allow_nonstandard_protoc \
  //xla/tools/sched_probe:sched_probe
