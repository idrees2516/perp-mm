#!/bin/bash
# cargo wrapper with the project-local toolchain env
export RUSTUP_HOME=/home/z/my-project/.toolchain/rustup
export CARGO_HOME=/home/z/my-project/.toolchain/cargo
export PATH=/home/z/my-project/.toolchain/cargo/bin:$PATH
exec cargo "$@"
