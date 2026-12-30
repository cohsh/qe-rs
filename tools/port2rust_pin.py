"""Port2Rust development dependency. See the setup instructions in the README."""

from port2rust_runtime import require

# https://github.com/cohsh/port2rust/tree/08916396d15e19eb00b228175df34f944045b4d1
PIN = "793257aa42c0e8fe905927c82e14e76f4dc07bc889241d7d30f10c0c98a1708a"
core = require("0.3.2", PIN, contract=1)
