"""Port2Rust development dependency. See the setup instructions in the README."""

from port2rust_runtime import require

# https://github.com/cohsh/port2rust/tree/873f6f825f000aafffaa07ecefc39e42a19e3531
PIN = "c5cd4aac17cb0786b8f1bd84ce31782fe7a0b4d95a6e7a03a004ba6767463887"
core = require("0.3.6", PIN, contract=1)
