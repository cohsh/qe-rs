"""Port2Rust development dependency. See the setup instructions in the README."""

from port2rust_runtime import require

# https://github.com/cohsh/port2rust/tree/b676d154928b228cd0d6c0d6f138032b14b22faa
PIN = "b88b17d54019bf343a03f154894724cd5addfc4a987846cc506d9bb73b80f3a0"
core = require("0.3.3", PIN, contract=1)
