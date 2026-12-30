"""Port2Rust development dependency. See the setup instructions in the README."""

from port2rust_runtime import require

PIN = "67e6209f79cf27200e28b17458c3bc2ff9b02a546adaed1f3ef716c8e106e246"
core = require("0.2.0", PIN, contract=1)
