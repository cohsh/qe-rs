"""Port2Rust development dependency. See the setup instructions in the README."""

from port2rust_runtime import require

# https://github.com/cohsh/port2rust/tree/872c0fa5aadca89312a3ad4b9850ac6e3baf02dc
PIN = "a15fc212eb59ddb6029073b68b1a2913f0f1e9c2382cbbacc74187b64569d092"
core = require("0.3.1", PIN, contract=1)
