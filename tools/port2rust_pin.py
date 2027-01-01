"""Port2Rust development dependency. See the setup instructions in the README."""

from port2rust_runtime import require

# https://github.com/cohsh/port2rust/tree/c0eb88ed9c642a490e67f93ada4bfaccef60f23f
PIN = "509f7815d4c5e1627e885b31b4664a6923c6ebdd2ead9467d96c364f92eedda6"
core = require("0.3.4", PIN, contract=1)
