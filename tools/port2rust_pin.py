"""Port2Rust development dependency. See the setup instructions in the README."""

from port2rust_runtime import require

# https://github.com/cohsh/port2rust/tree/34b3e3bb0a07be10b4d8e8cbd72469d2fadf1df7
PIN = "1e205ca88419e9c84749c3514770b08e0edc836b5852c503d08d8e87f5d5ad43"
core = require("0.3.0", PIN, contract=1)
