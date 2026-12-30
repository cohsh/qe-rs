//! Structured QE diagnostics. Presentation and MPI termination are integrated separately.

// Preserve the underlying error in each public API's named variant.
macro_rules! wrap_errors {
    ($(#[$attr:meta])* pub enum $target:ident { $($variant:ident($cause:ty)),+ $(,)? }) => {
        $(#[$attr])*
        pub enum $target { $($variant($cause)),+ }
        $crate::diagnostics::wrap_errors!($target, $($variant($cause)),+);
    };
    ($target:ty, $($variant:ident($cause:ty)),+ $(,)?) => {$(
        impl From<$cause> for $target {
            fn from(error: $cause) -> Self {
                Self::$variant(error)
            }
        }
    )+};
}
pub(crate) use wrap_errors;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InfoMessage {
    pub routine: &'static str,
    pub message: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QeError {
    pub routine: &'static str,
    pub message: &'static str,
    pub code: i32,
}

/// Serial I6/ADJUSTL and WRITE records shared by QE 7.6 upf_error and
/// xclib_error. The caller owns its distinct return/STOP condition.
/// Copyright (C) Quantum ESPRESSO group. GPL-2.0-or-later.
pub(crate) fn stop_records(
    calling_routine: &[u8],
    message: &[u8],
    ierr: i32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let routine = crate::fortran::trim(calling_routine).to_vec();
    let message = crate::fortran::trim(message).to_vec();
    let decimal = ierr.to_string();
    let cerr = if decimal.len() > 6 {
        b"******".as_slice()
    } else {
        decimal.as_bytes()
    };
    let separator = [b" ".as_slice(), &[b'%'; 78], b"\n"].concat();
    let stdout = [
        b"\n".as_slice(),
        &separator,
        b"     Error in routine ",
        &routine,
        b" (",
        cerr,
        b"):\n     ",
        &message,
        b"\n",
        &separator,
        b"\n     stopping ...\n",
    ]
    .concat();
    (routine, message, stdout)
}
