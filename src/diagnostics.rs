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

/// A Fortran STOP with a character code, or a bare STOP for an empty string.
#[derive(Debug)]
pub struct Stop(pub &'static str);

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "STOP {}", self.0)
    }
}

impl std::error::Error for Stop {}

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

/// Call of errore with a message that contains a name from the input. The
/// text lives until the program stops at the error.
pub(crate) fn named_error(routine: &'static str, message: String, code: i32) -> QeError {
    QeError {
        routine,
        message: message.leak(),
        code,
    }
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

impl std::fmt::Display for QeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {} ({})", self.routine, self.message, self.code)
    }
}
impl std::error::Error for QeError {}

impl QeError {
    /// Serial branch of QE 7.6 UtilXlib/error_handler.f90. Copyright (C)
    /// 2002-2025 Quantum ESPRESSO Foundation. GPL-2.0-or-later.
    /// Rust translation, 2026-12-30. Only a program entry writes CRASH.
    pub fn serial_stop(
        &self,
        output: &mut impl std::io::Write,
        diagnostics: &mut impl std::io::Write,
    ) -> std::io::Result<u8> {
        if self.code <= 0 {
            return Ok(0);
        }
        let (routine, message, stdout) =
            stop_records(self.routine.as_bytes(), self.message.as_bytes(), self.code);
        stop_one(
            output,
            diagnostics,
            &stdout,
            Some((&routine, &message, self.code)),
        )
    }
}

/// The UPF and XClib libraries terminate without a CRASH file.
pub fn library_stop(
    error: &(dyn std::error::Error + 'static),
    output: &mut impl std::io::Write,
    diagnostics: &mut impl std::io::Write,
) -> Option<std::io::Result<u8>> {
    use crate::xc::dft_setting_routines::XcSettingsError;
    let stdout = if let Some(XcSettingsError::Stop(stop)) = error.downcast_ref() {
        &stop.stdout
    } else {
        &error.downcast_ref::<crate::upf::error::UpfStop>()?.stdout
    };
    Some(stop_one(output, diagnostics, stdout, None))
}

/// Only the serial errore handler writes a CRASH file before STOP 1.
pub(crate) fn stop_one(
    output: &mut impl std::io::Write,
    diagnostics: &mut impl std::io::Write,
    stdout: &[u8],
    report: Option<(&[u8], &[u8], i32)>,
) -> std::io::Result<u8> {
    use std::io::Write;
    output.write_all(stdout)?;
    output.flush()?;
    if let Some((routine, message, code)) = report {
        let mut crash = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("CRASH")?;
        error_report(&mut crash, b'%', routine, message, code)?;
        crash.flush()?;
    }
    diagnostics.write_all(b"STOP 1\n")?;
    Ok(1)
}

pub(crate) fn error_report(
    output: &mut impl std::io::Write,
    symbol: u8,
    routine: &[u8],
    message: &[u8],
    ierr: i32,
) -> std::io::Result<()> {
    let separator = [symbol; 78];
    output.write_all(b"\n ")?;
    output.write_all(&separator)?;
    output.write_all(b"\n     from ")?;
    output.write_all(routine)?;
    output.write_all(b" : error #")?;
    output.write_all(
        &crate::fortran::formatted_write::integer_field(ierr, 10, None)
            .expect("constant field width"),
    )?;
    output.write_all(b"\n     ")?;
    output.write_all(message)?;
    output.write_all(b"\n ")?;
    output.write_all(&separator)?;
    output.write_all(b"\n\n")
}
