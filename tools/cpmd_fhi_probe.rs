//! Differential caller of the readers of the CPMD and FHI formats, which no
//! program of QE 7.6 reaches. The result becomes a UPF file.
#[path = "../src/bin/driver/mod.rs"]
mod driver;

use qe_rs::fortran::list_read::RecordFile;
use qe_rs::upf::cpmd_module::Cpmd;
use qe_rs::upf::fhi::Fhi;
use qe_rs::upf::pseudo_types::{pseudo_upf, reset_upf};
use qe_rs::upf::write_upf_new::write_upf;
use std::io::Write;

fn main() -> std::process::ExitCode {
    driver::run("cpmd-fhi-probe", |input, output, _| {
        let filein = std::env::args().nth(1).ok_or("expected a file name")?;
        let mut file = RecordFile::from_bytes(&std::fs::read(&filein)?);
        let mut upf = pseudo_upf::default();
        reset_upf(&mut upf);
        let mut ierr = 0;
        if filein.contains(".cpmd") {
            ierr = Cpmd::default().read_cpmd(&mut file, &mut upf, input, output)?;
        } else if !Fhi::default().readfhi(&mut file, &mut upf, input, output)? {
            return Ok(());
        }
        writeln!(output, "ierr = {ierr:3}")?;
        if ierr == 0 && upf.zmesh.is_some_and(|zmesh| zmesh > 0.0) {
            let name = format!("{filein}.UPF");
            write_upf(name.as_bytes(), &upf, Some(b"v2"), None, None, output)?;
        }
        Ok(())
    })
}
