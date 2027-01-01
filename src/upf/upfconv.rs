//! QE 7.6 upflib/upfconv.f90, Copyright (C) 2020-2023 Quantum ESPRESSO
//! Foundation. Original code "upf2casino" from Simon Binnie, 2011.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Conversion of a pseudopotential file to UPF version 2, to the UPF with
//! schema or to the tabulated format of CASINO, and its functions as tables.
//! The text of option -h also names the formats of CPMD, FHI and GTH; as in
//! the original the first two are not recognized, and the last one has no
//! data. A function that the file does not contain is an error, where the
//! original reads an array that is not allocated.

use super::casino_pp::CasinoPp;
use super::converters::read_pseudo;
use super::storage::{array, character, column, element, need};
use super::upf_const::{e2, fpi};
use super::{
    atomic_number::atomic_number,
    error::upf_error,
    pseudo_types::pseudo_upf,
    quadrature::{QuadratureError, simpson, simpson_cp90},
    upf_utils::version_compare,
    write_upf_new::write_upf,
};
use crate::fortran::format::Format;
use crate::fortran::formatted_write::{formatted, list_number, write_formatted};
use crate::fortran::list_read::ListValue;
use crate::fortran::stream::{Result, open, record};
use crate::fortran::{FArray, FChar, extent, find};
use crate::math::erf;
use crate::precision::square;
use std::ffi::OsString;
use std::io::Write;

const USAGE: &str = r#" Usage: upfconv -c|-u|-x|-e "pseudopotential file"
        upfconv -h
"#;

const HELP: &str = r#" Converts a pseudopotential file to either upf v.2, xml or CASINO formats.
 Usage: upfconv -c|-u|-x|-e "pseudopotential file"
 Options: -c     convert to CASINO format. MAY OR MAY NOT WORK (LIKELY IT DOES NOT)
 Options: -c     Make sure that the local channel chosen in the CASINO pp file
                 is what you expect
          -u     convert to upf v.2 format
          -x     convert to xml format
          -e     extract GIPAW core wavefunctions if available,
                 wavefunctions, projectors, potential
          -p     write Vloc, betas in plottable format to file,
                 both on the radial grid and Bessel-transformed
          -h     print this message
 The pseudopotential file can be any of the following:
 *.upf or *.UPF      upf (v.1 or 2)
 *.vdb or *.van      Vanderbilt US pseudopotential code format
 *.rrkj3 or *.RRKJ3  Old US pseudopotential format of atomic code
 *.cpi or *.fhi      FHI/abinit formats
 *.gth DOES NOT WORK Goedecker-Teter-Hutter NC pseudo format
 *.cpmd              CPMD format (TYPE=NUMERIC, LOGARITHMIC, CAR, GOEDECKER)
 none of the above   Old PWSCF norm-conserving format
"#;

const CASINO: &str = " UPF to CASINO conversion
 All pseudopotential files generated should be thoroughly checked.
 In particular make sure the local channel chosen in the CASINO pp file is what you expected.
";

const INVALID: &str = r#"
 Usage: upfconv -c|-u|-x|-e|-p "pseudopotential file"
"#;

/// The program upfconv. The STOP statements of the original without a code
/// return to the caller, too, because their exit status is zero.
pub fn upfconv(args: &[OsString], stdout: &mut impl Write, stderr: &mut impl Write) -> Result<()> {
    if args.is_empty() || args.len() > 2 {
        stdout.write_all(USAGE.as_bytes())?;
        return Ok(());
    }
    let conversion = FChar::<2>::from_bytes(args[0].as_encoded_bytes());
    let conversion = conversion.as_bytes();
    if conversion == b"-h" {
        stdout.write_all(HELP.as_bytes())?;
        return Ok(());
    }
    let filein = args.get(1).map(|name| name.as_encoded_bytes());
    let filein = FChar::<256>::from_bytes(filein.unwrap_or_default());
    let filein = filein.trimmed_bytes();
    let prefix_len = [b".UPF".as_slice(), b".upf", b".psml"]
        .into_iter()
        .find_map(|suffix| find(filein, suffix))
        .unwrap_or(filein.len());
    let (suffix, message) = match conversion {
        b"-c" => (b".out".as_slice(), CASINO),
        b"-x" => (b".xml".as_slice(), " conversion to xml format\n"),
        b"-u" => (b".UPF2".as_slice(), " conversion to UPF v.2\n"),
        b"-e" | b"-p" => (b"".as_slice(), ""),
        _ => {
            stdout.write_all(b" Invalid option ")?;
            stdout.write_all(conversion)?;
            stdout.write_all(INVALID.as_bytes())?;
            return Ok(());
        }
    };
    stdout.write_all(message.as_bytes())?;
    if prefix_len < 1 {
        writeln!(stdout, " Empty file, stopping")?;
        return Ok(());
    }
    let fileout = FChar::<256>::from_bytes(&[&filein[..prefix_len], suffix].concat());
    let fileout = fileout.trimmed_bytes();
    stdout.write_all(b" input file: ")?;
    stdout.write_all(filein)?;
    stdout.write_all(b", output file: ")?;
    stdout.write_all(fileout)?;
    writeln!(stdout)?;

    let Some((ierr, mut upf)) = read_pseudo(filein, stdout)? else {
        return Ok(());
    };
    if ierr > 0 {
        writeln!(stdout, " Cannot read file, stopping")?;
        return Ok(());
    }
    match conversion {
        b"-c" => {
            let mut casino = CasinoPp::default();
            if casino.conv_upf2casino(&upf, stderr)? {
                casino.write_casino_tab(&upf, fileout, stdout)?;
            }
        }
        b"-e" => write_files(&upf, fileout, stdout)?,
        b"-p" => {
            plot_ps_loc(&upf, fileout, stdout)?;
            plot_ps_beta(&upf, fileout, stdout)?;
        }
        _ => {
            conv_upf2xml(&mut upf, stdout)?;
            let schema = if conversion == b"-x" {
                b"qe_pp".as_slice()
            } else {
                b"v2".as_slice()
            };
            write_upf(fileout, &upf, Some(schema), None, None, stdout)?;
        }
    }
    Ok(())
}

/// The message with the name of a file that receives data.
fn writing(name: &[u8], stdout: &mut impl Write) -> Result<()> {
    stdout.write_all(&[b"writing: ".as_slice(), name, b"\n"].concat())?;
    Ok(())
}

/// One row of the first columns of an array.
fn row(slot: &Option<FArray<f64, 2>>, n: i32, columns: i32) -> Result<Vec<f64>> {
    (1..=columns).map(|j| element(slot, [n, j])).collect()
}

/// Tables of the wavefunctions, the projectors and the local functions, and
/// of the core wavefunctions if there are GIPAW data.
fn write_files(upf: &pseudo_upf, fileout: &[u8], stdout: &mut impl Write) -> Result<()> {
    let mesh = need(upf.mesh, "mesh")?;
    let nwfc = need(upf.nwfc, "nwfc")?;
    let nbeta = need(upf.nbeta, "nbeta")?;
    for (suffix, kind, format) in [
        (".wfc", "wfc", "(30f12.6)"),
        (".beta", "beta", "(30f12.6)"),
        (".pot", "beta", "(4f12.6)"),
    ] {
        let name = [fileout, suffix.as_bytes()].concat();
        let Ok(mut iunps) = open(&name) else {
            writeln!(stdout, "cannot write {kind} file, stopping")?;
            return Ok(());
        };
        writing(&name, stdout)?;
        let format = Format::parse(format.as_bytes())?;
        for n in 1..=mesh {
            let r = element(&upf.r, [n])?;
            let columns = match suffix {
                ".wfc" => row(&upf.chi, n, nwfc)?,
                ".beta" => row(&upf.beta, n, nbeta)?,
                _ => {
                    let rho_atc = element(&upf.rho_atc, [n])? * fpi * square(r);
                    let (vloc, rho_at) = (element(&upf.vloc, [n])?, element(&upf.rho_at, [n])?);
                    vec![vloc, rho_at, rho_atc]
                }
            };
            record(&mut iunps, &format, &[vec![r], columns].concat())?;
        }
        iunps.flush()?;
    }

    if !need(upf.has_gipaw, "has_gipaw")? {
        let message = "this pseudopotential does not contain gipaw data";
        writeln!(stdout, " Core charge not written: {message}")?;
        return Ok(());
    }
    let (mut heading, mut rows) = (vec![ListValue::Integer(Some(mesh))], Vec::new());
    for j in 1..=need(upf.gipaw_ncore_orbitals, "gipaw_ncore_orbitals")? {
        let label = element(&upf.gipaw_core_orbital_el, [j])?;
        heading.push(character(Some(label)));
        let name = [fileout, label.trimmed_bytes(), b".out"].concat();
        let mut iunps = open(&name)?;
        writing(&name, stdout)?;
        let orbital = core_orbital(upf, mesh, j)?;
        iunps.write_all(orbital.as_bytes())?;
        iunps.flush()?;
        rows.push(orbital);
    }
    let rows = rows.concat();
    // The rows also go to the unit after iunps, which has no name.
    if !rows.is_empty() {
        std::fs::write("fort.1000", &rows)?;
    }
    // write the same, but all in one file for xspectra
    let name = [fileout, b".xspectra"].concat();
    let mut iunps = open(&name)?;
    writing(&name, stdout)?;
    let format = Format::parse(b"('# mesh size',i6,'; core orbitals:',99(a3,', '))")?;
    iunps.write_all(&write_formatted(&format, &heading)?)?;
    iunps.write_all(rows.as_bytes())?;
    iunps.flush()?;
    Ok(())
}

/// The records of one core wavefunction.
fn core_orbital(upf: &pseudo_upf, mesh: i32, j: i32) -> Result<String> {
    let mut rows = String::new();
    for n in 1..=mesh {
        rows += &list_number(element(&upf.r, [n])?);
        rows += &list_number(element(&upf.gipaw_core_orbital, [n, j])?);
        rows += "\n";
    }
    Ok(rows)
}

/// Convert a few variables from UPF v.1 to UPF v.2/xml.
fn conv_upf2xml(upf: &mut pseudo_upf, stdout: &mut impl Write) -> Result<()> {
    let nv = need(upf.nv, "nv")?;
    if version_compare(nv.as_bytes(), b"2.0.1")?.trimmed_bytes() == b"equal" {
        return Ok(());
    }
    upf.nv = Some("2.0.1".into());
    let nwfc = need(upf.nwfc, "nwfc")?;
    if nwfc > 0 {
        if upf.nchi.is_none() {
            upf.nchi = array([nwfc], vec![0; extent(nwfc)])?;
        }
        // The radii of the projectors, as in the original
        for (radii, projectors) in [
            (&mut upf.rcut_chi, &upf.rcut),
            (&mut upf.rcutus_chi, &upf.rcutus),
        ] {
            if radii.is_none() {
                *radii = array([nwfc], column(projectors, nwfc, [1])?.to_vec())?;
            }
        }
        if upf.epseu.is_none() {
            upf.epseu = array([nwfc], vec![0.0; extent(nwfc)])?;
        }
    }
    let has_so = need(upf.has_so, "has_so")?;
    if need(upf.rel, "rel")?.trimmed_bytes().is_empty() {
        let rel = if has_so {
            "full"
        } else if need(upf.zmesh, "zmesh")? > 18.0 {
            "scalar"
        } else {
            "no"
        };
        upf.rel = Some(rel.into());
    }
    if !has_so {
        let mesh = need(upf.mesh, "mesh")?;
        let rmax = element(&upf.r, [mesh])?;
        upf.rmax = Some(rmax);
        let (zmesh, warning) = atomic_number(need(upf.psd, "psd")?.as_bytes())?;
        stdout.write_all(&warning)?;
        let zmesh = f64::from(zmesh);
        upf.zmesh = Some(zmesh);
        let r = element(&upf.r, [1])?;
        if r > 1.0E-16 {
            upf.dx = Some((rmax / r).ln() / f64::from(mesh - 1));
            upf.xmin = Some((r * zmesh).ln());
        }
    }
    Ok(())
}

/// The arguments of the functions in reciprocal space.
fn q_points() -> impl Iterator<Item = f64> {
    const dq: f64 = 0.01;
    const nq: i32 = 4000;
    (1..=nq).map(|iq| f64::from(iq - 1) * dq)
}

/// The integrand of q^2 times the transform of a function. `aux1` is its
/// part without q.
fn integrand(aux: &mut [f64], aux1: &[f64], r: &[f64], q: f64) {
    for ((aux, aux1), r) in aux.iter_mut().zip(aux1).zip(r) {
        *aux = aux1 * (q * r).sin() * q;
    }
}

/// Plots Vloc in both real and reciprocal space and in plottable format,
/// for testing purposes.
///
/// "fileout"-vofr.dat contains r, Vloc(r), Vloc(r)+Ze^2/r, and
/// "fileout"-vofq.dat contains q, q^2*Vloc(q), where f(q) = \int f(r) j_l(qr)
/// r^2 dr.
fn plot_ps_loc(upf: &pseudo_upf, fileout: &[u8], stdout: &mut impl Write) -> Result<()> {
    let row = Format::parse(b"(f10.4,2f25.12)")?;
    let mesh = need(upf.mesh, "mesh")?;
    let r = column(&upf.r, mesh, [1])?;
    let rab = column(&upf.rab, mesh, [1])?;
    let vloc = column(&upf.vloc, mesh, [1])?;
    let ze2 = need(upf.zp, "zp")? * e2;
    let mut file = open(&[fileout, b"-vofr.dat"].concat())?;
    writeln!(file, "#   r,  vloc(r), vloc+Ze^2/r")?;
    for (&r, &vloc) in r.iter().zip(vloc) {
        record(&mut file, &row, &[r, vloc, vloc + ze2 / r.max(0.1)])?;
    }
    file.flush()?;

    // Compute vloc(q=0) for the local potential without the divergence
    let points = r.iter().zip(vloc);
    let aux = points.clone().map(|(r, vloc)| r * (r * vloc + ze2));
    let mut aux: Vec<f64> = aux.collect();
    let msh = r.iter().rposition(|&r| r < 10.0);
    let msh = msh.ok_or("plot_ps_loc: no point of the mesh is below 10")? as i32 + 1;
    let sizes = formatted("('msh, mesh = ',2i5)", &[msh, mesh], &[]);
    stdout.write_all(sizes.as_bytes())?;
    let vq0 = simpson(mesh, &aux, rab)?;
    let vq1 = simpson(msh, &aux, rab)?;

    // Compute q^2*vloc(q). We first store the part of the integrand
    // function independent of q in real space, and then perform the integral
    // after multiplication with the q-dependent part.
    let aux1 = points.map(|(r, vloc)| r * vloc + ze2 * erf(*r));
    let aux1: Vec<f64> = aux1.collect();
    let mut file = open(&[fileout, b"-vofq.dat"].concat())?;
    let title = "('#   q,  q^2*v(q) (mesh)  q^2*v(q) (msh)  v(0) = ',2f15.8)";
    file.write_all(formatted(title, &[], &[vq0, vq1]).as_bytes())?;
    for q in q_points() {
        integrand(&mut aux, &aux1, r, q);
        // here we re-add the analytic fourier transform of the erf function
        let gaussian = ze2 * (-(q * q / 4.0)).exp();
        let vq = simpson(mesh, &aux, rab)? - gaussian;
        let vq2 = simpson(msh, &aux, rab)? - gaussian;
        record(&mut file, &row, &[q, vq, vq2])?;
    }
    file.flush()?;
    Ok(())
}

/// Plots beta projectors in both real and reciprocal space and in plottable
/// format for testing purposes.
///
/// "fileout"-betar-n.dat contains r, beta_n(r), and "fileout"-betaq-n.dat
/// contains q, q^2 beta_n(q), where f(q) = \int f(r) j_l(qr) r^2 dr.
fn plot_ps_beta(upf: &pseudo_upf, fileout: &[u8], stdout: &mut impl Write) -> Result<()> {
    let kkbeta = need(upf.kkbeta, "kkbeta")?;
    let nbeta = need(upf.nbeta, "nbeta")?;
    stdout.write_all(formatted("('kkbeta = ',1i5)", &[kkbeta], &[]).as_bytes())?;
    let row = Format::parse(b"(f10.4,f25.12)")?;
    for nb in 1..=nbeta {
        let filename = [fileout, format!("-betar-{nb}.dat").as_bytes()].concat();
        let mut file = open(&filename)?;
        writeln!(file, "#   r,  vbeta(r,lm)")?;
        let r = column(&upf.r, kkbeta, [1])?;
        for (&r, &beta) in r.iter().zip(column(&upf.beta, kkbeta, [1, nb])?) {
            record(&mut file, &row, &[r, beta])?;
        }
        file.flush()?;
    }

    // Compute q^2*beta(q)
    let row = Format::parse(b"(f10.4,2f25.12)")?;
    let mut aux = vec![0.0; extent(kkbeta)];
    for nb in 1..=nbeta {
        let filename = [fileout, format!("-betaq-{nb}.dat").as_bytes()].concat();
        let mut file = open(&filename)?;
        writeln!(file, "#   q,  q^2*v(q) ((old)  a^2*v(q) (cp90)")?;
        let r = column(&upf.r, kkbeta, [1])?;
        let rab = column(&upf.rab, kkbeta, [1])?;
        let beta = column(&upf.beta, kkbeta, [1, nb])?;
        for q in q_points() {
            integrand(&mut aux, beta, r, q);
            let vq0 = simpson(kkbeta, &aux, rab)?;
            let vq1 = simpson_cp90(kkbeta, &aux, rab);
            if let Err(QuadratureError::Qe(stop)) = &vq1 {
                upf_error(stop.routine.as_bytes(), stop.message.as_bytes(), stop.code)?;
            }
            record(&mut file, &row, &[q, vq0, vq1?])?;
        }
        file.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::error::UpfStop;
    use super::super::write_upf_new::tests::hydrogen;
    use super::*;
    use crate::ph::io_dyn_mat::tests::{Scratch, ramp};

    /// Files whose names have the same beginning.
    struct Files(Scratch);

    impl Files {
        fn new() -> Self {
            Self(Scratch::new("upfconv"))
        }

        fn name(&self) -> String {
            self.0.file("H").display().to_string()
        }

        fn read(&self, suffix: &str) -> String {
            std::fs::read_to_string(self.name() + suffix).unwrap()
        }
    }

    fn answer(args: &[&str]) -> String {
        let args: Vec<_> = args.iter().map(OsString::from).collect();
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        upfconv(&args, &mut stdout, &mut stderr).unwrap();
        assert!(stderr.is_empty());
        String::from_utf8(stdout).unwrap()
    }

    #[test]
    fn a_call_without_a_conversion_only_prints_messages() {
        assert_eq!(answer(&[]), USAGE);
        assert_eq!(answer(&["-u", "a.UPF", "b.UPF"]), USAGE);
        // Two characters of the first argument count.
        assert_eq!(answer(&["-help"]), HELP);
        let expected = r#" Invalid option -z
 Usage: upfconv -c|-u|-x|-e|-p "pseudopotential file"
"#;
        assert_eq!(answer(&["-z", "a.UPF"]), expected);
        let expected = " conversion to UPF v.2\n Empty file, stopping\n";
        assert_eq!(answer(&["-u"]), expected);
        assert_eq!(answer(&["-e", ".UPF"]), " Empty file, stopping\n");
        let files = Files::new();
        let name = files.name();
        let text = answer(&["-p", &format!("{name}.upf")]);
        let first = format!(" input file: {name}.upf, output file: {name}\n");
        assert!(text.starts_with(&first));
        assert!(text.ends_with(" could not be read\n Cannot read file, stopping\n"));
    }

    #[test]
    fn older_data_receive_the_variables_of_version_2() {
        let old = || pseudo_upf {
            nv: Some("".into()),
            rel: Some("".into()),
            nchi: None,
            rcut_chi: None,
            rcutus_chi: None,
            epseu: None,
            ..hydrogen()
        };
        let mut upf = old();
        let mut stdout = Vec::new();
        conv_upf2xml(&mut upf, &mut stdout).unwrap();
        assert_eq!(upf.nv, Some("2.0.1".into()));
        assert_eq!(upf.nchi, array([1], vec![0]).unwrap());
        assert_eq!(upf.rcut_chi, upf.rcut);
        assert_eq!(upf.rcutus_chi, upf.rcutus);
        assert_eq!(upf.epseu, array([1], vec![0.0]).unwrap());
        assert_eq!(upf.rel, Some("no".into()));
        // The points are exp(xmin + (i-1)*dx)/zmesh.
        assert_eq!([upf.rmax, upf.zmesh], [Some(0.5), Some(1.0)]);
        assert_eq!([upf.dx, upf.xmin], [2.0_f64, 0.25].map(|x| Some(x.ln())));

        let mut heavy = old();
        heavy.zmesh = Some(19.0);
        conv_upf2xml(&mut heavy, &mut stdout).unwrap();
        assert_eq!(heavy.rel, Some("scalar".into()));
        assert_eq!(heavy.zmesh, Some(1.0));
        heavy = old();
        heavy.has_so = Some(true);
        conv_upf2xml(&mut heavy, &mut stdout).unwrap();
        assert_eq!(heavy.rel, Some("full".into()));
        assert_eq!(heavy.rmax, Some(0.0));
        // The data of version 2 remain.
        heavy = old();
        heavy.nv = Some("2.0.1".into());
        conv_upf2xml(&mut heavy, &mut stdout).unwrap();
        assert_eq!(heavy.rel, Some("".into()));
        assert!(heavy.nchi.is_none());
        assert!(stdout.is_empty());
    }

    #[test]
    fn the_functions_become_tables() {
        let files = Files::new();
        let name = files.name();
        let mut upf = hydrogen();
        upf.rho_atc = array([2], vec![1.0 / fpi; 2]).unwrap();
        let mut stdout = Vec::new();
        write_files(&upf, name.as_bytes(), &mut stdout).unwrap();
        let table = "    0.250000    1.000000\n    0.500000    2.000000\n";
        assert_eq!(files.read(".wfc"), table);
        assert_eq!(files.read(".beta"), table);
        let expected = "    0.250000   -1.000000    1.000000    0.062500
    0.500000   -2.000000    2.000000    0.250000
";
        assert_eq!(files.read(".pot"), expected);
        let expected = format!(
            "writing: {name}.wfc\nwriting: {name}.beta\nwriting: {name}.pot\n \
             Core charge not written: this pseudopotential does not contain gipaw data\n"
        );
        assert_eq!(String::from_utf8(stdout).unwrap(), expected);

        // Core orbitals without a mesh have a file and a title.
        upf.mesh = Some(0);
        upf.has_gipaw = Some(true);
        upf.gipaw_ncore_orbitals = Some(2);
        upf.gipaw_core_orbital_el = array([2], vec!["1S".into(), "2P".into()]).unwrap();
        let mut stdout = Vec::new();
        write_files(&upf, name.as_bytes(), &mut stdout).unwrap();
        assert_eq!(files.read("2P.out"), "");
        let title = "# mesh size     0; core orbitals: 1S,  2P, \n";
        assert_eq!(files.read(".xspectra"), title);
        let last = ["1S.out", "2P.out", ".xspectra"];
        let last = last.map(|suffix| format!("writing: {name}{suffix}\n"));
        assert!(String::from_utf8(stdout).unwrap().ends_with(&last.concat()));

        let mut stdout = Vec::new();
        write_files(&upf, format!("{name}/H").as_bytes(), &mut stdout).unwrap();
        assert_eq!(stdout, b"cannot write wfc file, stopping\n");
    }

    #[test]
    fn a_coulomb_potential_has_the_transform_of_a_point_charge() {
        let files = Files::new();
        let name = files.name();
        let r: Vec<f64> = (-4..=4).map(|n| 2.0_f64.powi(n)).collect();
        let vloc = r.iter().map(|r| -2.0 / r).collect();
        let mut upf = pseudo_upf {
            mesh: Some(9),
            kkbeta: Some(9),
            rab: array([9], r.clone()).unwrap(),
            r: array([9], r).unwrap(),
            vloc: array([9], vloc).unwrap(),
            beta: array([9, 1], ramp(9, 1.0)).unwrap(),
            ..hydrogen()
        };
        let mut stdout = Vec::new();
        plot_ps_loc(&upf, name.as_bytes(), &mut stdout).unwrap();
        plot_ps_beta(&upf, name.as_bytes(), &mut stdout).unwrap();
        // Only the last point is beyond 10.
        assert_eq!(stdout, b"msh, mesh =     8    9\nkkbeta =     9\n");
        let line = |r: f64, columns: [f64; 2]| {
            let [first, second] = columns.map(|column| format!("{column:25.12}"));
            format!("{r:10.4}{first}{second}\n")
        };
        let text = files.read("-vofr.dat");
        let expected = "#   r,  vloc(r), vloc+Ze^2/r\n".to_owned();
        let expected = expected + &line(0.0625, [-32.0, -12.0]) + &line(0.125, [-16.0, 0.0]);
        assert!(text.starts_with(&expected));
        assert_eq!(text.lines().count(), 10);
        let text = files.read("-vofq.dat");
        let title = "#   q,  q^2*v(q) (mesh)  q^2*v(q) (msh)  v(0) = ";
        let title = format!("{title}{:15.8}{:15.8}\n", 0.0, 0.0);
        assert!(text.starts_with(&(title + &line(0.0, [-2.0; 2]))));
        assert_eq!(text.lines().count(), 4001);
        let text = files.read("-betar-1.dat");
        assert!(text.ends_with(&format!("{:10.4}{:25.12}\n", 16.0, 2.0)));
        let text = files.read("-betaq-1.dat");
        let expected = "#   q,  q^2*v(q) ((old)  a^2*v(q) (cp90)\n".to_owned();
        assert!(text.starts_with(&(expected + &line(0.0, [0.0; 2]))));

        upf.kkbeta = Some(7);
        let error = plot_ps_beta(&upf, name.as_bytes(), &mut stdout).unwrap_err();
        let stop = error.downcast_ref::<UpfStop>().unwrap();
        assert_eq!(stop.routine, b"simpson_cp90");
        assert_eq!(stop.message, b"few mesh points");
    }
}
