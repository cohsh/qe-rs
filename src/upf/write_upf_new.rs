//! QE 7.6 upflib/write_upf_new.f90, Copyright (C) 2020 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Pseudopotential files as UPF v.2 or, with the schema qe_pp, as xml. The
//! module variables v2 and iun are the fields of one value that the routines
//! share. A part of upf that the file needs but that was never defined is an
//! error here; the original writes what its memory holds. A call without a
//! schema always means qe_pp, and an unknown schema is an error; the original
//! keeps what the last call left.

use super::error::upf_error;
use super::pseudo_types::{pseudo_config, pseudo_upf};
use super::read_ps::filename_path;
use super::read_upf_new_module::{capitalize_if_v2, numbered_tag};
use super::storage::{add, allocated, column, element, mul, need, pair_index, sub};
use super::xmltools::{XmlTools, i2c, l2c, r2c, written, xml_protect};
use crate::fortran::formatted_write::{formatted, list_number};
use crate::fortran::list_read::RecordFile;
use crate::fortran::stream::Result;
use crate::fortran::{FArray, FChar, trim};
use std::io::Write;

/// The version of the original distribution, include/qe_version.h.
pub const version_number: &str = "7.6";

const QE_PP_URI: &str = "http://www.quantum-espresso.org/ns/qes/qe_pp-1.0";
const XSI: &str = "http://www.w3.org/2001/XMLSchema-instance";
const XSD_VERSION: &str = "QE_PP-1.0";

/// The scalar values of the generic interfaces add_attr and xmlw_writetag.
trait Scalar {
    fn text(self) -> Vec<u8>;
}

impl Scalar for i32 {
    fn text(self) -> Vec<u8> {
        i2c(self)
    }
}

impl Scalar for bool {
    fn text(self) -> Vec<u8> {
        l2c(self)
    }
}

impl Scalar for f64 {
    fn text(self) -> Vec<u8> {
        r2c(self)
    }
}

impl<const N: usize> Scalar for FChar<N> {
    fn text(self) -> Vec<u8> {
        self.trimmed_bytes().to_vec()
    }
}

impl Scalar for &str {
    fn text(self) -> Vec<u8> {
        self.as_bytes().to_vec()
    }
}

impl Scalar for Vec<u8> {
    fn text(self) -> Vec<u8> {
        self
    }
}

/// Values with the names that they have in the file.
type Named<const N: usize> = [(&'static str, Option<Vec<u8>>); N];

/// The variables that follow each other in both headers.
fn properties(upf: &pseudo_upf) -> Named<9> {
    [
        ("is_ultrasoft", upf.tvanp),
        ("is_paw", upf.tpawp),
        ("is_coulomb", upf.tcoulombp),
        ("has_so", upf.has_so),
        ("has_wfc", upf.has_wfc),
        ("has_gipaw", upf.has_gipaw),
        ("paw_as_gipaw", upf.paw_as_gipaw),
        ("core_correction", upf.nlcc),
        ("with_metagga_info", upf.with_metagga_info),
    ]
    .map(|(name, value)| (name, value.map(Scalar::text)))
}

/// The last variables of both headers.
fn sizes(upf: &pseudo_upf) -> Named<9> {
    [
        ("total_psenergy", upf.etotps.map(Scalar::text)),
        ("wfc_cutoff", upf.ecutwfc.map(Scalar::text)),
        ("rho_cutoff", upf.ecutrho.map(Scalar::text)),
        ("l_max", upf.lmax.map(Scalar::text)),
        ("l_max_rho", upf.lmax_rho.map(Scalar::text)),
        ("l_local", upf.lloc.map(Scalar::text)),
        ("mesh_size", upf.mesh.map(Scalar::text)),
        ("number_of_wfc", upf.nwfc.map(Scalar::text)),
        ("number_of_proj", upf.nbeta.map(Scalar::text)),
    ]
}

/// The indices of the wavefunctions in the lists of valence states.
fn valence(upf: &pseudo_upf) -> Result<Vec<[i32; 1]>> {
    let mut states = Vec::new();
    for nw in 1..=need(upf.nwfc, "nwfc")? {
        if element(&upf.oc, [nw])? >= 0.0 {
            states.push([nw]);
        }
    }
    Ok(states)
}

fn expansion_values<'a, const R: usize>(
    values: &'a Option<FArray<f64, R>>,
    name: &str,
) -> Result<&'a [f64]> {
    allocated(values)
        .map_err(|_| format!("write_upf: missing {name} for UPF v.2"))?
        .as_defined_slice()
        .map_err(|_| format!("write_upf: undefined {name} for UPF v.2").into())
}

/// The module variables: the file that xmltools keeps open, and whether it
/// is a UPF v.2 file rather than one with the xml schema.
struct WriteUpfNew {
    xml: XmlTools,
    v2: bool,
}

/// Write the pseudopotential to the file `filename`.
///
/// `schema` is qe_pp, the default, or V2; `conf` is the configuration that
/// generated the pseudopotential, and `u_input` the input of that program.
pub fn write_upf(
    filename: &[u8],
    upf: &pseudo_upf,
    schema: Option<&[u8]>,
    conf: Option<&pseudo_config>,
    u_input: Option<&mut RecordFile>,
    stdout: &mut impl Write,
) -> Result<()> {
    let schema_ = FChar::<5>::from_bytes(schema.unwrap_or(b"qe_pp"));
    let v2 = match schema_.trimmed_bytes() {
        b"qe_pp" | b"QE_PP" => false,
        b"V2" | b"v2" | b"upf" | b"UPF" => true,
        _ => return Err(format!("write_upf: unknown schema {schema_}").into()),
    };
    // The schema carries nqf but omits both arrays. Resolve the full lists
    // for UPF v.2 before opening the destination.
    let expansion = if v2 && need(upf.nqf, "nqf")? > 0 {
        Some((
            expansion_values(&upf.qfcoef, "augmentation coefficients")?,
            expansion_values(&upf.rinner, "inner radii")?,
        ))
    } else {
        None
    };
    let xml = XmlTools::new();
    let mut file = WriteUpfNew { xml, v2 };
    if file.xml.xml_open_file(&filename_path(trim(filename))?) == -1 {
        upf_error(b"write_upf", b"cannot open file", 1)?;
    }
    if v2 {
        file.attr("version", need(upf.nv, "nv")?);
        file.open("UPF")?;
        file.write_pp_info_v2(upf, conf, u_input, stdout)?;
        file.write_pp_header_v2(upf)?;
    } else {
        file.attr("version", "1.0");
        file.attr("encoding", "UTF-8");
        file.tag("xml", "?")?;
        let location = format!("{QE_PP_URI} {QE_PP_URI}.xsd");
        file.attr("xsi:schemalocation", location.as_str());
        file.attr("xmlns:xsi", XSI);
        file.attr("xmlns:qe_pp", QE_PP_URI);
        file.open("qe_pp:pseudo")?;
        file.tag("xsd_version", XSD_VERSION)?;
        file.write_pp_info_schema(upf, conf, u_input, stdout)?;
        file.write_pp_header_schema(upf)?;
    }
    file.write_pp_mesh(upf)?;
    let mesh = need(upf.mesh, "mesh")?;
    if need(upf.nlcc, "nlcc")? {
        file.attr("size", mesh);
        file.vector("pp_nlcc", column(&upf.rho_atc, mesh, [1])?)?;
    }
    if !need(upf.tcoulombp, "tcoulombp")? {
        file.attr("size", mesh);
        file.vector("pp_local", column(&upf.vloc, mesh, [1])?)?;
    }
    file.write_pp_semilocal(upf)?;
    file.write_pp_nonlocal(upf, expansion)?;
    file.write_pp_pswfc(upf)?;
    file.write_pp_full_wfc(upf)?;
    file.attr("size", mesh);
    file.vector("pp_rhoatom", column(&upf.rho_at, mesh, [1])?)?;
    file.write_pp_metagga(upf)?;
    file.write_pp_spinorb(upf)?;
    file.write_pp_paw(upf)?;
    file.write_pp_gipaw(upf)?;
    // The first tag, qe_pp:pseudo or UPF.
    file.close()?;
    file.xml.xml_closefile()?;
    for message in file.xml.take_message_bytes() {
        stdout.write_all(&[message.as_slice(), b"\n"].concat())?;
    }
    Ok(())
}

/// Statements of the routines below. Every tag of a v.2 file is in capitals,
/// so that all names go through capitalize_if_v2.
impl WriteUpfNew {
    fn attr(&mut self, name: &str, value: impl Scalar) {
        self.xml.add_c_attr(name.as_bytes(), &value.text());
    }

    fn open(&mut self, tag: impl AsRef<[u8]>) -> Result<()> {
        let tag = capitalize_if_v2(self.v2, tag.as_ref());
        written(self.xml.xmlw_opentag(&tag, false, false))
    }

    fn close(&mut self) -> Result<()> {
        Ok(self.xml.xmlw_closetag(None, false)?)
    }

    fn tag(&mut self, tag: impl AsRef<[u8]>, value: impl Scalar) -> Result<()> {
        let tag = capitalize_if_v2(self.v2, tag.as_ref());
        written(self.xml.writetag_c(&tag, &value.text(), false))
    }

    fn vector(&mut self, tag: impl AsRef<[u8]>, values: &[f64]) -> Result<()> {
        let tag = capitalize_if_v2(self.v2, tag.as_ref());
        let values = FArray::from_vec([values.len()], [1], values.to_vec())?;
        written(self.xml.writetag_rv(&tag, &values, false))
    }

    /// A record with the format (4x,a).
    fn line(&mut self, text: &[&[u8]]) -> Result<()> {
        let record = [b"    ".as_slice(), &text.concat(), b"\n"].concat();
        Ok(self.xml.write_records(&record)?)
    }

    fn numbers(&mut self, format: &str, integers: &[i32], reals: &[f64]) -> Result<()> {
        let records = formatted(format, integers, reals);
        Ok(self.xml.write_records(records.as_bytes())?)
    }

    /// A list-directed WRITE.
    fn list(&mut self, values: &[f64]) -> Result<()> {
        let mut record: String = values.iter().copied().map(list_number).collect();
        record.push('\n');
        Ok(self.xml.write_records(record.as_bytes())?)
    }

    /// A state with its quantum numbers n and l, the occupation, both core
    /// radii and the energy.
    fn state(&mut self, els: FChar<2>, numbers: [i32; 2], values: [f64; 4]) -> Result<()> {
        let mut record = [b"    ".as_slice(), els.as_bytes()].concat();
        let format = "(2i3,f6.2,2f11.3,1f13.6)";
        record.extend(formatted(format, &numbers, &values).bytes());
        Ok(self.xml.write_records(&record)?)
    }

    fn configuration(&mut self, conf: &pseudo_config) -> Result<()> {
        for nb in 1..=need(conf.nwfs, "nwfs")? {
            let index = [nb];
            self.state(
                element(&conf.els, index)?,
                [element(&conf.nns, index)?, element(&conf.lls, index)?],
                [
                    element(&conf.ocs, index)?,
                    element(&conf.rcut, index)?,
                    element(&conf.rcutus, index)?,
                    element(&conf.enls, index)?,
                ],
            )?;
        }
        let pseud = need(conf.pseud, "pseud")?;
        self.line(&[b"Pseudization used: ", pseud.trimmed_bytes()])
    }
}

impl WriteUpfNew {
    fn write_pp_info_schema(
        &mut self,
        upf: &pseudo_upf,
        conf: Option<&pseudo_config>,
        u_input: Option<&mut RecordFile>,
        stdout: &mut impl Write,
    ) -> Result<()> {
        self.open("pp_info")?;
        let generated = need(upf.generated, "generated")?;
        self.tag("generated", xml_protect(generated.as_bytes()))?;
        self.attr("NAME", "QE Atomic Code");
        self.attr("VERSION", version_number);
        let author = need(upf.author, "author")?;
        self.tag("creator", xml_protect(author.as_bytes()))?;
        self.attr("DATE", need(upf.date, "date")?);
        self.tag("created", "")?;
        if let Some(u_input) = u_input {
            self.copy_input_data(u_input, stdout)?;
        }
        self.tag("type", need(upf.typ, "typ")?)?;
        let rel = need(upf.rel, "rel")?;
        if matches!(rel.trimmed_bytes(), b"full" | b"scalar") {
            self.tag("relativistic_effects", rel)?;
        } else {
            self.tag("relativistic_effects", "none")?;
        }
        self.tag("element", need(upf.psd, "psd")?)?;
        self.tag("functional", need(upf.dft, "dft")?)?;
        self.attr("ecutwfc", need(upf.ecutwfc, "ecutwfc")?);
        if need(upf.tpawp, "tpawp")? || need(upf.tvanp, "tvanp")? {
            self.attr("ecutrho", need(upf.ecutrho, "ecutrho")?);
        }
        self.tag("suggested_basis", "")?;
        for index in valence(upf)? {
            self.attr("nl", element(&upf.els, index)?);
            self.attr("pn", element(&upf.nchi, index)?);
            self.attr("l", element(&upf.lchi, index)?);
            self.open("valence_orbital")?;
            self.tag("occupation", element(&upf.oc, index)?)?;
            self.tag("Rcut", element(&upf.rcut_chi, index)?)?;
            let rcutus = element(&upf.rcutus_chi, index)?;
            if rcutus > 0.0 {
                self.tag("RcutUS", rcutus)?;
            }
            self.tag("Epseu", element(&upf.epseu, index)?)?;
            self.close()?;
        }
        if let Some(conf) = conf {
            self.open("generation_configuration")?;
            self.configuration(conf)?;
            self.close()?;
        }
        let comment = need(upf.comment, "comment")?;
        if !comment.trimmed_bytes().is_empty() {
            let record = [b"<!--".as_slice(), comment.trimmed_bytes(), b"-->\n"].concat();
            self.xml.write_records(&record)?;
        }
        self.close()
    }

    fn write_pp_header_schema(&mut self, upf: &pseudo_upf) -> Result<()> {
        self.open("pp_header")?;
        let names = [
            ("element", upf.psd.map(Scalar::text)),
            ("z_valence", upf.zp.map(Scalar::text)),
            ("type", upf.typ.map(Scalar::text)),
            ("functional", upf.dft.map(Scalar::text)),
            ("relativistic", upf.rel.map(Scalar::text)),
        ];
        let header = names.into_iter().chain(properties(upf)).chain(sizes(upf));
        for (name, value) in header {
            self.tag(name, need(value, name)?)?;
        }
        self.close()
    }

    fn write_pp_info_v2(
        &mut self,
        upf: &pseudo_upf,
        conf: Option<&pseudo_config>,
        u_input: Option<&mut RecordFile>,
        stdout: &mut impl Write,
    ) -> Result<()> {
        self.open("PP_INFO")?;
        self.line(&[need(upf.generated, "generated")?.trimmed_bytes()])?;
        let author = need(upf.author, "author")?;
        self.line(&[b"Author: ", author.trimmed_bytes()])?;
        let date = need(upf.date, "date")?;
        self.line(&[b"Generation date: ", date.trimmed_bytes()])?;
        let typ = need(upf.typ, "typ")?;
        self.line(&[b"Pseudopotential type: ", typ.trimmed_bytes()])?;
        let psd = need(upf.psd, "psd")?;
        self.line(&[b"Element: ", psd.trimmed_bytes()])?;
        let dft = need(upf.dft, "dft")?;
        self.line(&[b"Functional: ", dft.trimmed_bytes()])?;
        // Cutoff information
        for (quantity, cutoff) in [
            ("wavefunctions", need(upf.ecutwfc, "ecutwfc")?),
            ("charge density", need(upf.ecutrho, "ecutrho")?),
        ] {
            let format = format!("(4x,'Suggested minimum cutoff for {quantity}:',f5.0,' Ry')");
            self.numbers(&format, &[], &[cutoff])?;
        }
        // Relativistic information
        let calculation: &[u8] = match need(upf.rel, "rel")?.trimmed_bytes() {
            b"full" => b"Fully-Relativistic",
            b"scalar" => b"Scalar-Relativistic",
            _ => b"Non-Relativistic",
        };
        self.line(&[
            b"The Pseudo was generated with a ",
            calculation,
            b" Calculation",
        ])?;
        // Local potential
        let lloc = need(upf.lloc, "lloc")?;
        let rcloc = need(upf.rcloc, "rcloc")?;
        let text = match lloc {
            0.. => "L component and cutoff radius for Local Potential",
            -1 => "Local Potential by smoothing AE potential with Bessel fncs, cutoff radius",
            -2 => "Local Potential according to Troullier-Martins recipe, cutoff radius",
            _ => "Local Potential: unknown format, L component and cutoff radius",
        };
        if matches!(lloc, -2 | -1) {
            self.numbers(&format!("(4x,'{text}:',f9.4)"), &[], &[rcloc])?;
        } else {
            self.numbers(&format!("(4x,'{text}:',i3,f9.4)"), &[lloc], &[rcloc])?;
        }
        if need(upf.has_so, "has_so")? {
            self.line(&[
                b"Pseudopotential contains additional information for spin-orbit calculations.",
            ])?;
        }
        if need(upf.has_gipaw, "has_gipaw")? {
            self.line(&[
                b"Pseudopotential contains additional information for GIPAW reconstruction.",
            ])?;
        }
        // Valence orbitals
        self.line(&[b"Valence configuration: "])?;
        self.line(&[b"nl pn  l   occ       Rcut    Rcut US       E pseu"])?;
        for index in valence(upf)? {
            let mut values = [0.0; 4];
            let columns = [&upf.oc, &upf.rcut_chi, &upf.rcutus_chi, &upf.epseu];
            for (value, column) in values.iter_mut().zip(columns) {
                *value = element(column, index)?;
            }
            let numbers = [element(&upf.nchi, index)?, element(&upf.lchi, index)?];
            self.state(element(&upf.els, index)?, numbers, values)?;
        }
        if let Some(conf) = conf {
            self.line(&[b"Generation configuration:"])?;
            self.configuration(conf)?;
        } else {
            self.line(&[b"Generation configuration: not available."])?;
        }
        let comment = need(upf.comment, "comment")?;
        if !comment.trimmed_bytes().is_empty() {
            self.line(&[b"Comment:  ", &xml_protect(comment.as_bytes())])?;
        }
        if let Some(u_input) = u_input {
            self.copy_input_data(u_input, stdout)?;
        }
        self.close()?;
        self.line(&[b"<!-- END OF HUMAN READABLE SECTION -->"])
    }

    fn write_pp_header_v2(&mut self, upf: &pseudo_upf) -> Result<()> {
        let protected = |text: Option<FChar<80>>| text.map(|text| xml_protect(text.as_bytes()));
        let names = [
            ("generated", protected(upf.generated)),
            ("author", protected(upf.author)),
            ("date", upf.date.map(Scalar::text)),
            ("comment", protected(upf.comment)),
            ("element", upf.psd.map(Scalar::text)),
            ("pseudo_type", upf.typ.map(Scalar::text)),
            ("relativistic", upf.rel.map(Scalar::text)),
        ];
        let functional = [
            ("functional", upf.dft.map(Scalar::text)),
            ("z_valence", upf.zp.map(Scalar::text)),
        ];
        let header = names
            .into_iter()
            .chain(properties(upf))
            .chain(functional)
            .chain(sizes(upf));
        for (name, value) in header {
            self.attr(name, need(value, name)?);
        }
        self.tag("PP_HEADER", "")
    }

    /// Copy the input of the program that generated the pseudopotential. The
    /// caller has read it already, so the message for a closed unit is absent.
    fn copy_input_data(&mut self, u_input: &mut RecordFile, stdout: &mut impl Write) -> Result<()> {
        if self.v2 {
            self.open("PP_INPUTFILE")?;
        } else {
            self.attr("program", "ld1.x");
            self.open("input")?;
        }
        u_input.rewind();
        let iostat = loop {
            match u_input.read_raw_result() {
                (_, Some(line)) => {
                    let mut record = xml_protect(FChar::<256>::from_bytes(&line).as_bytes());
                    record.push(b'\n');
                    self.xml.write_records(&record)?;
                }
                (iostat, None) => break iostat,
            }
        };
        if iostat > 0 {
            let problem = "write_upf::copy_input_data warning: problem writing input data";
            writeln!(stdout, "     {problem}")?;
        }
        self.close()
    }

    fn write_pp_mesh(&mut self, upf: &pseudo_upf) -> Result<()> {
        let mesh = need(upf.mesh, "mesh")?;
        let dx = need(upf.dx, "dx")?;
        if dx > 0.0 {
            self.attr("mesh", mesh);
            self.attr("dx", dx);
            self.attr("xmin", need(upf.xmin, "xmin")?);
            self.attr("rmax", need(upf.rmax, "rmax")?);
            self.attr("zmesh", need(upf.zmesh, "zmesh")?);
        }
        self.open("pp_mesh")?;
        self.vector("pp_r", column(&upf.r, mesh, [1])?)?;
        self.vector("pp_rab", column(&upf.rab, mesh, [1])?)?;
        self.close()
    }

    fn write_pp_semilocal(&mut self, upf: &pseudo_upf) -> Result<()> {
        if need(upf.typ, "typ")?.trimmed_bytes() != b"SL" {
            return Ok(());
        }
        let mesh = need(upf.mesh, "mesh")?;
        self.open("pp_semilocal")?;
        for nb in 1..=need(upf.nbeta, "nbeta")? {
            let l = element(&upf.lll, [nb])?;
            let mut ind = 1;
            let tag = if self.v2 {
                numbered_tag::<8>(true, "pp_vnl", &[l])
            } else {
                b"vnl".to_vec()
            };
            self.attr("l", l);
            if need(upf.has_so, "has_so")? {
                let jjj = element(&upf.jjj, [nb])?;
                if l > 0 && (jjj - f64::from(l) - 0.5).abs() < 0.001 {
                    ind = 2;
                }
                self.attr("j", jjj);
            }
            self.vector(tag, column(&upf.vnl, mesh, [1, l, ind])?)?;
        }
        self.close()
    }

    fn write_pp_nonlocal(
        &mut self,
        upf: &pseudo_upf,
        expansion: Option<(&[f64], &[f64])>,
    ) -> Result<()> {
        let nbeta = need(upf.nbeta, "nbeta")?;
        let mesh = need(upf.mesh, "mesh")?;
        self.open("pp_nonlocal")?;
        for nb in 1..=nbeta {
            let index = [nb];
            self.attr("index", nb);
            self.attr("label", element(&upf.els_beta, index)?);
            self.attr("angular_momentum", element(&upf.lll, index)?);
            self.attr("cutoff_radius_index", element(&upf.kbeta, index)?);
            self.attr("cutoff_radius", element(&upf.rcut, index)?);
            self.attr("ultrasoft_cutoff_radius", element(&upf.rcutus, index)?);
            if !self.v2 && need(upf.has_so, "has_so")? {
                self.attr("tot_ang_mom", element(&upf.jjj, index)?);
            }
            let tag = numbered_tag::<15>(self.v2, "pp_beta", &index);
            self.vector(tag, column(&upf.beta, mesh, [1, nb])?)?;
        }
        // The matrix D_lm
        self.attr("columns", nbeta);
        self.attr("rows", nbeta);
        self.open("pp_dij")?;
        for nb in 1..=nbeta {
            self.list(column(&upf.dion, nbeta, [1, nb])?)?;
        }
        self.close()?;
        let tpawp = need(upf.tpawp, "tpawp")?;
        let augmentation = need(upf.tvanp, "tvanp")? || tpawp;
        if augmentation {
            let mut names = vec![
                ("q_with_l", upf.q_with_l.map(Scalar::text)),
                ("nqf", upf.nqf.map(Scalar::text)),
                ("nqlc", upf.nqlc.map(Scalar::text)),
            ];
            if tpawp {
                names.extend([
                    ("shape", upf.paw.augshape.map(Scalar::text)),
                    ("cutoff_r", upf.paw.raug.map(Scalar::text)),
                    ("cutoff_r_index", upf.paw.iraug.map(Scalar::text)),
                    ("augmentation_epsilon", upf.qqq_eps.map(Scalar::text)),
                    ("l_max_aug", upf.paw.lmax_aug.map(Scalar::text)),
                ]);
            }
            // Attributes of the tag in v.2, tags within it in the schema
            if self.v2 {
                for (name, value) in names {
                    self.attr(name, need(value, name)?);
                }
                self.open("pp_augmentation")?;
            } else {
                self.open("pp_augmentation")?;
                for (name, value) in names {
                    self.tag(name, need(value, name)?)?;
                }
            }
            self.attr("size", mul(nbeta, nbeta)?);
            self.open("pp_q")?;
            for nb in 1..=nbeta {
                self.list(column(&upf.qqq, nbeta, [1, nb])?)?;
            }
            self.close()?;
            if tpawp {
                let comment = "<!--augmentation charge multipoles ( only for PAW) \n\
                               multipole array dims = (nbeta,nbeta,2*lmax+1)-->\n";
                self.xml.write_records(comment.as_bytes())?;
                let lmax = need(upf.lmax, "lmax")?;
                self.attr("nbeta", nbeta);
                self.attr("lmax", lmax);
                self.open("pp_multipoles")?;
                for l in 0..=mul(2, lmax)? {
                    for nb in 1..=nbeta {
                        self.list(column(&upf.paw.augmom, nbeta, [1, nb, l])?)?;
                    }
                }
                self.close()?;
            }
        }
        // Polynomial coefficients of the expansion of Q_ij at small radius
        if let Some((qfcoef, rinner)) = expansion {
            let comment = b"<!--polinomial expansion of Q_ij at small radius-->\n";
            self.xml.write_records(comment)?;
            for (tag, values) in [("PP_QFCOEF", qfcoef), ("PP_RINNER", rinner)] {
                self.open(tag)?;
                self.list(values)?;
                self.close()?;
            }
        }
        if augmentation {
            // Augmentation charge Q_ij
            let q_with_l = need(upf.q_with_l, "q_with_l")?;
            for nb in 1..=nbeta {
                let ln = element(&upf.lll, [nb])?;
                for mb in nb..=nbeta {
                    let lm = element(&upf.lll, [mb])?;
                    let nmb = pair_index(nb, mb)?;
                    if q_with_l {
                        // only even terms
                        for l in (sub(ln, lm)?.abs()..=add(ln, lm)?).step_by(2) {
                            if tpawp
                                && element(&upf.paw.augmom, [nb, mb, l])?.abs()
                                    < need(upf.qqq_eps, "qqq_eps")?
                            {
                                continue;
                            }
                            self.attr("first_index", nb);
                            self.attr("second_index", mb);
                            self.attr("composite_index", nmb);
                            self.attr("angular_momentum", l);
                            self.attr("size", mesh);
                            let tag = numbered_tag::<15>(self.v2, "pp_qijl", &[nb, mb, l]);
                            self.vector(tag, column(&upf.qfuncl, mesh, [1, nmb, l])?)?;
                        }
                    } else {
                        if tpawp
                            && element(&upf.qqq, [nb, mb])?.abs() < need(upf.qqq_eps, "qqq_eps")?
                        {
                            continue;
                        }
                        self.attr("size", mesh);
                        self.attr("first_index", nb);
                        self.attr("second_index", mb);
                        self.attr("composite_index", nmb);
                        let tag = numbered_tag::<15>(self.v2, "pp_qij", &[nb, mb]);
                        self.vector(tag, column(&upf.qfunc, mesh, [1, nmb])?)?;
                    }
                }
            }
            self.close()?; // pp_augmentation
        }
        self.close()
    }

    fn write_pp_pswfc(&mut self, upf: &pseudo_upf) -> Result<()> {
        let mesh = need(upf.mesh, "mesh")?;
        self.open("pp_pswfc")?;
        for nw in 1..=need(upf.nwfc, "nwfc")? {
            let index = [nw];
            let nchi = element(&upf.nchi, index)?;
            let lchi = element(&upf.lchi, index)?;
            self.attr("size", mesh);
            self.attr("index", nw);
            self.attr("label", element(&upf.els, index)?);
            self.attr("l", lchi);
            if need(upf.has_so, "has_so")? {
                self.attr("nn", nchi);
                self.attr("jchi", element(&upf.jchi, index)?);
            }
            self.attr("occupation", element(&upf.oc, index)?);
            if nchi > lchi {
                self.attr("n", nchi);
            }
            for (name, values) in [
                ("pseudo_energy", &upf.epseu),
                ("cutoff_radius", &upf.rcut_chi),
                ("ultrasoft_cutoff_radius", &upf.rcutus_chi),
            ] {
                let value = element(values, index)?;
                if value > 0.0 {
                    self.attr(name, value);
                }
            }
            let tag = numbered_tag::<9>(self.v2, "pp_chi", &index);
            self.vector(tag, column(&upf.chi, mesh, [1, nw])?)?;
        }
        self.close()
    }

    fn write_pp_full_wfc(&mut self, upf: &pseudo_upf) -> Result<()> {
        if !need(upf.has_wfc, "has_wfc")? {
            return Ok(());
        }
        let mesh = need(upf.mesh, "mesh")?;
        let nbeta = need(upf.nbeta, "nbeta")?;
        self.attr("number_of_wfc", nbeta);
        self.open("pp_full_wfc")?;
        let mut wavefunctions = vec![("pp_aewfc", &upf.aewfc)];
        if need(upf.has_so, "has_so")? && need(upf.tpawp, "tpawp")? {
            wavefunctions.push(("pp_aewfc_rel", &upf.paw.aewfc_rel));
        }
        wavefunctions.push(("pp_pswfc", &upf.pswfc));
        for (name, wfc) in wavefunctions {
            for nb in 1..=nbeta {
                if name == "pp_pswfc" {
                    self.attr("size", mesh);
                }
                self.attr("index", nb);
                self.attr("label", element(&upf.els_beta, [nb])?);
                self.attr("l", element(&upf.lll, [nb])?);
                let tag = numbered_tag::<15>(self.v2, name, &[nb]);
                self.vector(tag, column(wfc, mesh, [1, nb])?)?;
            }
        }
        self.close()
    }

    fn write_pp_metagga(&mut self, upf: &pseudo_upf) -> Result<()> {
        if !need(upf.with_metagga_info, "with_metagga_info")? {
            return Ok(());
        }
        self.vector("pp_taumod", allocated(&upf.tau_core)?.as_defined_slice()?)?;
        self.vector("pp_tauatom", allocated(&upf.tau_atom)?.as_defined_slice()?)
    }

    fn write_pp_spinorb(&mut self, upf: &pseudo_upf) -> Result<()> {
        if !self.v2 || !need(upf.has_so, "has_so")? {
            return Ok(());
        }
        self.open("PP_SPIN_ORB")?;
        for nw in 1..=need(upf.nwfc, "nwfc")? {
            let index = [nw];
            self.attr("index", nw);
            self.attr("els", element(&upf.els, index)?);
            self.attr("nn", element(&upf.nchi, index)?);
            self.attr("lchi", element(&upf.lchi, index)?);
            self.attr("jchi", element(&upf.jchi, index)?);
            self.attr("oc", element(&upf.oc, index)?);
            self.tag(format!("PP_RELWFC.{nw}"), "")?;
        }
        for nb in 1..=need(upf.nbeta, "nbeta")? {
            let index = [nb];
            self.attr("index", nb);
            self.attr("lll", element(&upf.lll, index)?);
            self.attr("jjj", element(&upf.jjj, index)?);
            self.tag(format!("PP_RELBETA.{nb}"), "")?;
        }
        self.close()
    }

    fn write_pp_paw(&mut self, upf: &pseudo_upf) -> Result<()> {
        if !need(upf.tpawp, "tpawp")? {
            return Ok(());
        }
        let mesh = need(upf.mesh, "mesh")?;
        let nbeta = need(upf.nbeta, "nbeta")?;
        let format = need(upf.paw_data_format, "paw_data_format")?;
        self.attr("paw_data_format", format);
        self.attr("core_energy", need(upf.paw.core_energy, "core_energy")?);
        self.open("pp_paw")?;
        // The occupations, not only those above zero, the all-electron core
        // charge and the all-electron local potential
        for (tag, size, values) in [
            ("pp_occupations", nbeta, &upf.paw.oc),
            ("pp_ae_nlcc", mesh, &upf.paw.ae_rho_atc),
            ("pp_ae_vloc", mesh, &upf.paw.ae_vloc),
        ] {
            self.attr("size", size);
            self.vector(tag, column(values, size, [1])?)?;
        }
        self.close()
    }

    fn write_pp_gipaw(&mut self, upf: &pseudo_upf) -> Result<()> {
        if !need(upf.has_gipaw, "has_gipaw")? {
            return Ok(());
        }
        let mesh = need(upf.mesh, "mesh")?;
        let ncore = need(upf.gipaw_ncore_orbitals, "gipaw_ncore_orbitals")?;
        let nchannels = need(upf.gipaw_wfs_nchannels, "gipaw_wfs_nchannels")?;
        let paw_as_gipaw = need(upf.paw_as_gipaw, "paw_as_gipaw")?;
        let format = need(upf.gipaw_data_format, "gipaw_data_format")?;
        self.attr("gipaw_data_format", format);
        self.open("pp_gipaw")?;
        if self.v2 {
            self.attr("number_of_core_orbitals", ncore);
            self.open("PP_GIPAW_CORE_ORBITALS")?;
        } else {
            self.tag("number_of_core_orbitals", ncore)?;
            if !paw_as_gipaw {
                self.tag("number_of_valence_orbitals", nchannels)?;
            }
        }
        for nb in 1..=ncore {
            let index = [nb];
            self.attr("size", mesh);
            self.attr("index", nb);
            self.attr("label", element(&upf.gipaw_core_orbital_el, index)?);
            self.attr("n", element(&upf.gipaw_core_orbital_n, index)?);
            self.attr("l", element(&upf.gipaw_core_orbital_l, index)?);
            let tag = numbered_tag::<24>(self.v2, "pp_gipaw_core_orbital", &index);
            self.vector(tag, column(&upf.gipaw_core_orbital, mesh, [1, nb])?)?;
        }
        if self.v2 {
            self.close()?;
        }
        // Only core orbitals are written in the PAW as GIPAW case.
        if !paw_as_gipaw {
            // Valence all-electron and pseudo orbitals
            if self.v2 {
                self.attr("number_of_valence_orbitals", nchannels);
                self.open("PP_GIPAW_ORBITALS")?;
            }
            for nb in 1..=nchannels {
                let index = [nb];
                self.attr("index", nb);
                self.attr("label", element(&upf.gipaw_wfs_el, index)?);
                self.attr("l", element(&upf.gipaw_wfs_ll, index)?);
                self.attr("cutoff_radius", element(&upf.gipaw_wfs_rcut, index)?);
                let rcutus = element(&upf.gipaw_wfs_rcutus, index)?;
                self.attr("ultrasoft_cutoff_radius", rcutus);
                let tag = numbered_tag::<24>(self.v2, "pp_gipaw_orbital", &index);
                self.open(tag)?;
                self.attr("size", mesh);
                self.vector("pp_gipaw_wfs_ae", column(&upf.gipaw_wfs_ae, mesh, [1, nb])?)?;
                self.attr("size", mesh);
                self.vector("pp_gipaw_wfs_ps", column(&upf.gipaw_wfs_ps, mesh, [1, nb])?)?;
                self.close()?;
            }
            if self.v2 {
                self.close()?;
            }
            // All-electron and pseudo local potentials
            self.open("pp_gipaw_vlocal")?;
            self.attr("size", mesh);
            self.vector(
                "pp_gipaw_vlocal_ae",
                column(&upf.gipaw_vlocal_ae, mesh, [1])?,
            )?;
            self.attr("size", mesh);
            self.vector(
                "pp_gipaw_vlocal_ps",
                column(&upf.gipaw_vlocal_ps, mesh, [1])?,
            )?;
            self.close()?;
        }
        self.close()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::pseudo_types::reset_upf;
    use super::super::read_ps::ReadPs;
    use super::super::storage::array;
    use super::*;
    use crate::ph::io_dyn_mat::tests::{Scratch, ramp};

    fn labels<const N: usize>(names: [&str; N]) -> Vec<FChar<2>> {
        names.map(FChar::from).to_vec()
    }

    /// Norm-conserving data with one wavefunction, one projector and two
    /// points.
    pub(in crate::upf) fn hydrogen() -> pseudo_upf {
        let mut upf = pseudo_upf::default();
        reset_upf(&mut upf);
        let wavefunction = array([2, 1], vec![1.0, 2.0]).unwrap();
        let label = array([1], labels(["1S"])).unwrap();
        pseudo_upf {
            generated: Some("A & B".into()),
            author: Some("x".into()),
            date: Some("today".into()),
            nv: Some("2.0.1".into()),
            psd: Some("H".into()),
            typ: Some("NC".into()),
            rel: Some("no".into()),
            dft: Some("PZ".into()),
            zp: Some(1.0),
            lloc: Some(-1),
            rcloc: Some(0.5),
            mesh: Some(2),
            nwfc: Some(1),
            nbeta: Some(1),
            kkbeta: Some(2),
            r: array([2], vec![0.25, 0.5]).unwrap(),
            rab: array([2], vec![0.25; 2]).unwrap(),
            vloc: array([2], vec![-1.0, -2.0]).unwrap(),
            rho_at: array([2], vec![1.0, 2.0]).unwrap(),
            chi: wavefunction.clone(),
            els: label.clone(),
            nchi: array([1], vec![1]).unwrap(),
            lchi: array([1], vec![0]).unwrap(),
            oc: array([1], vec![1.0]).unwrap(),
            rcut_chi: array([1], vec![0.0]).unwrap(),
            rcutus_chi: array([1], vec![0.0]).unwrap(),
            epseu: array([1], vec![-0.5]).unwrap(),
            beta: wavefunction,
            els_beta: label,
            lll: array([1], vec![0]).unwrap(),
            kbeta: array([1], vec![2]).unwrap(),
            rcut: array([1], vec![0.5]).unwrap(),
            rcutus: array([1], vec![0.5]).unwrap(),
            dion: array([1, 1], vec![4.0]).unwrap(),
            ..upf
        }
    }

    fn write(
        upf: &pseudo_upf,
        schema: Option<&[u8]>,
        conf: Option<&pseudo_config>,
        u_input: Option<&mut RecordFile>,
    ) -> Result<String> {
        let scratch = Scratch::new("write-upf");
        let path = scratch.file("X.UPF");
        let name = path.as_os_str().as_encoded_bytes();
        let mut stdout = Vec::new();
        write_upf(name, upf, schema, conf, u_input, &mut stdout)?;
        assert!(stdout.is_empty());
        Ok(std::fs::read_to_string(&path)?)
    }

    /// The text without the blanks at the end of its lines.
    fn stripped(text: &str) -> String {
        text.lines()
            .map(|line| line.trim_end().to_owned() + "\n")
            .collect()
    }

    #[test]
    fn a_norm_conserving_v2_file_has_the_layout_of_the_original() {
        let text = write(&hydrogen(), Some(b"V2"), None, None).unwrap();
        let expected = r#"<UPF version="2.0.1">
  <PP_INFO>
    A & B
    Author: x
    Generation date: today
    Pseudopotential type: NC
    Element: H
    Functional: PZ
    Suggested minimum cutoff for wavefunctions:   0. Ry
    Suggested minimum cutoff for charge density:   0. Ry
    The Pseudo was generated with a Non-Relativistic Calculation
    Local Potential by smoothing AE potential with Bessel fncs, cutoff radius:   0.5000
    Valence configuration:
    nl pn  l   occ       Rcut    Rcut US       E pseu
    1S  1  0  1.00      0.000      0.000    -0.500000
    Generation configuration: not available.
  </PP_INFO>
    <!-- END OF HUMAN READABLE SECTION -->
  <PP_HEADER generated="A @ B" author="x" date="today" comment="" element="H" pseudo_type="NC" relativistic="no" is_ultrasoft="false" is_paw="false" is_coulomb="false" has_so="false" has_wfc="false" has_gipaw="false" paw_as_gipaw="false" core_correction="false" with_metagga_info="false" functional="PZ" z_valence="1.0000000000000000" total_psenergy="0.0000000000000000" wfc_cutoff="0.0000000000000000" rho_cutoff="0.0000000000000000" l_max="0" l_max_rho="0" l_local="-1" mesh_size="2" number_of_wfc="1" number_of_proj="1"/>
  <PP_MESH>
    <PP_R>
   2.500000000000000E-01   5.000000000000000E-01
    </PP_R>
    <PP_RAB>
   2.500000000000000E-01   2.500000000000000E-01
    </PP_RAB>
  </PP_MESH>
  <PP_LOCAL size="2">
  -1.000000000000000E+00  -2.000000000000000E+00
  </PP_LOCAL>
  <PP_NONLOCAL>
    <PP_BETA.1 index="1" label="1S" angular_momentum="0" cutoff_radius_index="2" cutoff_radius="0.50000000000000000" ultrasoft_cutoff_radius="0.50000000000000000">
   1.000000000000000E+00   2.000000000000000E+00
    </PP_BETA.1>
    <PP_DIJ columns="1" rows="1">
   4.0000000000000000
    </PP_DIJ>
  </PP_NONLOCAL>
  <PP_PSWFC>
    <PP_CHI.1 size="2" index="1" label="1S" l="0" occupation="1.0000000000000000" n="1">
   1.000000000000000E+00   2.000000000000000E+00
    </PP_CHI.1>
  </PP_PSWFC>
  <PP_RHOATOM size="2">
   1.000000000000000E+00   2.000000000000000E+00
  </PP_RHOATOM>
</UPF>
"#;
        assert_eq!(stripped(&text), expected);
        assert!(text.contains("    Valence configuration: \n"));
        assert!(text.contains("   4.0000000000000000     \n"));
    }

    #[test]
    fn a_schema_file_describes_the_valence_in_tags() {
        let mut upf = hydrogen();
        upf.rel = Some("scalar".into());
        upf.dx = Some(0.125);
        upf.comment = Some("a & b".into());
        let text = write(&upf, None, None, None).unwrap();
        let begin = r#"<?xml version="1.0" encoding="UTF-8"?>
<qe_pp:pseudo xsi:schemalocation="http://www.quantum-espresso.org/ns/qes/qe_pp-1.0 http://www.quantum-espresso.org/ns/qes/qe_pp-1.0.xsd" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:qe_pp="http://www.quantum-espresso.org/ns/qes/qe_pp-1.0">
  <xsd_version>QE_PP-1.0</xsd_version>
  <pp_info>
    <generated>A @ B</generated>
    <creator NAME="QE Atomic Code" VERSION="7.6">x</creator>
    <created DATE="today"/>
    <type>NC</type>
    <relativistic_effects>scalar</relativistic_effects>
    <element>H</element>
    <functional>PZ</functional>
    <suggested_basis ecutwfc="0.0000000000000000"/>
    <valence_orbital nl="1S" pn="1" l="0">
      <occupation>1.0000000000000000</occupation>
      <Rcut>0.0000000000000000</Rcut>
      <Epseu>-0.50000000000000000</Epseu>
    </valence_orbital>
<!--a & b-->
  </pp_info>
  <pp_header>
    <element>H</element>
    <z_valence>1.0000000000000000</z_valence>
    <type>NC</type>
    <functional>PZ</functional>
    <relativistic>scalar</relativistic>
    <is_ultrasoft>false</is_ultrasoft>
"#;
        assert_eq!(text[..begin.len()], *begin);
        let mesh = r#"    <number_of_proj>1</number_of_proj>
  </pp_header>
  <pp_mesh mesh="2" dx="0.12500000000000000" xmin="0.0000000000000000" rmax="0.0000000000000000" zmesh="0.0000000000000000">
    <pp_r>
"#;
        assert!(text.contains(mesh));
        assert!(text.contains("    <pp_beta index=\"1\" label=\"1S\""));
        assert!(text.ends_with("  </pp_rhoatom>\n</qe_pp:pseudo>\n"));
        // CHARACTER(5) cuts the name of the schema.
        assert!(write(&upf, Some(b"UPF v2"), None, None).is_err());
    }

    #[test]
    fn the_configuration_and_the_input_of_the_generation_follow_the_valence() {
        let conf = pseudo_config {
            nwfs: Some(1),
            pseud: Some("troullier-martins".into()),
            els: array([1], labels(["2P"])).unwrap(),
            nns: array([1], vec![2]).unwrap(),
            lls: array([1], vec![1]).unwrap(),
            ocs: array([1], vec![3.0]).unwrap(),
            rcut: array([1], vec![1.5]).unwrap(),
            rcutus: array([1], vec![1.75]).unwrap(),
            enls: array([1], vec![-1.0]).unwrap(),
        };
        let mut upf = hydrogen();
        upf.oc = array([1], vec![-1.0]).unwrap();
        upf.comment = Some("1 < 2".into());
        let mut input = RecordFile::from_bytes(b" &input\n   title='H'\n /\n");
        input.read_record();
        let text = write(&upf, Some(b"UPF"), Some(&conf), Some(&mut input)).unwrap();
        // A state with a negative occupation is not listed.
        let expected = r#"E pseu
    Generation configuration:
    2P  2  1  3.00      1.500      1.750    -1.000000
    Pseudization used: troullier-martins
    Comment:  1 * 2
    <PP_INPUTFILE>
@input
title='H'
/
    </PP_INPUTFILE>
  </PP_INFO>
"#;
        assert!(text.contains(expected), "{text}");
        let text = write(&upf, None, Some(&conf), Some(&mut input)).unwrap();
        let expected = "    <input program=\"ld1.x\">\n@input\ntitle='H'\n/\n    </input>\n";
        assert!(text.contains(expected), "{text}");
        let expected = "    <generation_configuration>\n    2P  2  1  3.00";
        assert!(text.contains(expected), "{text}");
    }

    #[test]
    fn missing_data_end_the_program_with_an_error() {
        let mut upf = hydrogen();
        upf.beta = None;
        assert!(write(&upf, Some(b"V2"), None, None).is_err());
        let scratch = Scratch::new("write-upf-missing");
        let name = scratch.file("no-such-directory/X.UPF");
        let name = name.as_os_str().as_encoded_bytes();
        let error = write_upf(name, &hydrogen(), None, None, None, &mut Vec::new()).unwrap_err();
        let stop = error
            .downcast_ref::<crate::upf::error::UpfStop>()
            .expect("the original calls upf_error");
        assert_eq!(stop.message, b"cannot open file");
    }

    fn ultrasoft() -> pseudo_upf {
        let mut upf = hydrogen();
        upf.typ = Some("US".into());
        upf.tvanp = Some(true);
        upf.nqf = Some(1);
        upf.nqlc = Some(1);
        upf.qqq = array([1, 1], vec![0.5]).unwrap();
        upf.qfcoef = array([1; 4], vec![2.0]).unwrap();
        upf.rinner = array([1], vec![0.25]).unwrap();
        upf.qfunc = array([2, 1], vec![1.0, 2.0]).unwrap();
        upf
    }

    #[test]
    fn coefficients_of_ultrasoft_data_are_in_v2_files_only() {
        let mut upf = ultrasoft();
        let text = write(&upf, Some(b"V2"), None, None).unwrap();
        let expected = r#"    <PP_AUGMENTATION q_with_l="false" nqf="1" nqlc="1">
      <PP_Q size="1">
  0.50000000000000000
      </PP_Q>
<!--polinomial expansion of Q_ij at small radius-->
      <PP_QFCOEF>
   2.0000000000000000
      </PP_QFCOEF>
      <PP_RINNER>
  0.25000000000000000
      </PP_RINNER>
      <PP_QIJ.1.1 size="2" first_index="1" second_index="1" composite_index="1">
   1.000000000000000E+00   2.000000000000000E+00
      </PP_QIJ.1.1>
    </PP_AUGMENTATION>
"#;
        assert!(stripped(&text).contains(expected), "{text}");
        let text = write(&upf, None, None, None).unwrap();
        assert!(text.contains("      <nqlc>1</nqlc>\n      <pp_q size=\"1\">\n"));
        assert!(!text.to_lowercase().contains("qfcoef"));
        upf.qfcoef = None;
        upf.rinner = None;
        assert_eq!(write(&upf, None, None, None).unwrap(), text);
        upf.nqf = Some(0);
        let text = write(&upf, Some(b"V2"), None, None).unwrap();
        assert!(!text.contains("PP_QFCOEF") && !text.contains("PP_RINNER"));
    }

    #[test]
    fn incomplete_expansions_leave_v2_destinations_untouched() {
        let scratch = Scratch::new("write-upf-expansion");
        let existing = scratch.file("existing.UPF");
        let absent = scratch.file("absent.UPF");
        let saved = write(&hydrogen(), Some(b"V2"), None, None).unwrap();
        std::fs::write(&existing, &saved).unwrap();
        let reject = |upf: &pseudo_upf, reason: &str| {
            let expected = format!("write_upf: {reason} for UPF v.2");
            for path in [&existing, &absent] {
                let name = path.as_os_str().as_encoded_bytes();
                let result = write_upf(name, upf, Some(b"V2"), None, None, &mut Vec::new());
                assert_eq!(result.unwrap_err().to_string(), expected);
            }
            assert_eq!(std::fs::read(&existing).unwrap(), saved.as_bytes());
            assert!(!absent.exists());
        };

        let mut upf = ultrasoft();
        upf.qfcoef.as_mut().unwrap().set_undefined([1; 4]).unwrap();
        reject(&upf, "undefined augmentation coefficients");
        upf.qfcoef = None;
        reject(&upf, "missing augmentation coefficients");

        let mut upf = ultrasoft();
        upf.rinner.as_mut().unwrap().set_undefined([1]).unwrap();
        reject(&upf, "undefined inner radii");
        upf.rinner = None;
        reject(&upf, "missing inner radii");
    }

    #[test]
    fn semilocal_components_are_named_after_their_angular_momentum() {
        let mut upf = hydrogen();
        upf.typ = Some("SL".into());
        upf.has_so = Some(true);
        upf.lll = array([1], vec![1]).unwrap();
        upf.jjj = array([1], vec![1.5]).unwrap();
        upf.jchi = array([1], vec![0.5]).unwrap();
        // The second kind belongs to j = l + 1/2.
        let values = (1..=8).map(f64::from).collect();
        upf.vnl = Some(FArray::from_vec([2, 2, 2], [1, 0, 1], values).unwrap());
        let text = write(&upf, Some(b"V2"), None, None).unwrap();
        let expected = r#"  <PP_SEMILOCAL>
    <PP_VNL.1 l="1" j="1.5000000000000000">
   7.000000000000000E+00   8.000000000000000E+00
    </PP_VNL.1>
  </PP_SEMILOCAL>
"#;
        assert!(text.contains(expected), "{text}");
        let expected = r#"  <PP_SPIN_ORB>
    <PP_RELWFC.1 index="1" els="1S" nn="1" lchi="0" jchi="0.50000000000000000" oc="1.0000000000000000"/>
    <PP_RELBETA.1 index="1" lll="1" jjj="1.5000000000000000"/>
  </PP_SPIN_ORB>
"#;
        assert!(text.contains(expected), "{text}");
        let text = write(&upf, None, None, None).unwrap();
        assert!(text.contains("    <vnl l=\"1\" j=\"1.5000000000000000\">\n"));
        assert!(!text.contains("spin_orb"));
    }

    /// PAW data with every optional part. The formats of the file represent
    /// all values exactly.
    fn complete() -> pseudo_upf {
        let mut upf = hydrogen();
        for flag in [
            &mut upf.tvanp,
            &mut upf.tpawp,
            &mut upf.has_so,
            &mut upf.nlcc,
            &mut upf.has_wfc,
            &mut upf.has_gipaw,
            &mut upf.with_metagga_info,
            &mut upf.q_with_l,
        ] {
            *flag = Some(true);
        }
        let [mesh, nbeta] = [4, 2];
        let radial = |first| array([mesh], ramp(4, first)).unwrap();
        let projectors = |first| array([mesh, nbeta], ramp(8, first)).unwrap();
        upf.typ = Some("PAW".into());
        upf.mesh = Some(mesh);
        upf.nbeta = Some(nbeta);
        upf.lmax = Some(1);
        upf.nqlc = Some(3);
        upf.qqq_eps = Some(0.125);
        upf.r = radial(0.125);
        upf.rab = radial(0.25);
        upf.rho_atc = radial(1.0);
        upf.vloc = radial(-2.0);
        upf.rho_at = radial(3.0);
        upf.tau_core = radial(4.0);
        upf.tau_atom = radial(5.0);
        upf.chi = array([mesh, 1], ramp(4, 6.0)).unwrap();
        upf.jchi = array([1], vec![0.5]).unwrap();
        upf.epseu = array([1], vec![0.25]).unwrap();
        upf.rcut_chi = array([1], vec![1.5]).unwrap();
        upf.rcutus_chi = array([1], vec![1.25]).unwrap();
        upf.beta = projectors(7.0);
        upf.els_beta = array([nbeta], labels(["1S", "2P"])).unwrap();
        upf.lll = array([nbeta], vec![0, 1]).unwrap();
        upf.jjj = array([nbeta], vec![0.5, 1.5]).unwrap();
        upf.kbeta = array([nbeta], vec![3, 2]).unwrap();
        upf.rcut = array([nbeta], vec![0.5, 0.75]).unwrap();
        upf.rcutus = array([nbeta], vec![0.5, 1.0]).unwrap();
        upf.dion = array([nbeta; 2], ramp(4, 8.0)).unwrap();
        upf.qqq = array([nbeta; 2], ramp(4, 9.0)).unwrap();
        upf.aewfc = projectors(10.0);
        upf.pswfc = projectors(12.0);
        upf.paw.aewfc_rel = projectors(14.0);
        upf.paw.oc = array([nbeta], vec![2.0, -1.0]).unwrap();
        upf.paw.ae_rho_atc = radial(16.0);
        upf.paw.ae_vloc = radial(-17.0);
        upf.paw.raug = Some(0.375);
        upf.paw.iraug = Some(3);
        upf.paw.lmax_aug = Some(2);
        upf.paw.core_energy = Some(-3.5);
        upf.paw.augshape = Some("BESSEL".into());
        // Only the element (1,2,1) is too small to be written.
        let mut augmom = ramp(12, 1.0);
        augmom[2 * (1 + 2)] = 0.0;
        upf.paw.augmom = Some(FArray::from_vec([2, 2, 3], [1, 1, 0], augmom).unwrap());
        // The columns (1,0), (3,0) and (3,2) of nmb and l are written. Their
        // last point is beyond iraug, where the reader inserts zero.
        let mut qfuncl = vec![0.0; 4 * 3 * 3];
        for first in [0, 8, 32] {
            qfuncl[first..first + 3].copy_from_slice(&ramp(3, 1.0 + first as f64));
        }
        upf.qfuncl = Some(FArray::from_vec([4, 3, 3], [1, 1, 0], qfuncl).unwrap());
        upf.gipaw_data_format = Some(2);
        upf.gipaw_ncore_orbitals = Some(1);
        upf.gipaw_core_orbital = array([mesh, 1], ramp(4, 18.0)).unwrap();
        upf.gipaw_core_orbital_n = array([1], vec![1.0]).unwrap();
        upf.gipaw_core_orbital_l = array([1], vec![0.0]).unwrap();
        upf.gipaw_core_orbital_el = array([1], labels(["1S"])).unwrap();
        upf.gipaw_wfs_nchannels = Some(nbeta);
        upf.gipaw_wfs_el = array([nbeta], labels(["2S", "2P"])).unwrap();
        upf.gipaw_wfs_ll = array([nbeta], vec![0, 1]).unwrap();
        upf.gipaw_wfs_rcut = array([nbeta], vec![0.5, 0.75]).unwrap();
        upf.gipaw_wfs_rcutus = array([nbeta], vec![0.625, 0.875]).unwrap();
        upf.gipaw_wfs_ae = projectors(19.0);
        upf.gipaw_wfs_ps = projectors(21.0);
        upf.gipaw_vlocal_ae = radial(-23.0);
        upf.gipaw_vlocal_ps = radial(-24.0);
        upf
    }

    #[test]
    fn the_reader_returns_what_was_written_in_both_formats() {
        let upf = complete();
        for (schema, status) in [(b"qe_pp".as_slice(), 0), (b"V2".as_slice(), -2)] {
            let scratch = Scratch::new("write-upf-complete");
            let path = scratch.file("X.UPF");
            let name = path.as_os_str().as_encoded_bytes();
            write_upf(name, &upf, Some(schema), None, None, &mut Vec::new()).unwrap();
            let mut read = pseudo_upf::default();
            let ierr = ReadPs::new().read_ps_new(name, &mut read, false).unwrap();
            assert_eq!(ierr, status);
            macro_rules! same {
                ($($($field:ident).+),+) => {
                    $(assert_eq!(read.$($field).+, upf.$($field).+, stringify!($($field).+));)+
                };
            }
            // Header, mesh and local part
            same!(psd, typ, rel, tvanp, tpawp, nlcc, has_so, dft, zp);
            same!(lmax, lloc, mesh, nwfc, nbeta, r, rab, rho_atc);
            same!(vloc, rho_at, tau_core, tau_atom);
            // Wavefunctions
            same!(chi, els, nchi, lchi, jchi, oc, epseu, rcut_chi);
            same!(rcutus_chi, aewfc, pswfc, paw.aewfc_rel);
            // Projectors
            same!(beta, els_beta, lll, jjj, kbeta, rcut, rcutus, dion);
            same!(qqq, qqq_eps, nqf, nqlc, qfuncl);
            same!(paw.oc, paw.ae_rho_atc, paw.ae_vloc, paw.raug);
            same!(paw.iraug, paw.lmax_aug, paw.core_energy);
            same!(paw.augshape, paw.augmom);
            // GIPAW data
            same!(gipaw_data_format, gipaw_ncore_orbitals);
            same!(gipaw_core_orbital, gipaw_core_orbital_el);
            same!(gipaw_core_orbital_n, gipaw_core_orbital_l);
            same!(gipaw_wfs_nchannels, gipaw_wfs_el, gipaw_wfs_ll);
            same!(gipaw_wfs_rcut, gipaw_wfs_rcutus);
            same!(gipaw_wfs_ae, gipaw_wfs_ps);
            same!(gipaw_vlocal_ae, gipaw_vlocal_ps);
        }
    }
}
