//! QE 7.6 atomic/src/export_upf.f90, Copyright (C) 2008 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The data of a UPF file. This part has those of the bare Coulomb potential
//! of write_ae_pseudo, which has neither projectors nor a core charge. The
//! projectors, their generating configuration, the semilocal potentials, the
//! augmentation charges and the internal routines export_upf_wfc,
//! export_upf_so, export_upf_paw and export_upf_gipaw are not translated yet.

use super::ld1inc::{Ld1inc, points};
use crate::diagnostics::QeError;
use crate::fortran::list_read::RecordFile;
use crate::fortran::stream::Result;
use crate::fortran::{FArray, FChar};
use crate::tools::date_and_tim::date_and_tim;
use crate::upf::pseudo_types::{pseudo_config, pseudo_upf};
use crate::upf::write_upf_new::{version_number, write_upf};
use crate::xc::funct::Funct;
use std::io::Write;

/// Write the pseudopotential to the file `filename`. `unit_loc` is the input
/// of the program for the section PP_INPUTFILE, if it is still open.
pub fn export_upf(
    filename: &[u8],
    mut unit_loc: Option<RecordFile>,
    ld1: &Ld1inc,
    funct: &mut Funct,
    output: &mut impl Write,
) -> Result<()> {
    if !ld1.write_coulomb || ld1.rel == 2 || ld1.lpaw || ld1.nlcc || ld1.nwfs + ld1.nbeta > 0 {
        return Err("export_upf: only the bare Coulomb potential is supported".into());
    }
    let day = date_and_tim()?;
    //
    let generated = format!("Generated using \"atomic\" code by A. Dal Corso  v.{version_number}");
    let psd = ld1.atomic_symbol(output)?;
    if funct.xc_lib.xclib_dft_is(b"meta")? {
        return Err(QeError {
            routine: "export_upf",
            message: "Cannot write metaGGA pseudopotentials",
            code: 1,
        }
        .into());
    }
    let grid = points(&ld1.grid)?;
    let nwfc = ld1.nwfts;
    // The quantum numbers nnts, the energies enlts and the radii rcutts and
    // rcutusts of the test wavefunctions keep their initial values.
    let nnts = vec![0; nwfc];
    let unset = vec![0.0; nwfc];
    let reals = |values: &[f64]| FArray::from_vec([values.len()], [1], values.to_vec()).map(Some);
    let phits: Vec<&[f64]> = ld1.phits[..nwfc].iter().map(|f| &f[..grid.mesh]).collect();

    // The file has neither the local potential nor a core charge and
    // projectors, so that their arrays stay undefined here. The original
    // leaves nqf undefined, too.
    let upf = pseudo_upf {
        generated: Some(FChar::from(generated.as_str())),
        author: Some(FChar::from_bytes(ld1.author.as_bytes())),
        date: Some(FChar::from_bytes(day.as_bytes())),
        // format version
        nv: Some(FChar::from("2.0.1")),
        //
        zp: Some(ld1.zval),
        nlcc: Some(ld1.nlcc),
        dft: Some(FChar::from_bytes(funct.get_dft_name().as_bytes())),
        psd: Some(psd),
        tvanp: Some(false),
        typ: Some(FChar::from("1/r")),
        with_metagga_info: Some(false),
        tpawp: Some(ld1.lpaw),
        tcoulombp: Some(ld1.write_coulomb),
        has_gipaw: Some(false),
        paw_as_gipaw: Some(false),
        etotps: Some(ld1.etots),
        has_so: Some(false),
        rel: Some(FChar::from(if ld1.rel == 1 { "scalar" } else { "no" })),
        //
        ecutwfc: Some(ld1.ecutwfc),
        ecutrho: Some(ld1.ecutrho.max(ld1.ecutwfc * 4.0)),
        //
        nwfc: Some(i32::try_from(nwfc)?),
        nbeta: Some(0),
        //
        lmax: Some(ld1.lmax),
        q_with_l: Some(false),
        lmax_rho: Some(2 * ld1.lmax),
        nqlc: Some(2 * ld1.lmax + 1),
        nqf: Some(0),

        mesh: ld1.grid.mesh,
        dx: ld1.grid.dx,
        xmin: ld1.grid.xmin,
        zmesh: ld1.grid.zmesh,
        rmax: ld1.grid.rmax,
        //
        r: reals(&grid.r)?,
        rab: reals(&grid.rab)?,
        //
        // *initial* wavefunctions indexes and parameters
        els: Some(FArray::from_vec([nwfc], [1], ld1.elts[..nwfc].to_vec())?),
        oc: reals(&ld1.octs[..nwfc])?,
        nchi: Some(FArray::from_vec([nwfc], [1], nnts)?),
        lchi: Some(FArray::from_vec([nwfc], [1], ld1.llts[..nwfc].to_vec())?),
        epseu: reals(&unset)?,
        rcut_chi: reals(&unset)?,
        rcutus_chi: reals(&unset)?,
        //
        rho_at: reals(&ld1.rhos[0][..grid.mesh])?,
        //
        chi: Some(FArray::from_vec([grid.mesh, nwfc], [1, 1], phits.concat())?),
        //
        lloc: Some(ld1.lloc),
        rcloc: Some(ld1.rcloc),
        has_wfc: Some(false),
        ..pseudo_upf::default()
    };
    //
    // Save GENERATION configuration: not needed to use the pseudopotential,
    // but must be saved for reference and for re-generating the pseudo
    //
    let at_conf = pseudo_config {
        nwfs: Some(0),
        pseud: Some(FChar::from("rrkj")),
        ..pseudo_config::default()
    };

    if unit_loc.is_none() {
        // copy_input_data finds the unit closed and leaves the section out.
        let problem = "write_upf::copy_input_data warning: input file not open";
        writeln!(output, "     {problem}")?;
    }
    write_upf(
        filename,
        &upf,
        Some(b"v2"),
        Some(&at_conf),
        unit_loc.as_mut(),
        output,
    )
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::{bare_atom, functional};
    use super::*;
    use crate::ph::io_dyn_mat::tests::Scratch;

    /// Hydrogen after write_ae_pseudo.
    fn hydrogen() -> Ld1inc {
        let mut ld1 = bare_atom(1.0, &[(1, 1.0, 1)]);
        ld1.write_coulomb = true;
        ld1.author = "anonymous".into();
        (ld1.zval, ld1.etots, ld1.nwfts) = (1.0, -1.0, 1);
        (ld1.elts[0], ld1.octs[0]) = ("1S".into(), 1.0);
        ld1.phits[0] = ld1.psi[0][0].clone();
        ld1.rhos[0] = ld1.rho[0].clone();
        ld1
    }

    /// The file and the printed text.
    fn export(ld1: &Ld1inc, unit_loc: Option<RecordFile>) -> (String, String) {
        let scratch = Scratch::new("export-upf");
        let path = scratch.file("H.UPF");
        let name = path.as_os_str().as_encoded_bytes();
        let mut output = Vec::new();
        export_upf(name, unit_loc, ld1, &mut functional("PZ"), &mut output).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        (text, String::from_utf8(output).unwrap())
    }

    #[test]
    fn the_file_of_a_nucleus_has_the_states_and_the_input() {
        let input = RecordFile::from_bytes(b" &input zed=1 /\n");
        let (text, printed) = export(&hydrogen(), Some(input));
        assert_eq!(printed, "");
        let (begin, rest) = text.split_once("Generation date: ").unwrap();
        let (_, rest) = rest.split_once('\n').unwrap();
        let (info, data) = rest.split_once("  </PP_INFO>\n").unwrap();
        assert_eq!(
            begin,
            concat!(
                "<UPF version=\"2.0.1\">\n",
                "  <PP_INFO>\n",
                "    Generated using \"atomic\" code by A. Dal Corso  v.7.6\n",
                "    Author: anonymous\n",
                "    "
            )
        );
        assert_eq!(
            info,
            concat!(
                "    Pseudopotential type: 1/r\n",
                "    Element:  H\n",
                "    Functional: PZ\n",
                "    Suggested minimum cutoff for wavefunctions:   0. Ry\n",
                "    Suggested minimum cutoff for charge density:   0. Ry\n",
                "    The Pseudo was generated with a Non-Relativistic Calculation\n",
                "    L component and cutoff radius for Local Potential:  0   0.0000\n",
                "    Valence configuration: \n",
                "    nl pn  l   occ       Rcut    Rcut US       E pseu\n",
                "    1S  0  0  1.00      0.000      0.000     0.000000\n",
                "    Generation configuration:\n",
                "    Pseudization used: rrkj\n",
                "    <PP_INPUTFILE>\n",
                "@input zed=1 /\n",
                "    </PP_INPUTFILE>\n"
            )
        );
        for part in [
            "pseudo_type=\"1/r\" relativistic=\"no\" is_ultrasoft=\"false\"",
            "is_coulomb=\"true\"",
            "z_valence=\"1.0000000000000000\" total_psenergy=\"-1.0000000000000000\"",
            "mesh_size=\"1451\" number_of_wfc=\"1\" number_of_proj=\"0\"/>",
            "<PP_MESH mesh=\"1451\" dx=",
            "<PP_DIJ columns=\"0\" rows=\"0\">\n    </PP_DIJ>",
            "<PP_CHI.1 size=\"1451\" index=\"1\" label=\"1S\" l=\"0\"",
            "<PP_RHOATOM size=\"1451\">",
        ] {
            assert!(data.contains(part), "{part}");
        }
        for tag in ["<PP_LOCAL", "<PP_NLCC", "<PP_BETA"] {
            assert!(!data.contains(tag), "{tag}");
        }
    }

    #[test]
    fn a_closed_input_leaves_a_message_and_no_section() {
        let (text, printed) = export(&hydrogen(), None);
        assert_eq!(
            printed,
            "     write_upf::copy_input_data warning: input file not open\n"
        );
        assert!(text.contains("    Pseudization used: rrkj\n  </PP_INFO>\n"));
        // Without write_coulomb there is nothing to write yet.
        let ld1 = bare_atom(1.0, &[(1, 1.0, 1)]);
        let mut funct = Funct::default();
        assert!(export_upf(b"H.UPF", None, &ld1, &mut funct, &mut Vec::new()).is_err());
    }
}
