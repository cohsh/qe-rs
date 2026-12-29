// Copyright (C) 2021 Quantum ESPRESSO group. GPL-2.0-or-later; see License.
// Safe Rust translation of the entire QE 7.6 XClib/qe_dft_list.f90.
// Reference: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
//! Functional-name tables and their two exact, case-sensitive lookup routines.
//! This module does not implement XC settings, Libxc, or XC numerical kernels.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    non_camel_case_types,
    reason = "Preserve exact QE declaration spelling, including unused source constants"
)]

use crate::fortran::FChar;

pub const nxc: usize = 10;
pub const ncc: usize = 14;
pub const ngcx: usize = 51;
pub const ngcc: usize = 15;
pub const nmeta: usize = 8;
pub const n_dft: usize = 43;
/// Imported original parameter from dft_setting_params; not a module port.
pub const notset: i32 = -1;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct dft_label {
    pub name: FChar<10>,
    pub name2: FChar<10>,
    pub IDs: [i32; 6],
}

/// Rust-owned context for MODULE SAVE/DATA globals, not a source derived type.
/// The original SAVE/DATA storage is mutable and public. Each instance owns
/// that state, including aliases and IDs modified by a caller.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DftList {
    pub dft_LDAx_name: [FChar<4>; nxc + 1],
    pub dft_LDAc_name: [FChar<4>; ncc + 1],
    pub dft_GGAx_name: [FChar<4>; ngcx + 1],
    pub dft_GGAc_name: [FChar<4>; ngcc + 1],
    pub dft_MGGA_name: [FChar<4>; nmeta + 1],
    pub dft_full: [dft_label; n_dft],
}

fn names<const N: usize>(values: [&str; N]) -> [FChar<4>; N] {
    values.map(|value| FChar::from_bytes(value.as_bytes()))
}

impl Default for DftList {
    fn default() -> Self {
        Self {
            dft_LDAx_name: names([
                "NOX", "SLA", "SL1", "RXC", "OEP", "HF", "PB0X", "B3LP", "KZK", "xxxx", "xxxx",
            ]),
            dft_LDAc_name: names([
                "NOC", "PZ", "VWN", "LYP", "PW", "WIG", "HL", "OBZ", "OBW", "GL", "KZK", "xxxx",
                "B3LP", "xxxx", "xxxx",
            ]),
            dft_GGAx_name: names([
                "NOGX", "B88", "GGX", "PBX", "REVX", "HCTH", "OPTX", "xxxx", "PB0X", "B3LP", "PSX",
                "WCX", "HSE", "RW86", "PBE", "xxxx", "C09X", "SOX", "xxxx", "Q2DX", "GAUP", "PW86",
                "B86B", "OBK8", "OB86", "EVX", "B86R", "CX13", "X3LP", "CX0", "R860", "CX0P",
                "AHCX", "AHF2", "AHPB", "AHPS", "CX14", "CX15", "BR0", "CX16", "C090", "B86X",
                "B88X", "BEEX", "HHNX", "W31X", "W32X", "AHBR", "EHPB", "HJPB", "HJPS", "W3MX",
            ]),
            dft_GGAc_name: names([
                "NOGC", "P86", "GGC", "BLYP", "PBC", "HCTH", "NONE", "B3LP", "PSC", "PBE", "xxxx",
                "xxxx", "Q2DC", "xxxx", "BEEC", "xxxx",
            ]),
            dft_MGGA_name: names([
                "NONE", "TPSS", "M06L", "TB09", "NONE", "SCAN", "SCA0", "xxxx", "xxxx",
            ]),
            dft_full: [
                dft_label {
                    name: FChar::from("PZ"),
                    name2: FChar::from("LDA"),
                    IDs: [1, 1, 0, 0, 0, 0],
                },
                dft_label {
                    name: FChar::from("PW"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 0, 0, 0, 0],
                },
                dft_label {
                    name: FChar::from("VWN-RPA"),
                    name2: FChar::from("none"),
                    IDs: [1, 11, 0, 0, 0, 0],
                },
                dft_label {
                    name: FChar::from("OEP"),
                    name2: FChar::from("none"),
                    IDs: [4, 0, 0, 0, 0, 0],
                },
                dft_label {
                    name: FChar::from("KLI"),
                    name2: FChar::from("none"),
                    IDs: [10, 0, 0, 0, 0, 0],
                },
                dft_label {
                    name: FChar::from("HF"),
                    name2: FChar::from("none"),
                    IDs: [5, 0, 0, 0, 0, 0],
                },
                dft_label {
                    name: FChar::from("PBE"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 3, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("B88"),
                    name2: FChar::from("none"),
                    IDs: [1, 1, 1, 0, 0, 0],
                },
                dft_label {
                    name: FChar::from("BP"),
                    name2: FChar::from("none"),
                    IDs: [1, 1, 1, 1, 0, 0],
                },
                dft_label {
                    name: FChar::from("PW91"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 2, 2, 0, 0],
                },
                dft_label {
                    name: FChar::from("REVPBE"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 4, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("PBESOL"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 10, 8, 0, 0],
                },
                dft_label {
                    name: FChar::from("BLYP"),
                    name2: FChar::from("none"),
                    IDs: [1, 3, 1, 3, 0, 0],
                },
                dft_label {
                    name: FChar::from("OPTBK88"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 23, 1, 0, 0],
                },
                dft_label {
                    name: FChar::from("OPTB86B"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 24, 1, 0, 0],
                },
                dft_label {
                    name: FChar::from("PBC"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 0, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("HCTH"),
                    name2: FChar::from("none"),
                    IDs: [0, 0, 5, 5, 0, 0],
                },
                dft_label {
                    name: FChar::from("OLYP"),
                    name2: FChar::from("none"),
                    IDs: [0, 3, 6, 3, 0, 0],
                },
                dft_label {
                    name: FChar::from("WC"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 11, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("PW86PBE"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 21, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("B86BPBE"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 22, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("PBEQ2D"),
                    name2: FChar::from("Q2D"),
                    IDs: [1, 4, 19, 12, 0, 0],
                },
                dft_label {
                    name: FChar::from("SOGGA"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 17, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("EV93"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 25, 0, 0, 0],
                },
                dft_label {
                    name: FChar::from("RPBE"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 44, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("PBE0"),
                    name2: FChar::from("none"),
                    IDs: [6, 4, 8, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("B86BPBEX"),
                    name2: FChar::from("none"),
                    IDs: [6, 4, 41, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("BHAHLYP"),
                    name2: FChar::from("BHANDHLYP"),
                    IDs: [6, 4, 42, 3, 0, 0],
                },
                dft_label {
                    name: FChar::from("HSE"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 12, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("GAUP"),
                    name2: FChar::from("GAUPBE"),
                    IDs: [1, 4, 20, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("B3LYP"),
                    name2: FChar::from("none"),
                    IDs: [7, 12, 9, 7, 0, 0],
                },
                dft_label {
                    name: FChar::from("B3LYP-V1R"),
                    name2: FChar::from("none"),
                    IDs: [7, 13, 9, 7, 0, 0],
                },
                dft_label {
                    name: FChar::from("X3LYP"),
                    name2: FChar::from("none"),
                    IDs: [9, 14, 28, 13, 0, 0],
                },
                dft_label {
                    name: FChar::from("TPSS"),
                    name2: FChar::from("none"),
                    IDs: [0, 0, 0, 0, 1, 0],
                },
                dft_label {
                    name: FChar::from("M06L"),
                    name2: FChar::from("none"),
                    IDs: [0, 0, 0, 0, 2, 0],
                },
                dft_label {
                    name: FChar::from("TB09"),
                    name2: FChar::from("none"),
                    IDs: [0, 0, 0, 0, 3, 0],
                },
                dft_label {
                    name: FChar::from("SCAN"),
                    name2: FChar::from("none"),
                    IDs: [0, 0, 0, 0, 5, 0],
                },
                dft_label {
                    name: FChar::from("SCAN0"),
                    name2: FChar::from("none"),
                    IDs: [0, 0, 0, 0, 6, 0],
                },
                dft_label {
                    name: FChar::from("R2SCAN"),
                    name2: FChar::from("none"),
                    IDs: [0, 0, 0, 0, 7, 0],
                },
                dft_label {
                    name: FChar::from("PBE-AH"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 34, 4, 0, 0],
                },
                dft_label {
                    name: FChar::from("PBESOL-AH"),
                    name2: FChar::from("none"),
                    IDs: [1, 4, 35, 8, 0, 0],
                },
                dft_label {
                    name: FChar::from("RSCAN"),
                    name2: FChar::from("none"),
                    IDs: [0, 0, 0, 0, 8, 0],
                },
                dft_label {
                    name: FChar::from("BEEF_LXC"),
                    name2: FChar::from("none"),
                    IDs: [0, 0, 0, 15, 0, 0],
                },
            ],
        }
    }
}

impl DftList {
    /// CHARACTER comparison pads the shorter operand with spaces. No case
    /// conversion, substring matching, locale handling or special alias exists.
    pub fn get_IDs_from_shortname(&self, name: &[u8], IDs: &mut [i32; 6]) {
        *IDs = [notset; 6];
        let name = crate::fortran::trim(name);
        for entry in &self.dft_full {
            if name == entry.name.trimmed_bytes() || name == entry.name2.trimmed_bytes() {
                *IDs = entry.IDs;
                break;
            }
        }
    }

    /// Copy the first matching primary label into the caller's exact width.
    /// On a miss the INOUT name is untouched; a present INTENT(OUT) id_full
    /// becomes undefined (None), rather than retaining its caller's old value.
    pub fn get_shortname_from_IDs(
        &self,
        IDs: &[i32; 6],
        name: &mut [u8],
        mut id_full: Option<&mut Option<i32>>,
    ) {
        if let Some(value) = id_full.as_mut() {
            **value = None;
        }
        for (i, entry) in self.dft_full.iter().enumerate() {
            if *IDs == entry.IDs {
                name.fill(b' ');
                let count = name.len().min(10);
                name[..count].copy_from_slice(&entry.name.as_bytes()[..count]);
                if let Some(value) = id_full.as_mut() {
                    **value = Some(i as i32 + 1);
                }
                break;
            }
        }
    }
}
