//! QE 7.6 atomic/src/default_conf.f90, Copyright (C) 2012 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The ground state configurations of the elements from hydrogen to
//! lawrencium.

use crate::diagnostics::QeError;
use crate::fortran::FChar;
use crate::fortran::stream::Result;

/// This subroutine provides a default electronic configuration for each atom.
/// The original leaves config as it is for other numbers.
pub fn default_conf(zed: f64, config: &mut FChar<80>) -> Result<()> {
    let ized = zed.round();
    if (zed - ized).abs() > 1.0e-8 {
        return Err(QeError {
            routine: "default_conf",
            message: "integer zed is required",
            code: 1,
        }
        .into());
    }
    let ground_state = match ized as i32 {
        1 => "1s1.0",
        2 => "1s2.0",
        3 => "[He] 2s1.0",
        4 => "[He] 2s2.0",
        5 => "[He] 2s2.0 2p1.0",
        6 => "[He] 2s2.0 2p2.0",
        7 => "[He] 2s2.0 2p3.0",
        8 => "[He] 2s2.0 2p4.0",
        9 => "[He] 2s2.0 2p5.0",
        10 => "[He] 2s2.0 2p6.0",
        11 => "[Ne] 3s1.0",
        12 => "[Ne] 3s2.0",
        13 => "[Ne] 3s2.0 3p1.0",
        14 => "[Ne] 3s2.0 3p2.0",
        15 => "[Ne] 3s2.0 3p3.0",
        16 => "[Ne] 3s2.0 3p4.0",
        17 => "[Ne] 3s2.0 3p5.0",
        18 => "[Ne] 3s2.0 3p6.0",
        19 => "[Ar] 4s1.0",
        20 => "[Ar] 4s2.0",
        21 => "[Ar] 4s2.0 3d1.0",
        22 => "[Ar] 4s2.0 3d2.0",
        23 => "[Ar] 4s2.0 3d3.0",
        24 => "[Ar] 4s1.0 3d5.0",
        25 => "[Ar] 4s2.0 3d5.0",
        26 => "[Ar] 4s2.0 3d6.0",
        27 => "[Ar] 4s2.0 3d7.0",
        28 => "[Ar] 4s2.0 3d8.0",
        29 => "[Ar] 4s1.0 3d10.0",
        30 => "[Ar] 4s2.0 3d10.0",
        31 => "[Ar] 4s2.0 3d10.0 4p1.0",
        32 => "[Ar] 4s2.0 3d10.0 4p2.0",
        33 => "[Ar] 4s2.0 3d10.0 4p3.0",
        34 => "[Ar] 4s2.0 3d10.0 4p4.0",
        35 => "[Ar] 4s2.0 3d10.0 4p5.0",
        36 => "[Ar] 4s2.0 3d10.0 4p6.0",
        37 => "[Kr] 5s1.0",
        38 => "[Kr] 5s2.0",
        39 => "[Kr] 5s2.0 4d1.0",
        40 => "[Kr] 5s2.0 4d2.0",
        41 => "[Kr] 5s1.0 4d4.0",
        42 => "[Kr] 5s1.0 4d5.0",
        43 => "[Kr] 5s2.0 4d5.0",
        44 => "[Kr] 5s1.0 4d7.0",
        45 => "[Kr] 5s1.0 4d8.0",
        46 => "[Kr] 5s0.0 4d10.0",
        47 => "[Kr] 5s1.0 4d10.0",
        48 => "[Kr] 5s2.0 4d10.0",
        49 => "[Kr] 5s2.0 4d10.0 5p1.0",
        50 => "[Kr] 5s2.0 4d10.0 5p2.0",
        51 => "[Kr] 5s2.0 4d10.0 5p3.0",
        52 => "[Kr] 5s2.0 4d10.0 5p4.0",
        53 => "[Kr] 5s2.0 4d10.0 5p5.0",
        54 => "[Kr] 5s2.0 4d10.0 5p6.0",
        55 => "[Xe] 6s1.0",
        56 => "[Xe] 6s2.0",
        57 => "[Xe] 6s2.0 5d1.0 4f0.0",
        58 => "[Xe] 6s2.0 5d1.0 4f1.0",
        59 => "[Xe] 6s2.0 5d0.0 4f3.0",
        60 => "[Xe] 6s2.0 5d0.0 4f4.0",
        61 => "[Xe] 6s2.0 5d0.0 4f5.0",
        62 => "[Xe] 6s2.0 5d0.0 4f6.0",
        63 => "[Xe] 6s2.0 5d0.0 4f7.0",
        64 => "[Xe] 6s2.0 5d1.0 4f7.0",
        65 => "[Xe] 6s2.0 5d0.0 4f9.0",
        66 => "[Xe] 6s2.0 5d0.0 4f10.0",
        67 => "[Xe] 6s2.0 5d0.0 4f11.0",
        68 => "[Xe] 6s2.0 5d0.0 4f12.0",
        69 => "[Xe] 6s2.0 5d0.0 4f13.0",
        70 => "[Xe] 6s2.0 5d0.0 4f14.0",
        71 => "[Xe] 6s2.0 5d1.0 4f14.0",
        72 => "[Xe] 6s2.0 5d2.0 4f14.0",
        73 => "[Xe] 6s2.0 5d3.0 4f14.0",
        74 => "[Xe] 6s2.0 5d4.0 4f14.0",
        75 => "[Xe] 6s2.0 5d5.0 4f14.0",
        76 => "[Xe] 6s2.0 5d6.0 4f14.0",
        77 => "[Xe] 6s2.0 5d7.0 4f14.0",
        78 => "[Xe] 6s1.0 5d9.0 4f14.0",
        79 => "[Xe] 6s1.0 5d10.0 4f14.0",
        80 => "[Xe] 6s2.0 5d10.0 4f14.0",
        81 => "[Xe] 6s2.0 5d10.0 4f14.0 6p1.0",
        82 => "[Xe] 6s2.0 5d10.0 4f14.0 6p2.0",
        83 => "[Xe] 6s2.0 5d10.0 4f14.0 6p3.0",
        84 => "[Xe] 6s2.0 5d10.0 4f14.0 6p4.0",
        85 => "[Xe] 6s2.0 5d10.0 4f14.0 6p5.0",
        86 => "[Xe] 6s2.0 5d10.0 4f14.0 6p6.0",
        87 => "[Rn] 7s1.0",
        88 => "[Rn] 7s2.0",
        89 => "[Rn] 7s2.0 6d1.0 5f0.0",
        90 => "[Rn] 7s2.0 6d2.0 5f0.0",
        91 => "[Rn] 7s2.0 6d1.0 5f2.0",
        92 => "[Rn] 7s2.0 6d1.0 5f3.0",
        93 => "[Rn] 7s2.0 6d1.0 5f4.0",
        94 => "[Rn] 7s2.0 6d0.0 5f6.0",
        95 => "[Rn] 7s2.0 6d0.0 5f7.0",
        96 => "[Rn] 7s2.0 6d1.0 5f7.0",
        97 => "[Rn] 7s2.0 6d0.0 5f9.0",
        98 => "[Rn] 7s2.0 6d0.0 5f10.0",
        99 => "[Rn] 7s2.0 6d0.0 5f11.0",
        100 => "[Rn] 7s2.0 6d0.0 5f12.0",
        101 => "[Rn] 7s2.0 6d0.0 5f13.0",
        102 => "[Rn] 7s2.0 6d0.0 5f14.0",
        103 => "[Rn] 7s2.0 7p1.0 5f14.0",
        _ => return Ok(()),
    };
    *config = FChar::from(ground_state);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic::el_config::tests::states;

    #[test]
    fn every_ground_state_is_neutral() {
        for zed in 1..=103 {
            let mut config = FChar::from("default");
            default_conf(f64::from(zed), &mut config).unwrap();
            let states = states(&config.to_string(), 0, 0).unwrap();
            assert_eq!(states.oc.iter().sum::<f64>(), f64::from(zed));
        }
        let mut config = FChar::from("default");
        default_conf(104.0, &mut config).unwrap();
        assert_eq!(config, FChar::from("default"));
        let error = default_conf(1.5, &mut config).unwrap_err();
        assert_eq!(
            error.to_string(),
            "default_conf: integer zed is required (1)"
        );
    }
}
