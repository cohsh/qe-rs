use qe_rs::fortran::{FArray, FChar};
use qe_rs::upf::pseudo_types::*;
use std::io::{self, Read};
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|x| format!("{x:02X}")).collect()
}
fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    for line in input.lines() {
        let values: Vec<i32> = line
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let (case, op, seed, mask) = (values[0], values[1], values[2], values[3]);
        let mut paw = paw_in_upf::default();
        let mut upf = pseudo_upf::default();
        let mut conf = pseudo_config::default();
        if (mask + 1) % 3 != 0 {
            paw.ae_rho_atc =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 1.0) / 8.0; 2]).unwrap());
        }
        if (mask + 2) % 3 != 0 {
            paw.pfunc = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 2.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        if (mask + 3) % 3 != 0 {
            paw.pfunc_rel = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 3.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        if (mask + 4) % 3 != 0 {
            paw.ptfunc = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 4.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        if (mask + 5) % 3 != 0 {
            paw.aewfc_rel = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 5.0) / 8.0; 4]).unwrap(),
            );
        }
        if (mask + 6) % 3 != 0 {
            paw.ae_vloc =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 6.0) / 8.0; 2]).unwrap());
        }
        if (mask + 7) % 3 != 0 {
            paw.oc = Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 7.0) / 8.0; 2]).unwrap());
        }
        if (mask + 8) % 3 != 0 {
            paw.augmom = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 8.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        paw.raug = Some((seed as f64 + 9.0) / 8.0);
        paw.iraug = Some(seed + 10);
        paw.lmax_aug = Some(seed + 11);
        paw.core_energy = Some((seed as f64 + 12.0) / 8.0);
        paw.augshape = Some(FChar::<12>::from_bytes(
            &[33 + ((seed + 13) % 90) as u8; 12],
        ));
        upf.generated = Some(FChar::<80>::from_bytes(
            &[33 + ((seed + 14) % 90) as u8; 80],
        ));
        upf.author = Some(FChar::<80>::from_bytes(
            &[33 + ((seed + 15) % 90) as u8; 80],
        ));
        upf.date = Some(FChar::<80>::from_bytes(
            &[33 + ((seed + 16) % 90) as u8; 80],
        ));
        upf.comment = Some(FChar::<80>::from_bytes(
            &[33 + ((seed + 17) % 90) as u8; 80],
        ));
        upf.psd = Some(FChar::<2>::from_bytes(&[33 + ((seed + 18) % 90) as u8; 2]));
        upf.typ = Some(FChar::<4>::from_bytes(&[33 + ((seed + 19) % 90) as u8; 4]));
        upf.rel = Some(FChar::<6>::from_bytes(&[33 + ((seed + 20) % 90) as u8; 6]));
        upf.tvanp = Some((seed + 21) % 2 == 0);
        upf.tcoulombp = Some((seed + 22) % 2 == 0);
        upf.nlcc = Some((seed + 23) % 2 == 0);
        upf.is_gth = Some((seed + 24) % 2 == 0);
        upf.is_multiproj = Some((seed + 25) % 2 == 0);
        upf.with_metagga_info = Some((seed + 26) % 2 == 0);
        upf.dft = Some(FChar::<25>::from_bytes(
            &[33 + ((seed + 27) % 90) as u8; 25],
        ));
        upf.zp = Some((seed as f64 + 28.0) / 8.0);
        upf.etotps = Some((seed as f64 + 29.0) / 8.0);
        upf.ecutwfc = Some((seed as f64 + 30.0) / 8.0);
        upf.ecutrho = Some((seed as f64 + 31.0) / 8.0);
        upf.nv = Some(FChar::<11>::from_bytes(
            &[33 + ((seed + 32) % 90) as u8; 11],
        ));
        upf.lmax = Some(seed + 33);
        upf.lmax_rho = Some(seed + 34);
        if (mask + 35) % 3 != 0 {
            upf.vnl = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 35.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        upf.nwfc = Some(seed + 36);
        upf.nbeta = Some(seed + 37);
        if (mask + 38) % 3 != 0 {
            upf.kbeta = Some(FArray::from_vec([2], [-1], vec![seed + 38; 2]).unwrap());
        }
        upf.kkbeta = Some(seed + 39);
        if (mask + 40) % 3 != 0 {
            upf.lll = Some(FArray::from_vec([2], [-1], vec![seed + 40; 2]).unwrap());
        }
        if (mask + 41) % 3 != 0 {
            upf.beta = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 41.0) / 8.0; 4]).unwrap(),
            );
        }
        if (mask + 42) % 3 != 0 {
            upf.els = Some(
                FArray::from_vec(
                    [2],
                    [-1],
                    vec![FChar::<2>::from_bytes(&[33 + ((seed + 42) % 90) as u8; 2]); 2],
                )
                .unwrap(),
            );
        }
        if (mask + 43) % 3 != 0 {
            upf.els_beta = Some(
                FArray::from_vec(
                    [2],
                    [-1],
                    vec![FChar::<2>::from_bytes(&[33 + ((seed + 43) % 90) as u8; 2]); 2],
                )
                .unwrap(),
            );
        }
        if (mask + 44) % 3 != 0 {
            upf.nchi = Some(FArray::from_vec([2], [-1], vec![seed + 44; 2]).unwrap());
        }
        if (mask + 45) % 3 != 0 {
            upf.lchi = Some(FArray::from_vec([2], [-1], vec![seed + 45; 2]).unwrap());
        }
        if (mask + 46) % 3 != 0 {
            upf.oc =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 46.0) / 8.0; 2]).unwrap());
        }
        if (mask + 47) % 3 != 0 {
            upf.epseu =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 47.0) / 8.0; 2]).unwrap());
        }
        if (mask + 48) % 3 != 0 {
            upf.rcut_chi =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 48.0) / 8.0; 2]).unwrap());
        }
        if (mask + 49) % 3 != 0 {
            upf.rcutus_chi =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 49.0) / 8.0; 2]).unwrap());
        }
        if (mask + 50) % 3 != 0 {
            upf.chi = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 50.0) / 8.0; 4]).unwrap(),
            );
        }
        if (mask + 51) % 3 != 0 {
            upf.rho_at =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 51.0) / 8.0; 2]).unwrap());
        }
        upf.mesh = Some(seed + 52);
        upf.xmin = Some((seed as f64 + 53.0) / 8.0);
        upf.rmax = Some((seed as f64 + 54.0) / 8.0);
        upf.zmesh = Some((seed as f64 + 55.0) / 8.0);
        upf.dx = Some((seed as f64 + 56.0) / 8.0);
        if (mask + 57) % 3 != 0 {
            upf.r = Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 57.0) / 8.0; 2]).unwrap());
        }
        if (mask + 58) % 3 != 0 {
            upf.rab =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 58.0) / 8.0; 2]).unwrap());
        }
        if (mask + 59) % 3 != 0 {
            upf.rho_atc =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 59.0) / 8.0; 2]).unwrap());
        }
        upf.lloc = Some(seed + 60);
        upf.rcloc = Some((seed as f64 + 61.0) / 8.0);
        if (mask + 62) % 3 != 0 {
            upf.vloc =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 62.0) / 8.0; 2]).unwrap());
        }
        if (mask + 63) % 3 != 0 {
            upf.dion = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 63.0) / 8.0; 4]).unwrap(),
            );
        }
        upf.q_with_l = Some((seed + 64) % 2 == 0);
        upf.nqf = Some(seed + 65);
        upf.nqlc = Some(seed + 66);
        upf.qqq_eps = Some((seed as f64 + 67.0) / 8.0);
        if (mask + 68) % 3 != 0 {
            upf.rinner =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 68.0) / 8.0; 2]).unwrap());
        }
        if (mask + 69) % 3 != 0 {
            upf.qqq = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 69.0) / 8.0; 4]).unwrap(),
            );
        }
        if (mask + 70) % 3 != 0 {
            upf.qfunc = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 70.0) / 8.0; 4]).unwrap(),
            );
        }
        if (mask + 71) % 3 != 0 {
            upf.qfuncl = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 71.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        if (mask + 72) % 3 != 0 {
            upf.qfcoef = Some(
                FArray::from_vec(
                    [2, 2, 2, 2],
                    [-1, 0, 1, 2],
                    vec![(seed as f64 + 72.0) / 8.0; 16],
                )
                .unwrap(),
            );
        }
        if (mask + 73) % 3 != 0 {
            upf.tau_core =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 73.0) / 8.0; 2]).unwrap());
        }
        if (mask + 74) % 3 != 0 {
            upf.tau_atom =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 74.0) / 8.0; 2]).unwrap());
        }
        upf.has_wfc = Some((seed + 75) % 2 == 0);
        if (mask + 76) % 3 != 0 {
            upf.aewfc = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 76.0) / 8.0; 4]).unwrap(),
            );
        }
        if (mask + 77) % 3 != 0 {
            upf.pswfc = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 77.0) / 8.0; 4]).unwrap(),
            );
        }
        upf.has_so = Some((seed + 78) % 2 == 0);
        if (mask + 79) % 3 != 0 {
            upf.rcut =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 79.0) / 8.0; 2]).unwrap());
        }
        if (mask + 80) % 3 != 0 {
            upf.rcutus =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 80.0) / 8.0; 2]).unwrap());
        }
        if (mask + 81) % 3 != 0 {
            upf.jchi =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 81.0) / 8.0; 2]).unwrap());
        }
        if (mask + 82) % 3 != 0 {
            upf.jjj =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 82.0) / 8.0; 2]).unwrap());
        }
        upf.paw_data_format = Some(seed + 83);
        upf.tpawp = Some((seed + 84) % 2 == 0);
        upf.has_gipaw = Some((seed + 85) % 2 == 0);
        upf.paw_as_gipaw = Some((seed + 86) % 2 == 0);
        upf.gipaw_data_format = Some(seed + 87);
        upf.gipaw_ncore_orbitals = Some(seed + 88);
        if (mask + 89) % 3 != 0 {
            upf.gipaw_core_orbital_n =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 89.0) / 8.0; 2]).unwrap());
        }
        if (mask + 90) % 3 != 0 {
            upf.gipaw_core_orbital_l =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 90.0) / 8.0; 2]).unwrap());
        }
        if (mask + 91) % 3 != 0 {
            upf.gipaw_core_orbital_el = Some(
                FArray::from_vec(
                    [2],
                    [-1],
                    vec![FChar::<2>::from_bytes(&[33 + ((seed + 91) % 90) as u8; 2]); 2],
                )
                .unwrap(),
            );
        }
        if (mask + 92) % 3 != 0 {
            upf.gipaw_core_orbital = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 92.0) / 8.0; 4]).unwrap(),
            );
        }
        if (mask + 93) % 3 != 0 {
            upf.gipaw_vlocal_ae =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 93.0) / 8.0; 2]).unwrap());
        }
        if (mask + 94) % 3 != 0 {
            upf.gipaw_vlocal_ps =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 94.0) / 8.0; 2]).unwrap());
        }
        upf.gipaw_wfs_nchannels = Some(seed + 95);
        if (mask + 96) % 3 != 0 {
            upf.gipaw_wfs_el = Some(
                FArray::from_vec(
                    [2],
                    [-1],
                    vec![FChar::<2>::from_bytes(&[33 + ((seed + 96) % 90) as u8; 2]); 2],
                )
                .unwrap(),
            );
        }
        if (mask + 97) % 3 != 0 {
            upf.gipaw_wfs_ll = Some(FArray::from_vec([2], [-1], vec![seed + 97; 2]).unwrap());
        }
        if (mask + 98) % 3 != 0 {
            upf.gipaw_wfs_ae = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 98.0) / 8.0; 4]).unwrap(),
            );
        }
        if (mask + 99) % 3 != 0 {
            upf.gipaw_wfs_rcut =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 99.0) / 8.0; 2]).unwrap());
        }
        if (mask + 100) % 3 != 0 {
            upf.gipaw_wfs_rcutus =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 100.0) / 8.0; 2]).unwrap());
        }
        if (mask + 101) % 3 != 0 {
            upf.gipaw_wfs_ps = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 101.0) / 8.0; 4]).unwrap(),
            );
        }
        upf.MD5_cksum = Some(FChar::<32>::from_bytes(
            &[33 + ((seed + 102) % 90) as u8; 32],
        ));
        conf.nwfs = Some(seed + 103);
        conf.pseud = Some(FChar::<32>::from_bytes(
            &[33 + ((seed + 104) % 90) as u8; 32],
        ));
        if (mask + 105) % 3 != 0 {
            conf.els = Some(
                FArray::from_vec(
                    [2],
                    [-1],
                    vec![FChar::<2>::from_bytes(&[33 + ((seed + 105) % 90) as u8; 2]); 2],
                )
                .unwrap(),
            );
        }
        if (mask + 106) % 3 != 0 {
            conf.nns = Some(FArray::from_vec([2], [-1], vec![seed + 106; 2]).unwrap());
        }
        if (mask + 107) % 3 != 0 {
            conf.lls = Some(FArray::from_vec([2], [-1], vec![seed + 107; 2]).unwrap());
        }
        if (mask + 108) % 3 != 0 {
            conf.ocs =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 108.0) / 8.0; 2]).unwrap());
        }
        if (mask + 109) % 3 != 0 {
            conf.rcut =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 109.0) / 8.0; 2]).unwrap());
        }
        if (mask + 110) % 3 != 0 {
            conf.rcutus =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 110.0) / 8.0; 2]).unwrap());
        }
        if (mask + 111) % 3 != 0 {
            conf.enls =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 111.0) / 8.0; 2]).unwrap());
        }
        if (mask + 112) % 3 != 0 {
            upf.paw.ae_rho_atc =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 112.0) / 8.0; 2]).unwrap());
        }
        if (mask + 113) % 3 != 0 {
            upf.paw.pfunc = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 113.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        if (mask + 114) % 3 != 0 {
            upf.paw.pfunc_rel = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 114.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        if (mask + 115) % 3 != 0 {
            upf.paw.ptfunc = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 115.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        if (mask + 116) % 3 != 0 {
            upf.paw.aewfc_rel = Some(
                FArray::from_vec([2, 2], [-1, 0], vec![(seed as f64 + 116.0) / 8.0; 4]).unwrap(),
            );
        }
        if (mask + 117) % 3 != 0 {
            upf.paw.ae_vloc =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 117.0) / 8.0; 2]).unwrap());
        }
        if (mask + 118) % 3 != 0 {
            upf.paw.oc =
                Some(FArray::from_vec([2], [-1], vec![(seed as f64 + 118.0) / 8.0; 2]).unwrap());
        }
        if (mask + 119) % 3 != 0 {
            upf.paw.augmom = Some(
                FArray::from_vec([2, 2, 2], [-1, 0, 1], vec![(seed as f64 + 119.0) / 8.0; 8])
                    .unwrap(),
            );
        }
        upf.paw.raug = Some((seed as f64 + 120.0) / 8.0);
        upf.paw.iraug = Some(seed + 121);
        upf.paw.lmax_aug = Some(seed + 122);
        upf.paw.core_energy = Some((seed as f64 + 123.0) / 8.0);
        upf.paw.augshape = Some(FChar::<12>::from_bytes(
            &[33 + ((seed + 124) % 90) as u8; 12],
        ));
        match op {
            0 => {}
            1 => reset_upf(&mut upf),
            2 => deallocate_paw_in_upf(&mut paw),
            3 => deallocate_gipaw_in_upf(&mut upf),
            4 => deallocate_pseudo_upf(&mut upf),
            5 => deallocate_pseudo_config(&mut conf),
            6 => {
                deallocate_paw_in_upf(&mut paw);
                deallocate_paw_in_upf(&mut paw);
                deallocate_pseudo_upf(&mut upf);
                deallocate_pseudo_upf(&mut upf);
                deallocate_pseudo_config(&mut conf);
                deallocate_pseudo_config(&mut conf);
            }
            7 => {
                reset_upf(&mut upf);
                deallocate_gipaw_in_upf(&mut upf);
            }
            _ => panic!("operation"),
        };
        println!("CASE {case}");
        if let Some(array) = &paw.ae_rho_atc {
            println!("paw.ae_rho_atc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("paw.ae_rho_atc U");
        }
        if let Some(array) = &paw.pfunc {
            println!("paw.pfunc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("paw.pfunc U");
        }
        if let Some(array) = &paw.pfunc_rel {
            println!("paw.pfunc_rel A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("paw.pfunc_rel U");
        }
        if let Some(array) = &paw.ptfunc {
            println!("paw.ptfunc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("paw.ptfunc U");
        }
        if let Some(array) = &paw.aewfc_rel {
            println!("paw.aewfc_rel A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("paw.aewfc_rel U");
        }
        if let Some(array) = &paw.ae_vloc {
            println!("paw.ae_vloc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("paw.ae_vloc U");
        }
        if let Some(array) = &paw.oc {
            println!("paw.oc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("paw.oc U");
        }
        if let Some(array) = &paw.augmom {
            println!("paw.augmom A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("paw.augmom U");
        }
        println!("paw.raug {:016X}", paw.raug.unwrap().to_bits());
        println!("paw.iraug {}", paw.iraug.unwrap());
        println!("paw.lmax_aug {}", paw.lmax_aug.unwrap());
        println!(
            "paw.core_energy {:016X}",
            paw.core_energy.unwrap().to_bits()
        );
        println!(
            "paw.augshape {}",
            hex(paw.augshape.as_ref().unwrap().as_bytes())
        );
        println!(
            "upf.generated {}",
            hex(upf.generated.as_ref().unwrap().as_bytes())
        );
        println!(
            "upf.author {}",
            hex(upf.author.as_ref().unwrap().as_bytes())
        );
        println!("upf.date {}", hex(upf.date.as_ref().unwrap().as_bytes()));
        println!(
            "upf.comment {}",
            hex(upf.comment.as_ref().unwrap().as_bytes())
        );
        println!("upf.psd {}", hex(upf.psd.as_ref().unwrap().as_bytes()));
        println!("upf.typ {}", hex(upf.typ.as_ref().unwrap().as_bytes()));
        println!("upf.rel {}", hex(upf.rel.as_ref().unwrap().as_bytes()));
        println!("upf.tvanp {}", if upf.tvanp.unwrap() { "T" } else { "F" });
        println!(
            "upf.tcoulombp {}",
            if upf.tcoulombp.unwrap() { "T" } else { "F" }
        );
        println!("upf.nlcc {}", if upf.nlcc.unwrap() { "T" } else { "F" });
        println!("upf.is_gth {}", if upf.is_gth.unwrap() { "T" } else { "F" });
        println!(
            "upf.is_multiproj {}",
            if upf.is_multiproj.unwrap() { "T" } else { "F" }
        );
        println!(
            "upf.with_metagga_info {}",
            if upf.with_metagga_info.unwrap() {
                "T"
            } else {
                "F"
            }
        );
        println!("upf.dft {}", hex(upf.dft.as_ref().unwrap().as_bytes()));
        println!("upf.zp {:016X}", upf.zp.unwrap().to_bits());
        println!("upf.etotps {:016X}", upf.etotps.unwrap().to_bits());
        println!("upf.ecutwfc {:016X}", upf.ecutwfc.unwrap().to_bits());
        println!("upf.ecutrho {:016X}", upf.ecutrho.unwrap().to_bits());
        println!("upf.nv {}", hex(upf.nv.as_ref().unwrap().as_bytes()));
        println!("upf.lmax {}", upf.lmax.unwrap());
        println!("upf.lmax_rho {}", upf.lmax_rho.unwrap());
        if let Some(array) = &upf.vnl {
            println!("upf.vnl A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.vnl U");
        }
        println!("upf.nwfc {}", upf.nwfc.unwrap());
        println!("upf.nbeta {}", upf.nbeta.unwrap());
        if let Some(array) = &upf.kbeta {
            println!("upf.kbeta A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{value}");
            }
        } else {
            println!("upf.kbeta U");
        }
        println!("upf.kkbeta {}", upf.kkbeta.unwrap());
        if let Some(array) = &upf.lll {
            println!("upf.lll A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{value}");
            }
        } else {
            println!("upf.lll U");
        }
        if let Some(array) = &upf.beta {
            println!("upf.beta A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.beta U");
        }
        if let Some(array) = &upf.els {
            println!("upf.els A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{}", hex(value.as_bytes()));
            }
        } else {
            println!("upf.els U");
        }
        if let Some(array) = &upf.els_beta {
            println!("upf.els_beta A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{}", hex(value.as_bytes()));
            }
        } else {
            println!("upf.els_beta U");
        }
        if let Some(array) = &upf.nchi {
            println!("upf.nchi A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{value}");
            }
        } else {
            println!("upf.nchi U");
        }
        if let Some(array) = &upf.lchi {
            println!("upf.lchi A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{value}");
            }
        } else {
            println!("upf.lchi U");
        }
        if let Some(array) = &upf.oc {
            println!("upf.oc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.oc U");
        }
        if let Some(array) = &upf.epseu {
            println!("upf.epseu A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.epseu U");
        }
        if let Some(array) = &upf.rcut_chi {
            println!("upf.rcut_chi A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.rcut_chi U");
        }
        if let Some(array) = &upf.rcutus_chi {
            println!("upf.rcutus_chi A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.rcutus_chi U");
        }
        if let Some(array) = &upf.chi {
            println!("upf.chi A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.chi U");
        }
        if let Some(array) = &upf.rho_at {
            println!("upf.rho_at A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.rho_at U");
        }
        println!("upf.mesh {}", upf.mesh.unwrap());
        println!("upf.xmin {:016X}", upf.xmin.unwrap().to_bits());
        println!("upf.rmax {:016X}", upf.rmax.unwrap().to_bits());
        println!("upf.zmesh {:016X}", upf.zmesh.unwrap().to_bits());
        println!("upf.dx {:016X}", upf.dx.unwrap().to_bits());
        if let Some(array) = &upf.r {
            println!("upf.r A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.r U");
        }
        if let Some(array) = &upf.rab {
            println!("upf.rab A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.rab U");
        }
        if let Some(array) = &upf.rho_atc {
            println!("upf.rho_atc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.rho_atc U");
        }
        println!("upf.lloc {}", upf.lloc.unwrap());
        println!("upf.rcloc {:016X}", upf.rcloc.unwrap().to_bits());
        if let Some(array) = &upf.vloc {
            println!("upf.vloc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.vloc U");
        }
        if let Some(array) = &upf.dion {
            println!("upf.dion A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.dion U");
        }
        println!(
            "upf.q_with_l {}",
            if upf.q_with_l.unwrap() { "T" } else { "F" }
        );
        println!("upf.nqf {}", upf.nqf.unwrap());
        println!("upf.nqlc {}", upf.nqlc.unwrap());
        println!("upf.qqq_eps {:016X}", upf.qqq_eps.unwrap().to_bits());
        if let Some(array) = &upf.rinner {
            println!("upf.rinner A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.rinner U");
        }
        if let Some(array) = &upf.qqq {
            println!("upf.qqq A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.qqq U");
        }
        if let Some(array) = &upf.qfunc {
            println!("upf.qfunc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.qfunc U");
        }
        if let Some(array) = &upf.qfuncl {
            println!("upf.qfuncl A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.qfuncl U");
        }
        if let Some(array) = &upf.qfcoef {
            println!("upf.qfcoef A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.qfcoef U");
        }
        if let Some(array) = &upf.tau_core {
            println!("upf.tau_core A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.tau_core U");
        }
        if let Some(array) = &upf.tau_atom {
            println!("upf.tau_atom A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.tau_atom U");
        }
        println!(
            "upf.has_wfc {}",
            if upf.has_wfc.unwrap() { "T" } else { "F" }
        );
        if let Some(array) = &upf.aewfc {
            println!("upf.aewfc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.aewfc U");
        }
        if let Some(array) = &upf.pswfc {
            println!("upf.pswfc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.pswfc U");
        }
        println!("upf.has_so {}", if upf.has_so.unwrap() { "T" } else { "F" });
        if let Some(array) = &upf.rcut {
            println!("upf.rcut A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.rcut U");
        }
        if let Some(array) = &upf.rcutus {
            println!("upf.rcutus A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.rcutus U");
        }
        if let Some(array) = &upf.jchi {
            println!("upf.jchi A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.jchi U");
        }
        if let Some(array) = &upf.jjj {
            println!("upf.jjj A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.jjj U");
        }
        println!("upf.paw_data_format {}", upf.paw_data_format.unwrap());
        println!("upf.tpawp {}", if upf.tpawp.unwrap() { "T" } else { "F" });
        println!(
            "upf.has_gipaw {}",
            if upf.has_gipaw.unwrap() { "T" } else { "F" }
        );
        println!(
            "upf.paw_as_gipaw {}",
            if upf.paw_as_gipaw.unwrap() { "T" } else { "F" }
        );
        println!("upf.gipaw_data_format {}", upf.gipaw_data_format.unwrap());
        println!(
            "upf.gipaw_ncore_orbitals {}",
            upf.gipaw_ncore_orbitals.unwrap()
        );
        if let Some(array) = &upf.gipaw_core_orbital_n {
            println!("upf.gipaw_core_orbital_n A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.gipaw_core_orbital_n U");
        }
        if let Some(array) = &upf.gipaw_core_orbital_l {
            println!("upf.gipaw_core_orbital_l A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.gipaw_core_orbital_l U");
        }
        if let Some(array) = &upf.gipaw_core_orbital_el {
            println!("upf.gipaw_core_orbital_el A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{}", hex(value.as_bytes()));
            }
        } else {
            println!("upf.gipaw_core_orbital_el U");
        }
        if let Some(array) = &upf.gipaw_core_orbital {
            println!("upf.gipaw_core_orbital A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.gipaw_core_orbital U");
        }
        if let Some(array) = &upf.gipaw_vlocal_ae {
            println!("upf.gipaw_vlocal_ae A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.gipaw_vlocal_ae U");
        }
        if let Some(array) = &upf.gipaw_vlocal_ps {
            println!("upf.gipaw_vlocal_ps A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.gipaw_vlocal_ps U");
        }
        println!(
            "upf.gipaw_wfs_nchannels {}",
            upf.gipaw_wfs_nchannels.unwrap()
        );
        if let Some(array) = &upf.gipaw_wfs_el {
            println!("upf.gipaw_wfs_el A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{}", hex(value.as_bytes()));
            }
        } else {
            println!("upf.gipaw_wfs_el U");
        }
        if let Some(array) = &upf.gipaw_wfs_ll {
            println!("upf.gipaw_wfs_ll A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{value}");
            }
        } else {
            println!("upf.gipaw_wfs_ll U");
        }
        if let Some(array) = &upf.gipaw_wfs_ae {
            println!("upf.gipaw_wfs_ae A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.gipaw_wfs_ae U");
        }
        if let Some(array) = &upf.gipaw_wfs_rcut {
            println!("upf.gipaw_wfs_rcut A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.gipaw_wfs_rcut U");
        }
        if let Some(array) = &upf.gipaw_wfs_rcutus {
            println!("upf.gipaw_wfs_rcutus A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.gipaw_wfs_rcutus U");
        }
        if let Some(array) = &upf.gipaw_wfs_ps {
            println!("upf.gipaw_wfs_ps A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.gipaw_wfs_ps U");
        }
        println!(
            "upf.md5_cksum {}",
            hex(upf.MD5_cksum.as_ref().unwrap().as_bytes())
        );
        println!("conf.nwfs {}", conf.nwfs.unwrap());
        println!(
            "conf.pseud {}",
            hex(conf.pseud.as_ref().unwrap().as_bytes())
        );
        if let Some(array) = &conf.els {
            println!("conf.els A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{}", hex(value.as_bytes()));
            }
        } else {
            println!("conf.els U");
        }
        if let Some(array) = &conf.nns {
            println!("conf.nns A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{value}");
            }
        } else {
            println!("conf.nns U");
        }
        if let Some(array) = &conf.lls {
            println!("conf.lls A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{value}");
            }
        } else {
            println!("conf.lls U");
        }
        if let Some(array) = &conf.ocs {
            println!("conf.ocs A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("conf.ocs U");
        }
        if let Some(array) = &conf.rcut {
            println!("conf.rcut A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("conf.rcut U");
        }
        if let Some(array) = &conf.rcutus {
            println!("conf.rcutus A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("conf.rcutus U");
        }
        if let Some(array) = &conf.enls {
            println!("conf.enls A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("conf.enls U");
        }
        if let Some(array) = &upf.paw.ae_rho_atc {
            println!("upf.paw.ae_rho_atc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.paw.ae_rho_atc U");
        }
        if let Some(array) = &upf.paw.pfunc {
            println!("upf.paw.pfunc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.paw.pfunc U");
        }
        if let Some(array) = &upf.paw.pfunc_rel {
            println!("upf.paw.pfunc_rel A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.paw.pfunc_rel U");
        }
        if let Some(array) = &upf.paw.ptfunc {
            println!("upf.paw.ptfunc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.paw.ptfunc U");
        }
        if let Some(array) = &upf.paw.aewfc_rel {
            println!("upf.paw.aewfc_rel A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.paw.aewfc_rel U");
        }
        if let Some(array) = &upf.paw.ae_vloc {
            println!("upf.paw.ae_vloc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.paw.ae_vloc U");
        }
        if let Some(array) = &upf.paw.oc {
            println!("upf.paw.oc A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.paw.oc U");
        }
        if let Some(array) = &upf.paw.augmom {
            println!("upf.paw.augmom A");
            for x in array.shape() {
                println!("{x}");
            }
            for x in array.lower_bounds() {
                println!("{x}");
            }
            for value in array.as_defined_slice().unwrap() {
                println!("{:016X}", value.to_bits());
            }
        } else {
            println!("upf.paw.augmom U");
        }
        println!("upf.paw.raug {:016X}", upf.paw.raug.unwrap().to_bits());
        println!("upf.paw.iraug {}", upf.paw.iraug.unwrap());
        println!("upf.paw.lmax_aug {}", upf.paw.lmax_aug.unwrap());
        println!(
            "upf.paw.core_energy {:016X}",
            upf.paw.core_energy.unwrap().to_bits()
        );
        println!(
            "upf.paw.augshape {}",
            hex(upf.paw.augshape.as_ref().unwrap().as_bytes())
        );
    }
}
