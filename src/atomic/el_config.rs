//! QE 7.6 atomic/src/el_config.f90, Copyright (C) 2004-2005 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Electronic configurations from a string or from input cards. The state n
//! of the original has the index n-1. read_psconfig, for the states of a
//! pseudopotential, is not translated yet.

use super::ld1_parameters::nwfx;
use crate::diagnostics::{QeError, named_error};
use crate::fortran::format::Format;
use crate::fortran::list_read::ListValue::{Character, Integer, Real};
use crate::fortran::list_read::RecordFile;
use crate::fortran::stream::{Result, fields, read_list};
use crate::fortran::{FChar, trim};
use crate::upf::upf_utils::{capital, spdf_to_l};
use std::io::BufRead;

// core states
const elc: [&str; 15] = [
    "1S", "2S", "2P", "3S", "3P", "4S", "4P", "3D", "5S", "5P", "4D", "6S", "5D", "4F", "6P",
];
const nnc: [i32; 15] = [1, 2, 2, 3, 3, 4, 4, 3, 5, 5, 4, 6, 5, 4, 6];
const llc: [i32; 15] = [0, 0, 1, 0, 1, 0, 1, 2, 0, 1, 2, 0, 2, 3, 1];
const occ: [f64; 15] = [
    2.0, 2.0, 6.0, 2.0, 6.0, 2.0, 6.0, 10.0, 2.0, 6.0, 10.0, 2.0, 10.0, 14.0, 6.0,
];

/// The states of an atom that the routines for configurations define, or split
/// for two spins or two total angular momenta. They belong to the
/// all-electron atom or to one of the tests. All arrays have more elements
/// than there are states.
pub struct States<'a> {
    /// The number of states.
    pub nwf: &'a mut usize,
    pub el: &'a mut [FChar<2>],
    pub nn: &'a mut [i32],
    pub ll: &'a mut [i32],
    pub oc: &'a mut [f64],
    pub isw: &'a mut [usize],
    pub jj: &'a mut [f64],
}

/// read electronic configuration from string "config"
/// example: config = '\[Ar\] 3d10 4s2 4p2.5'
/// Replicated wavefunctions are allowed and correspond to:
///   spin-up, spin-down for lsd;
///   j=l-1/2, j=j+1/2 for relativistic calculation and l > 0 ;
///   error in all other cases
/// See file INPUT_LD1 for full syntax
pub fn el_config(
    config: &[u8],
    rel: i32,
    lsd: i32,
    all_elec: bool,
    States {
        nwf,
        el,
        nn,
        ll,
        oc,
        isw,
        jj,
    }: States<'_>,
) -> Result<()> {
    let failure = |message, code: usize| {
        Err(QeError {
            routine: "el_config",
            message,
            code: code as i32,
        }
        .into())
    };
    let named = |message: String, code: usize| named_error("el_config", message, code as i32);
    //
    // len is the length of the string, excluding trailing blanks
    //
    let config = trim(config);
    let len = config.len();
    if len == 0 {
        return failure("empty string", 1);
    }
    //
    // first is the position of the first nonblank character in the string
    //
    let mut first = config.iter().position(|&c| c != b' ').unwrap_or(len);
    //
    // find core wavefunctions (if any)
    //
    let mut nwfc = 0;
    if all_elec && config[first] == b'[' && config.get(first + 3) == Some(&b']') {
        let core = &config[first + 1..first + 3];
        nwfc = match core {
            b"He" | b"he" | b"HE" => 1,
            b"Ne" | b"ne" | b"NE" => 3,
            b"Ar" | b"ar" | b"AR" => 5,
            b"Kr" | b"kr" | b"KR" => 8,
            b"Xe" | b"xe" | b"XE" => 11,
            b"Hg" | b"hg" | b"HG" => 14,
            b"Rn" | b"rn" | b"RN" => 15,
            _ => {
                let core = String::from_utf8_lossy(core);
                return Err(named(format!("wrong core: {core}"), 1).into());
            }
        };
        for n in 0..nwfc {
            el[n] = FChar::from(elc[n]);
            ll[n] = llc[n];
            nn[n] = nnc[n];
            oc[n] = occ[n];
            isw[n] = 1;
        }
        // find first nonblank character after core term
        first += 4;
        while first < len && config[first] == b' ' {
            first += 1;
        }
    } else {
        first = 0;
    }
    if first + 1 >= len {
        *nwf = nwfc;
        return Ok(());
    }
    //
    // now count and find the various terms "NLf" (eg: 1s2.0)
    // N=main quantum number, L=angular quantum number, f=occupancy
    //
    let separator = |c: u8| c == b' ' || c == b',';
    let (mut start, mut finish) = (vec![first], vec![]);
    for i in first + 1..len {
        let prev = config[i - 1];
        let curr = config[i];
        if separator(curr) && !separator(prev) {
            finish.push(i);
        } else if !separator(curr) && separator(prev) {
            // Before the first term there may be blanks.
            start.truncate(finish.len());
            start.push(i);
        }
    }
    finish.push(len);
    if start.len() < finish.len() {
        // The original reads a state from an undefined position.
        return Err("el_config: no state after the last comma".into());
    }
    *nwf = nwfc + start.len();
    if *nwf > nwfx {
        return Err(named_error("config", "too many states".into(), *nwf as i32).into());
    }
    //
    // extract N,L,f from "NLf" terms !
    //
    for n in nwfc..*nwf {
        let (start, finish) = (start[n - nwfc], finish[n - nwfc]);
        let prev = config[start];
        let mut record = RecordFile::from_internal_bytes(&[prev]);
        let [Integer(Some(value))] = fields(&mut record, None, [Integer(Some(nn[n]))])? else {
            unreachable!("an integer destination");
        };
        nn[n] = value;
        if nn[n] <= 0 || nn[n] > 7 {
            return failure("wrong main quantum number", n + 1);
        }

        let curr = config.get(start + 1).copied().unwrap_or(b' ');
        ll[n] = spdf_to_l(curr);
        if ll[n] == -1 {
            return Err(named(format!("l not found:{}", char::from(curr)), n + 1).into());
        }
        if ll[n] >= nn[n] {
            return failure("main/angular quantum number mismatch", n + 1);
        }

        el[n] = FChar::from_bytes(&[prev, capital(&[curr])[0]]);

        if start + 2 >= finish {
            return failure("no occupancy field?", n + 1);
        }
        let occup = FChar::<10>::from_bytes(&config[start + 2..finish]);
        let mut record = RecordFile::from_internal_bytes(occup.as_bytes());
        let [Real(Some(value))] = fields(&mut record, None, [Real(Some(oc[n]))])? else {
            unreachable!("a real destination");
        };
        oc[n] = value;
        if oc[n] > f64::from(2 * (2 * ll[n] + 1)) {
            return Err(named(format!("wrong occupancy:{occup}"), n + 1).into());
        }
    }
    //
    // check same labels corresponding to different spin or j value
    //
    for n in nwfc..*nwf {
        isw[n] = 1;
        jj[n] = 0.0;
        let mut toomany = false;
        for i in 0..n {
            if el[i] == el[n] {
                //
                if rel == 2 {
                    //
                    // relativistic case: j=l-1/2, j=l+1/2
                    //
                    toomany = jj[i] > 0.0 || ll[n] == 0;
                    //
                    jj[i] = f64::from(ll[i]) - 0.5;
                    jj[n] = f64::from(ll[n]) + 0.5;
                    for i in [n, i] {
                        if oc[i] > 2.0 * jj[i] + 1.0 {
                            return failure("occupation wrong", i + 1);
                        }
                    }
                } else if lsd == 1 {
                    //
                    // lsda case: spin up, spin down
                    //
                    toomany = isw[i] > 1;
                    //
                    isw[n] = 2;
                } else {
                    //
                    // lda case: this shouldn't happen
                    //
                    toomany = true;
                }
            }
        }
        //
        if toomany {
            let label = String::from_utf8_lossy(el[n].as_bytes());
            let message = format!("wavefunction {label} found too many times");
            return Err(named(message, n + 1).into());
        }
        //
    }
    //
    // pseudopotentials: N quantum number .ne. wavefunction label
    // we find the lowest N for each L and reassign N as it
    //
    if !all_elec {
        for l in 0..=3 {
            let mut n0 = 1000;
            for n in 0..*nwf {
                if ll[n] == l {
                    n0 = n0.min(nn[n]);
                }
            }
            for n in 0..*nwf {
                if ll[n] == l {
                    nn[n] = nn[n] - n0 + 1 + l;
                }
            }
        }
    }
    Ok(())
}

/// read electronic configuration from input. Syntax:
///    nwf
/// followed by nwf cards
///    label N L occ  (example: 4S 4 0 2.0) for lda
/// or
///    label N L occ spin (example: 4S 4 0 1.0 1) for lsda
/// or
///    label N L occ j (example: 4P 4 1 1.0 1.5) for full relativistic
/// See file INPUT_LD1 for full syntax
pub fn read_config(
    input: &mut impl BufRead,
    rel: i32,
    lsd: i32,
    States {
        nwf,
        el,
        nn,
        ll,
        oc,
        isw,
        jj,
    }: States<'_>,
) -> Result<()> {
    let failure = |message, code: i32| {
        Err(QeError {
            routine: "read_config",
            message,
            code,
        }
        .into())
    };
    //
    let mut values = [Integer(Some(*nwf as i32))];
    let ios = read_list(input, &mut values)?;
    if ios != 0 {
        return failure("reading nwf ", ios.abs());
    }
    let [Integer(Some(number))] = values else {
        unreachable!("an integer destination");
    };
    if number <= 0 {
        return failure("nwf is wrong", 1);
    }
    *nwf = number as usize;
    if *nwf > nwfx {
        return failure("too many wfcs", 1);
    }
    //
    //     read the occupation of the states
    //
    for n in 0..*nwf {
        let code = n as i32 + 1;
        // the spin or the total angular momentum follow the occupation
        let (last, message) = match (rel < 2, lsd == 0) {
            (true, true) => (None, "reading orbital (lda)"),
            (true, false) => (Some(Integer(Some(isw[n] as i32))), "reading orbital (lsd)"),
            (false, _) => (Some(Real(Some(jj[n]))), "reading orbital (rel)"),
        };
        let mut values = vec![
            Character {
                width: 2,
                value: Some(el[n].as_bytes().to_vec()),
            },
            Integer(Some(nn[n])),
            Integer(Some(ll[n])),
            Real(Some(oc[n])),
        ];
        values.extend(last);
        let ios = read_list(input, &mut values)?;
        if ios != 0 {
            return failure(message, ios.abs());
        }
        isw[n] = 1;
        if rel < 2 {
            jj[n] = 0.0;
        }
        for (i, value) in values.into_iter().enumerate() {
            match (i, value) {
                (0, Character { value, .. }) => {
                    el[n] = FChar::from_bytes(&value.unwrap_or_default());
                }
                (1, Integer(Some(value))) => nn[n] = value,
                (2, Integer(Some(value))) => ll[n] = value,
                (3, Real(Some(value))) => oc[n] = value,
                (4, Integer(Some(value))) => {
                    if !(1..=2).contains(&value) {
                        return failure("spin variable wrong ", code);
                    }
                    isw[n] = value as usize;
                }
                (4, Real(Some(value))) => jj[n] = value,
                _ => unreachable!("the destinations of one state"),
            }
        }
        if rel >= 2 {
            if (f64::from(ll[n]) + 0.5 - jj[n]).abs() > 1.0e-3
                && (f64::from(ll[n]) - 0.5 - jj[n]).abs() > 1.0e-3
                && jj[n].abs() > 1.0e-3
            {
                return failure("jj wrong", code);
            }
            if oc[n] > 2.0 * jj[n] + 1.0 && jj[n].abs() > 1.0e-3 {
                return failure("occupations wrong", code);
            }
        }
        //
        // Check: no two same wavefunctions
        //
        let label = *el[n].as_bytes();
        let name = String::from_utf8_lossy(&label);
        for ncheck in 0..n {
            if el[ncheck] == el[n] && isw[ncheck] == isw[n] && jj[ncheck] == jj[n] {
                let message = format!("same wavefunction {name} appears twice");
                return Err(named_error("read_config", message, code).into());
            }
        }
        //
        // More sanity checks
        //
        let mut record = RecordFile::from_bytes(&label);
        let format = Format::parse(b"(i1)")?;
        let [Integer(Some(ncheck))] = fields(&mut record, Some(&format), [Integer(None)])? else {
            return Err("read_config: the label of a state has no main quantum number".into());
        };
        if ncheck != nn[n]
            || ll[n] != spdf_to_l(label[1])
            || oc[n] > 2.0 * f64::from(2 * ll[n] + 1)
            || nn[n] < ll[n] + 1
        {
            return Err(named_error("read_config", format!("{name} wrong?"), code).into());
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::ld1inc::Ld1inc;
    use super::*;

    /// An atom with the configuration from a string, or from cards that
    /// follow nwf.
    fn read(cards: bool, text: &str, rel: i32, lsd: i32) -> Result<Ld1inc> {
        let mut ld1 = Ld1inc::default();
        let mut input = text.as_bytes();
        if cards {
            read_config(&mut input, rel, lsd, ld1.states())?;
        } else {
            el_config(input, rel, lsd, true, ld1.states())?;
        }
        Ok(ld1)
    }

    pub fn states(config: &str, rel: i32, lsd: i32) -> Result<Ld1inc> {
        read(false, config, rel, lsd)
    }

    pub fn labels<const N: usize>(names: [&str; N]) -> [FChar<2>; N] {
        names.map(FChar::from)
    }

    #[test]
    fn a_configuration_is_a_core_and_the_other_states() {
        let argon = states("[Ar] 3d10, 4s2  4p2.5", 0, 0).unwrap();
        let names = ["1S", "2S", "2P", "3S", "3P", "3D", "4S", "4P"];
        assert_eq!(argon.el[..argon.nwf], labels(names));
        assert_eq!(argon.nn[..8], [1, 2, 2, 3, 3, 3, 4, 4]);
        assert_eq!(argon.ll[..8], [0, 0, 1, 0, 1, 2, 0, 1]);
        assert_eq!(argon.oc[..8], [2.0, 2.0, 6.0, 2.0, 6.0, 10.0, 2.0, 2.5]);
        assert_eq!(argon.isw[..8], [1; 8]);
        let occupations = |config: &str| {
            let atom = states(config, 0, 0).unwrap();
            atom.oc[..atom.nwf].to_vec()
        };
        assert_eq!(occupations("  [He]"), [2.0]);
        assert_eq!(occupations("   1s2 2p-1"), [2.0, -1.0]);
        // The names of the cores have three spellings.
        assert_eq!(occupations("[RN]").iter().sum::<f64>(), 86.0);
    }

    #[test]
    fn a_repeated_state_has_another_spin_or_total_angular_momentum() {
        let spins = states("1s1 2p3 2p1", 0, 1).unwrap();
        assert_eq!(spins.isw[..spins.nwf], [1, 1, 2]);
        assert_eq!(spins.jj[..3], [0.0; 3]);
        let orbit = states("1s2 2p2 2p1.5", 2, 0).unwrap();
        assert_eq!(orbit.isw[..orbit.nwf], [1; 3]);
        assert_eq!(orbit.jj[..3], [0.0, 0.5, 1.5]);
    }

    #[test]
    fn wrong_configurations_stop_with_the_original_messages() {
        for (config, rel, lsd, message) in [
            ("  ", 0, 0, "el_config: empty string (1)"),
            ("[Li] 2s1", 0, 0, "el_config: wrong core: Li (1)"),
            ("[He] 8s1", 0, 0, "el_config: wrong main quantum number (2)"),
            ("1s2 2g1", 0, 0, "el_config: l not found:g (2)"),
            (
                "2d1",
                0,
                0,
                "el_config: main/angular quantum number mismatch (1)",
            ),
            ("1s2 2p", 0, 0, "el_config: no occupancy field? (2)"),
            ("1s2 2p7", 0, 0, "el_config: wrong occupancy:7 (2)"),
            (
                "1s1 1s1",
                0,
                0,
                "el_config: wavefunction 1S found too many times (2)",
            ),
            ("1s1 1s1", 2, 0, "el_config: occupation wrong (1)"),
            (
                "1s0 1s0",
                2,
                0,
                "el_config: wavefunction 1S found too many times (2)",
            ),
            (
                "2p1 2p1 2p1",
                0,
                1,
                "el_config: wavefunction 2P found too many times (3)",
            ),
            ("2p3 2p1", 2, 0, "el_config: occupation wrong (1)"),
        ] {
            let error = states(config, rel, lsd).err().unwrap();
            assert_eq!(error.to_string(), message, "{config}");
        }
        for config in ["s2", "1s2,"] {
            assert!(states(config, 0, 0).is_err());
        }
    }

    #[test]
    fn the_cards_name_every_state() {
        let lda = read(true, "2\n1S 1 0 2.0\n2P 2 1 3\n", 0, 0).unwrap();
        assert_eq!((lda.nwf, lda.nn[1], lda.ll[1]), (2, 2, 1));
        assert_eq!(lda.oc[..2], [2.0, 3.0]);
        assert_eq!(lda.isw[..2], [1, 1]);
        let spins = read(true, "2\n1S 1 0 1.0 2\n1S 1 0 1.0 1\n", 1, 1).unwrap();
        assert_eq!(spins.isw[..2], [2, 1]);
        let orbit = read(true, "2\n2P 2 1 2.0 0.5\n2P 2 1 1.0 1.5\n", 2, 0).unwrap();
        assert_eq!(orbit.jj[..2], [0.5, 1.5]);
        for (cards, rel, lsd, message) in [
            ("", 0, 0, "read_config: reading nwf  (1)"),
            ("0\n", 0, 0, "read_config: nwf is wrong (1)"),
            ("39\n", 0, 0, "read_config: too many wfcs (1)"),
            ("1\n", 0, 0, "read_config: reading orbital (lda) (1)"),
            (
                "1\n1S 1 x 1.0 1\n",
                0,
                1,
                "read_config: reading orbital (lsd) (5010)",
            ),
            (
                "1\n1S 1 0 1.0 3\n",
                0,
                1,
                "read_config: spin variable wrong  (1)",
            ),
            ("1\n2P 2 1 1.0 2.5\n", 2, 0, "read_config: jj wrong (1)"),
            (
                "1\n2P 2 1 3.0 0.5\n",
                2,
                0,
                "read_config: occupations wrong (1)",
            ),
            (
                "2\n1S 1 0 1.0\n1S 1 0 1.0\n",
                0,
                0,
                "read_config: same wavefunction 1S appears twice (2)",
            ),
            ("1\n2S 1 0 1.0\n", 0, 0, "read_config: 2S wrong? (1)"),
            ("1\n1P 1 1 1.0\n", 0, 0, "read_config: 1P wrong? (1)"),
        ] {
            let error = read(true, cards, rel, lsd).err().unwrap();
            assert_eq!(error.to_string(), message, "{cards}");
        }
    }
}
