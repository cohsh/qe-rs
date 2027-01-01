//! QE 7.6 PHonon/PH/epa.f90, Copyright (C) 2018 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2027-01-01.
//!
//! Serial EPA program for the complex sequential file from elphfil_epa.
//! Average over band pairs (bpair) or energy bins (egrid), or retain the
//! distribution of individual transitions (ghist). See G. Samsonidze and
//! B. Kozinsky, Adv. Energy Mater. 2018, 1800246, doi:10.1002/aenm.201800246.
//! Flat matrices have their first index fastest. Fixed arrays store columns.

#![allow(
    non_upper_case_globals,
    clippy::needless_range_loop,
    reason = "Keep the EPA parameter names and loop order"
)]

use super::geometry::{Image, Tensor, Translations, order, square_size, subscript};
use super::symmetry::{ModeSymmetry, Symmetry, symdyn_munu_new};
use crate::constants::{RY_TO_CMM1, RYTOEV, degspin, eps12};
use crate::diagnostics::stop_one;
use crate::fortran::{
    ArrayError, Complex64 as Z, FArray, FChar, extent,
    format::Format,
    formatted_write::{formatted, write_formatted},
    integer_conversion,
    list_read::ListValue::{Integer, Real},
    stream::{self, Result, filename_record, read_list},
    unformatted::Records,
    workspace,
};
use crate::precision::{complex_product, complex_real_product, complex_sum, square};
use crate::pw::{cartesian_column, geometry::cryst_to_cart, nonlocal::product};
use crate::upf::read_ps::filename_path;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};

const ngrid: usize = 2;
const epsw2: f64 = (20.0 / RY_TO_CMM1) * (20.0 / RY_TO_CMM1);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Job {
    Bpair,
    Egrid,
    Ghist,
}

fn read_grid(input: &mut impl BufRead) -> Result<(f64, f64, i32, i32, i32)> {
    let mut values = [
        Real(None),
        Real(None),
        Integer(None),
        Integer(None),
        Integer(None),
    ];
    if read_list(input, &mut values)? != 0 {
        return Err("invalid energy grid".into());
    }
    let [
        Real(Some(edge)),
        Real(Some(step)),
        Integer(Some(nbin)),
        Integer(Some(min)),
        Integer(Some(max)),
    ] = values
    else {
        return Err("undefined energy grid".into());
    };
    Ok((edge, step, nbin, min, max))
}

fn name_record(output: &mut impl Write, label: &[u8], name: &FChar<256>) -> Result<()> {
    output.write_all(label)?;
    output.write_all(name.trimmed_bytes())?;
    writeln!(output)?;
    Ok(())
}

// The internal F16.8 and I8 writes are followed by TRIM(ADJUSTL(...)).
fn s_real(value: f64) -> String {
    formatted("(f16.8)", &[], &[value]).trim().to_owned()
}

fn s_integer(value: i32) -> String {
    formatted("(i8)", &[value], &[]).trim().to_owned()
}

struct Grids {
    ijob: Job,
    nbnd: i32,
    edge: [f64; ngrid],
    step: [f64; ngrid],
    nbin: [i32; ngrid],
    bpair: [[i32; 2]; ngrid],
    egrid: Vec<[[f64; 2]; ngrid]>,
}

impl Grids {
    fn prepare(&mut self) -> Result<()> {
        let nbnd = self.nbnd;
        for [min, max] in &mut self.bpair {
            if !(1..=nbnd).contains(min) {
                *min = 1;
            }
            if !(1..=nbnd).contains(max) {
                *max = nbnd;
            }
        }
        let nbinmax = match self.ijob {
            Job::Bpair => return Ok(()),
            Job::Egrid => self.nbin[0].max(self.nbin[1]),
            Job::Ghist => 1,
        };
        if nbinmax < 1 {
            return Err("no first bin for the EPA energy grid".into());
        }
        self.egrid = workspace(extent(nbinmax), ArrayError::AllocationFailure)?;
        let (edge, step) = (self.edge, self.step);
        for ii in 0..ngrid {
            self.egrid[0][ii][ii] = edge[ii] + step[ii];
            self.egrid[0][ii][1 - ii] = (edge[0] + edge[1]) / ngrid as f64;
        }
        for jj in 2..=nbinmax {
            for ii in 0..ngrid {
                let bin = &mut self.egrid[jj as usize - 1][ii];
                bin[ii] = edge[ii] + step[ii] * f64::from(jj);
                bin[1 - ii] = edge[ii] + step[ii] * f64::from(jj - 1);
            }
        }
        for bound in self.egrid.iter_mut().flatten().flatten() {
            *bound /= RYTOEV;
        }
        Ok(())
    }

    // For bpair the outer loops already select ibnd and jbnd. For ghist
    // both energies are tested against the first bin of the same grid.
    fn pairs(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let counts = match self.ijob {
            Job::Bpair => [extent(self.nbnd), 0],
            Job::Egrid => self.nbin.map(extent),
            Job::Ghist => [1; ngrid],
        };
        counts
            .into_iter()
            .enumerate()
            .flat_map(|(ii, n)| (0..n).flat_map(move |jj| (0..n).map(move |kk| (ii, jj, kk))))
    }

    fn bands<'a>(
        &'a self,
        ii: usize,
        jj: usize,
        et: &'a [f64],
    ) -> impl Iterator<Item = usize> + 'a {
        let [min, max] = self.bpair[ii];
        let range = if self.ijob == Job::Bpair {
            jj..jj + 1
        } else {
            extent(min - 1)..extent(max)
        };
        range.filter(move |&ibnd| {
            if self.ijob == Job::Bpair {
                return true;
            }
            let [lower, upper] = self.egrid[jj][ii];
            et[ibnd] > lower && et[ibnd] <= upper
        })
    }
}

struct QPoint {
    nsymq: i32,
    irotmq: i32,
    minus_q: bool,
    rtau: Vec<Translations>,
    u: Vec<Z>,
    s: [[[i32; 3]; 3]; 48],
    invs: Image,
    irt: Vec<Image>,
    wk: Vec<f64>,
    et: Vec<f64>,
    ikks: Vec<i32>,
    ikqs: Vec<i32>,
    w2: Vec<f64>,
    r#dyn: Vec<Z>,
    el_ph_mat: Vec<Z>,
}

impl QPoint {
    fn read(
        uni: &mut Records<impl Read>,
        output: &mut impl Write,
        iq: i32,
        nat: i32,
        nbnd: usize,
        nmodes: usize,
    ) -> Result<Self> {
        let [nsymq, irotmq, _, _, nkstot, nksqtot]: [i32; 6] = uni.read()?;
        let [s1, s2, s3] = [iq, nkstot, nksqtot].map(s_integer);
        writeln!(output, "    iq = {s1} nkstot = {s2} nksqtot = {s3}")?;
        let (nkstot, nksqtot) = (usize::try_from(nkstot)?, usize::try_from(nksqtot)?);
        let size = square_size(nmodes)?;
        // The second logical (invsymq) is not in the READ list.
        let minus_q = uni.read::<i32>()? != 0;
        uni.skip(2)?; // irgq, npert
        let rtau = uni.read_record(extent(nat))?;
        uni.skip(2)?; // gi, gimq
        let u = uni.read_record(size)?;
        uni.skip(4)?; // t, tmq, name_rap_mode, num_rap_mode
        let s = uni.read()?;
        let invs = uni.read()?;
        uni.skip(5)?; // ftau, ft, sr, sname, t_rev
        let irt = uni.read_record(extent(nat))?;
        uni.skip(1)?; // xk
        let wk = uni.read_record(nkstot)?;
        let et = uni.read_record(product(nbnd, nkstot)?)?;
        uni.skip(3)?; // wg, isk, ngk
        let ikks = uni.read_record(nksqtot)?;
        let ikqs = uni.read_record(nksqtot)?;
        uni.skip(1)?; // eigqts
        let w2 = uni.read_record(nmodes)?;
        let r#dyn = uni.read_record(size)?;
        let el_ph_mat = uni.read_record(product(square_size(nbnd)?, product(nksqtot, nmodes)?)?)?;
        Ok(Self {
            nsymq,
            irotmq,
            minus_q,
            rtau,
            u,
            s,
            invs,
            irt,
            wk,
            et,
            ikks,
            ikqs,
            w2,
            r#dyn,
            el_ph_mat,
        })
    }

    // el_ph_mat(jbnd,ibnd,ik,ipert) varies slowest in the perturbation.
    // A histogram transition assigns the unweighted product directly.
    fn perturbations(&self, el_ph_sum: &mut [Z], first: usize, weight: Option<f64>) {
        let nmodes = self.w2.len();
        let stride = self.el_ph_mat.len() / nmodes;
        let element = |ipert: usize| self.el_ph_mat[first + stride * ipert];
        for jpert in 0..nmodes {
            for ipert in 0..nmodes {
                let value = complex_product(element(ipert).conj(), element(jpert));
                let entry = &mut el_ph_sum[ipert + nmodes * jpert];
                *entry = match weight {
                    Some(weight) => complex_sum(*entry, complex_real_product(value, weight)),
                    None => value,
                };
            }
        }
    }

    fn project(
        &self,
        el_ph_sum: &mut [Z],
        context: &ModeSymmetry<'_>,
        mut add: impl FnMut(usize, f64),
    ) -> Result<()> {
        symdyn_munu_new(el_ph_sum, &self.u, context)?;
        let nmodes = self.w2.len();
        for nu in 0..nmodes {
            let factor = if self.w2[nu] > epsw2 {
                square(RYTOEV) / (2.0 * self.w2[nu].sqrt())
            } else {
                0.0
            };
            // EPA sums mu then vu in compact mode order, including the
            // contraction for modes below the frequency cutoff.
            let mut gbuf = 0.0;
            for mu in 0..nmodes {
                for vu in 0..nmodes {
                    let left = complex_product(
                        self.r#dyn[mu + nmodes * nu].conj(),
                        el_ph_sum[mu + nmodes * vu],
                    );
                    gbuf += complex_product(left, self.r#dyn[vu + nmodes * nu]).re;
                }
            }
            add(nu, gbuf * factor);
        }
        Ok(())
    }
}

struct Averages {
    width: usize,
    gavg: Vec<f64>,
    gtot: Vec<f64>,
    gnum: Vec<i32>,
    wavg: Vec<f64>,
    wtot: f64,
}

impl Averages {
    fn new(grids: &Grids, nmodes: usize) -> Result<Self> {
        let (width, cells, weights, counts) = if grids.ijob == Job::Bpair {
            let nbnd = extent(grids.nbnd);
            (nbnd, square_size(nbnd)?, 1, 0)
        } else {
            let nbinmax = grids.egrid.len();
            let cells = product(square_size(nbinmax)?, ngrid)?;
            (nbinmax, cells, cells, cells)
        };
        Ok(Self {
            width,
            gavg: workspace(product(nmodes, cells)?, ArrayError::AllocationFailure)?,
            gtot: workspace(weights, ArrayError::AllocationFailure)?,
            gnum: workspace(counts, ArrayError::AllocationFailure)?,
            wavg: workspace(nmodes, ArrayError::AllocationFailure)?,
            wtot: 0.0,
        })
    }

    // The cell index addresses gtot(kk,jj,ii) and gnum(kk,jj,ii).
    // Each cell has a contiguous column gavg(:,kk,jj,ii).
    fn cell(&self, ii: usize, jj: usize, kk: usize) -> usize {
        kk + self.width * (jj + self.width * ii)
    }

    fn modes(&self, cell: usize) -> std::ops::Range<usize> {
        let nmodes = self.wavg.len();
        cell * nmodes..(cell + 1) * nmodes
    }

    fn normalize(&mut self, grids: &Grids) {
        for (ii, jj, kk) in grids.pairs() {
            let cell = self.cell(ii, jj, kk);
            let total = self.gtot[if grids.ijob == Job::Bpair { 0 } else { cell }];
            if grids.ijob == Job::Bpair || total > eps12 {
                let modes = self.modes(cell);
                for value in &mut self.gavg[modes] {
                    *value /= total;
                }
            }
        }
        for value in &mut self.wavg {
            *value = *value * RY_TO_CMM1 / self.wtot;
        }
    }

    fn report(&self, output: &mut impl Write, grids: &Grids) -> Result<()> {
        for label in ['v', 'c'] {
            write!(
                output,
                "     e{label} (eV)    e{label}' (eV)   <|g{label}|^2> (eV^2)  count{label}     weight{label}"
            )?;
        }
        writeln!(output)?;
        let fmt = Format::parse(b"(2(2f12.6,e18.8,i8,f12.6))")?;
        // The report includes the zero-initialized padding of the shorter grid.
        for jj in 0..self.width {
            for kk in 0..self.width {
                let mut row = Vec::with_capacity(5 * ngrid);
                for ii in 0..ngrid {
                    let cell = self.cell(ii, jj, kk);
                    let sum = self.gavg[self.modes(cell)]
                        .iter()
                        .fold(0.0, |sum, x| sum + x);
                    row.extend([
                        Real(Some((jj as f64 + 0.5) * grids.step[ii])),
                        Real(Some((kk as f64 + 0.5) * grids.step[ii])),
                        Real(Some(sum)),
                        Integer(Some(self.gnum[cell])),
                        Real(Some(self.gtot[cell])),
                    ]);
                }
                output.write_all(&write_formatted(&fmt, &row)?)?;
            }
        }
        Ok(())
    }

    fn write(&self, uno: &mut impl Write, grids: &Grids) -> Result<()> {
        let nmodes = self.wavg.len();
        if grids.ijob == Job::Bpair {
            writeln!(uno, "    mode       <w> (cm^-1)")?;
            writeln!(uno, "--------------------------")?;
            for nu in 0..nmodes {
                write!(
                    uno,
                    "{}",
                    formatted("(i8,e18.8)", &[nu as i32 + 1], &[self.wavg[nu]])
                )?;
            }
            writeln!(uno)?;
            writeln!(uno, "    band    band    mode    <|g|^2> (eV^2)")?;
            writeln!(uno, "------------------------------------------")?;
            for (ii, ibnd, jbnd) in grids.pairs() {
                let cell = self.cell(ii, ibnd, jbnd);
                for (nu, &value) in self.gavg[self.modes(cell)].iter().enumerate() {
                    let indices = [ibnd, jbnd, nu].map(|i| i as i32 + 1);
                    write!(uno, "{}", formatted("(3i8,e18.8)", &indices, &[value]))?;
                }
            }
        } else {
            write!(
                uno,
                "{}",
                formatted("(2i8)", &[ngrid as i32, nmodes as i32], &[])
            )?;
            let fmt = Format::parse(b"(2f14.8,i8)")?;
            for ii in 0..ngrid {
                uno.write_all(&write_formatted(
                    &fmt,
                    &[
                        Real(Some(grids.edge[ii])),
                        Real(Some(grids.step[ii])),
                        Integer(Some(grids.nbin[ii])),
                    ],
                )?)?;
            }
            let fmt = format!("({nmodes}e18.8)");
            write!(uno, "{}", formatted(&fmt, &[], &self.wavg))?;
            let fmt = format!("(3i8,{nmodes}e18.8)");
            for (ii, jj, kk) in grids.pairs() {
                let cell = self.cell(ii, jj, kk);
                let indices = [ii, jj, kk].map(|i| i as i32 + 1);
                write!(
                    uno,
                    "{}",
                    formatted(&fmt, &indices, &self.gavg[self.modes(cell)])
                )?;
            }
        }
        Ok(())
    }
}

struct Histogram {
    stepg: f64,
    nbing: i32,
    ngmax: i32,
    ghist: [Vec<[f64; 2]>; ngrid],
    gdist: [Vec<[f64; 4]>; ngrid],
}

impl Histogram {
    fn new(stepg: f64, nbing: i32, ngmax: i32) -> Result<Self> {
        let mut ghist: [Vec<[f64; 2]>; ngrid] = Default::default();
        for grid in &mut ghist {
            grid.try_reserve_exact(extent(nbing))?;
            for jj in 1..=nbing {
                grid.push([f64::from(jj - 1) * stepg, 0.0]);
            }
        }
        Ok(Self {
            stepg,
            nbing,
            ngmax,
            ghist,
            gdist: Default::default(),
        })
    }

    fn add(
        &mut self,
        ii: usize,
        edge: f64,
        initial: f64,
        final_energy: f64,
        gsum: f64,
        weight: f64,
    ) -> Result<()> {
        let jj = integer_conversion(gsum.abs() / self.stepg, true)
            .ok_or("undefined EPA histogram index")?;
        if (1..=self.nbing).contains(&jj) {
            self.ghist[ii][jj as usize - 1][1] += weight / self.stepg;
        }
        // The original increments nhist even outside the histogram range.
        // Retain just the defined prefix and stop before an out-of-bounds store.
        let nhist = self.gdist[ii].len();
        if nhist >= extent(self.ngmax) {
            return Err("EPA distribution exceeds ngmax".into());
        }
        self.gdist[ii].try_reserve(1)?;
        self.gdist[ii].push([
            initial * RYTOEV - edge,
            final_energy * RYTOEV - edge,
            gsum,
            weight,
        ]);
        Ok(())
    }

    fn write(&self, uno: &mut impl Write) -> Result<()> {
        write!(uno, "{}", formatted("(i8)", &[self.nbing], &[]))?;
        let fmt = Format::parse(b"(f14.8,2e18.8)")?;
        for jj in 0..extent(self.nbing) {
            let [x, v] = self.ghist[0][jj];
            stream::record(uno, &fmt, &[x, v, self.ghist[1][jj][1]])?;
        }
        // I8 reverts to a new record for the second grid.
        let nhist = self.gdist.each_ref().map(|grid| grid.len() as i32);
        write!(uno, "{}", formatted("(i8)", &nhist, &[]))?;
        let fmt = Format::parse(b"(2f14.8,2e18.8)")?;
        for grid in &self.gdist {
            for row in grid {
                stream::record(uno, &fmt, row)?;
            }
        }
        Ok(())
    }
}

enum Results {
    Average(Averages),
    Distribution(Histogram),
}

impl Results {
    fn accumulate(
        &mut self,
        grids: &Grids,
        point: &QPoint,
        context: &ModeSymmetry<'_>,
        el_ph_sum: &mut [Z],
        wq: f64,
        wspin: f64,
    ) -> Result<()> {
        let nbnd = extent(grids.nbnd);
        let nksqtot = point.ikks.len();
        for (ii, jj, kk) in grids.pairs() {
            if grids.ijob != Job::Ghist {
                el_ph_sum.fill(Z::default());
            }
            for ik in 0..nksqtot {
                let ikk = subscript(point.ikks[ik], point.wk.len())?;
                let weight = wq * point.wk[ikk] * wspin;
                // The bpair branch never subscripts et or uses ikq.
                let (initial, final_state) = if grids.ijob == Job::Bpair {
                    (&[][..], &[][..])
                } else {
                    let ikq = subscript(point.ikqs[ik], point.wk.len())?;
                    let energies = |k: usize| &point.et[k * nbnd..(k + 1) * nbnd];
                    (energies(ikk), energies(ikq))
                };
                for ibnd in grids.bands(ii, jj, initial) {
                    for jbnd in grids.bands(ii, kk, final_state) {
                        let first = jbnd + nbnd * (ibnd + nbnd * ik);
                        match self {
                            Self::Average(avg) => {
                                if grids.ijob == Job::Bpair {
                                    if ibnd == 0 && jbnd == 0 {
                                        avg.gtot[0] += weight;
                                    }
                                } else {
                                    let cell = avg.cell(ii, jj, kk);
                                    avg.gnum[cell] = avg.gnum[cell]
                                        .checked_add(1)
                                        .ok_or(ArrayError::SizeOverflow)?;
                                    avg.gtot[cell] += weight;
                                }
                                point.perturbations(el_ph_sum, first, Some(weight));
                            }
                            Self::Distribution(hist) => {
                                point.perturbations(el_ph_sum, first, None);
                                let mut gsum = 0.0;
                                point.project(el_ph_sum, context, |_, value| gsum += value)?;
                                hist.add(
                                    ii,
                                    grids.edge[ii],
                                    initial[ibnd],
                                    final_state[jbnd],
                                    gsum,
                                    weight,
                                )?;
                            }
                        }
                    }
                }
            }
            if let Self::Average(avg) = self {
                let modes = avg.modes(avg.cell(ii, jj, kk));
                let gavg = &mut avg.gavg[modes];
                point.project(el_ph_sum, context, |nu, value| gavg[nu] += value)?;
            }
        }
        if let Self::Average(avg) = self {
            let weight = wq;
            avg.wtot += weight;
            for (nu, &w2) in point.w2.iter().enumerate() {
                if w2 > epsw2 {
                    avg.wavg[nu] += weight * w2.sqrt();
                }
            }
        }
        Ok(())
    }
}

/// Read standard input and the phonon file, then replace the formatted
/// output file. Return the program's numeric status, including STOP 1.
pub fn epa(
    input: &mut impl BufRead,
    output: &mut impl Write,
    diagnostics: &mut impl Write,
) -> Result<u8> {
    stream::prompt(output, b"Reading standard input\n")?;
    let fin = filename_record::<256>(input)?;
    let fout = filename_record::<256>(input)?;
    let job = filename_record::<256>(input)?;
    let (edgev, stepv, nbinv, ivmin, ivmax) = read_grid(input)?;
    let (edgec, stepc, nbinc, icmin, icmax) = read_grid(input)?;
    let mut values = [Real(None), Integer(None), Integer(None)];
    if read_list(input, &mut values)? != 0 {
        return Err("invalid histogram input".into());
    }
    let [
        Real(Some(stepg)),
        Integer(Some(nbing)),
        Integer(Some(ngmax)),
    ] = values
    else {
        return Err("undefined histogram input".into());
    };

    name_record(output, b"    input file name: ", &fin)?;
    name_record(output, b"    output file name: ", &fout)?;
    name_record(output, b"    job type: ", &job)?;
    let edge = [edgev, edgec];
    let step = [stepv, stepc];
    let nbin = [nbinv, nbinc];
    let bpair = [[ivmin, ivmax], [icmin, icmax]];
    for (ii, label) in ['v', 'c'].into_iter().enumerate() {
        let [s1, s2] = [edge[ii], step[ii]].map(s_real);
        let [s3, s4, s5] = [nbin[ii], bpair[ii][0], bpair[ii][1]].map(s_integer);
        writeln!(
            output,
            "    edge{label} = {s1} eV  step{label} = {s2} eV  nbin{label} = {s3}  i{label}min = {s4}  i{label}max = {s5}"
        )?;
    }
    let s1 = s_real(stepg);
    let [s2, s3] = [nbing, ngmax].map(s_integer);
    writeln!(output, "    stepg = {s1} eV^2  nbing = {s2}  ngmax = {s3}")?;

    let ijob = match job.trimmed_bytes() {
        b"bpair" => Job::Bpair,
        b"egrid" => Job::Egrid,
        b"ghist" => Job::Ghist,
        _ => {
            writeln!(diagnostics, "Error: wrong job type")?;
            return Ok(stop_one(output, diagnostics, b"", None)?);
        }
    };

    let mut uni = Records::new(BufReader::new(File::open(filename_path(
        fin.trimmed_bytes(),
    )?)?));
    name_record(output, b"Reading file ", &fin)?;
    let [s1, s2, s3]: [FChar<32>; 3] = uni.read()?;
    for (label, text) in [
        (b"    title: ".as_slice(), s1),
        (b", date: ", s2),
        (b", time: ", s3),
    ] {
        output.write_all(label)?;
        output.write_all(text.trimmed_bytes())?;
    }
    writeln!(output)?;
    let [_, nat, _, _, _, _, _, _, nspin, nbnd, nmodes, nqs]: [i32; 12] = uni.read()?;
    let [s1, s2, s3, s4] = [nqs, nbnd, nspin, nmodes].map(s_integer);
    writeln!(
        output,
        "    nqs = {s1} nbnd = {s2} nspin = {s3} nmodes = {s4}"
    )?;
    let wspin = if nspin == 1 { 1.0 / degspin } else { 1.0 };
    let nmodes = usize::try_from(nmodes)?;
    if nat <= 0 || nmodes != order(nat)? || nbnd < 1 || nqs < 1 {
        return Err("invalid EPA dimensions".into());
    }
    let mut grids = Grids {
        ijob,
        nbnd,
        edge,
        step,
        nbin,
        bpair,
        egrid: Vec::new(),
    };
    grids.prepare()?;
    uni.skip(6)?; // meshes, symmetry flags, cell data, and three FFT grids
    let at: Tensor = uni.read()?;
    let bg: Tensor = uni.read()?;
    uni.skip(3)?; // atomic numbers, ityp, tau
    let mut x_q = FArray::from_vec(
        [3, extent(nqs)],
        [1; 2],
        uni.read_record(product(3, extent(nqs))?)?,
    )?;
    let wq = uni.read_record::<f64>(extent(nqs))?;
    uni.skip(1)?; // lgamma_iq
    cryst_to_cart(nqs, &mut x_q, &bg, 1)?;

    let mut results = match ijob {
        Job::Bpair | Job::Egrid => Results::Average(Averages::new(&grids, nmodes)?),
        Job::Ghist => Results::Distribution(Histogram::new(stepg, nbing, ngmax)?),
    };
    let mut el_ph_sum = workspace(square_size(nmodes)?, ArrayError::AllocationFailure)?;
    for iq in 1..=nqs {
        let xq = cartesian_column(&x_q, iq)?;
        let point = QPoint::read(&mut uni, output, iq, nat, extent(nbnd), nmodes)?;
        // epa skips the t_rev record. The standalone program retains the
        // initial zeros in symm_base, independently of the minus_q condition.
        let group = Symmetry {
            at: &at,
            bg: &bg,
            nsym: point.nsymq,
            s: &point.s,
            invs: &point.invs,
            t_rev: &[0; 48],
        };
        let context = ModeSymmetry {
            group: &group,
            xq,
            rtau: &point.rtau,
            irt: &point.irt,
            nat,
            nsymq: point.nsymq,
            irotmq: point.irotmq,
            minus_q: point.minus_q,
        };
        results.accumulate(
            &grids,
            &point,
            &context,
            &mut el_ph_sum,
            wq[iq as usize - 1],
            wspin,
        )?;
    }
    drop(uni);

    if let Results::Average(avg) = &mut results {
        avg.normalize(&grids);
        if ijob == Job::Egrid {
            avg.report(output, &grids)?;
        }
    }
    let mut uno = stream::open(fout.trimmed_bytes())?;
    name_record(output, b"Writing file ", &fout)?;
    match results {
        Results::Average(avg) => avg.write(&mut uno, &grids)?,
        Results::Distribution(hist) => hist.write(&mut uno)?,
    }
    uno.flush()?;
    Ok(0)
}
