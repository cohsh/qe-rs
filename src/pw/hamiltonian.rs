//! Local, scalar Hamiltonian for serial complex k points.
//! QE 7.6 PW/src/h_psi.f90 (C) 2002-2025 and vloc_psi_acc.f90
//! (C) 2003-2024 Quantum ESPRESSO Foundation. PW/src/data_structure.f90,
//! Copyright (C) 2001-2010 Quantum ESPRESSO group. GPL-2.0-or-later.
//! Rust translation, 2026-12-30 and 2026-12-31.
//!
//! Supply a real-space potential in Ry and zero nonlocal projectors.
//! Only the collinear, single-component path with many_fft=1 is exposed.
//! No field, Hubbard, scissor, meta-GGA or exchange operator is included.

use super::fft_scalar_FFTW::storage;
use super::fft_types::{fft_type_descriptor, realspace_grid_init};
use super::fft_wave::{WaveFft, WaveMap};
use super::gk_sort::cartesian_column;
use super::klist::KlistState;
use super::recvec_subs::{ggen, ggens, visit_vectors};
use super::{FftDimensions, G2KinContext, PwKernelError, g2_kin, n_plane_waves};
use crate::cell::dot;
use crate::constants::eps8;
use crate::fortran::{ArrayError, Complex64, FArray, extent, workspace};
use crate::precision::{complex_sum, scale_parts};

/// Basis shared by all bands and k points. Constructor arguments are the
/// two lattice matrices, density and orbital cutoffs in (2π/alat)², the
/// grid and its expected number of G vectors, and the reduced k-point list.
pub struct PlaneWaveBasis {
    dfftp: fft_type_descriptor,
    fft: WaveFft,
    smooth: Option<SmoothGrid>,
    klist: KlistState,
    g: FArray<f64, 2>,
    mill: FArray<i32, 2>,
    gg: FArray<f64, 1>,
    gstart: i32,
    npwx: i32,
}

/// The grid of the orbitals and of their products when it is coarser than
/// the grid of the density. Its vectors are the first ones of the density.
struct SmoothGrid {
    dffts: fft_type_descriptor,
    fft: WaveFft,
}

/// The descriptors dfftp for the density and dffts for the orbitals, each
/// with its number of G vectors. dffts is None on one common grid.
fn data_structure(
    at: &FArray<f64, 2>,
    bg: &FArray<f64, 2>,
    gcutm: f64,
    gcutw: f64,
    klist: &KlistState,
    fft_fact: Option<&[i32; 3]>,
) -> Result<(fft_type_descriptor, Option<fft_type_descriptor>), PwKernelError> {
    let grid = |gcut: f64, cutoff: f64| -> Result<fft_type_descriptor, PwKernelError> {
        let mut dfft = fft_type_descriptor::new(FftDimensions::default(), 0);
        realspace_grid_init(&mut dfft, at, bg, gcut, fft_fact)?;
        let mut ngm = 0i32;
        visit_vectors(&dfft, false, true, bg, cutoff, |_, _, _, _, _| {
            ngm = ngm.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
            Ok(())
        })?;
        dfft.ngm = ngm;
        Ok(dfft)
    };
    let dfftp = grid(gcutm, gcutm)?;
    // doublegrid and gcutms of setup.f90.
    if gcutm <= (4. + eps8) * gcutw {
        return Ok((dfftp, None));
    }
    let gcutms = 4. * gcutw;
    let mut gkcut = 0.0_f64;
    for ik in 1..=klist.nks {
        let xk = cartesian_column(&klist.xk, ik)?;
        gkcut = gkcut.max(dot(xk, xk).sqrt());
    }
    let gkcut = (gcutw.sqrt() + gkcut).powi(2);
    let dffts = grid(gkcut * (gcutms / gkcut), gcutms)?;
    Ok((dfftp, Some(dffts)))
}

/// Order the plane waves of every k point as in hinit0 and return the
/// largest number npwx of them.
fn plane_waves(
    gcutw: f64,
    klist: &mut KlistState,
    g: &FArray<f64, 2>,
    ngm: i32,
) -> Result<i32, PwKernelError> {
    let npwx = n_plane_waves(gcutw, klist.nks, &klist.xk, g, ngm)?;
    klist.init_igk(npwx, ngm, g, gcutw)?;
    Ok(npwx)
}

impl PlaneWaveBasis {
    /// Use QE's grid sizing and count the complete G sphere before allocating.
    /// A density cutoff above four times the orbital one gives two grids.
    pub fn automatic(
        at: &FArray<f64, 2>,
        bg: &FArray<f64, 2>,
        gcutm: f64,
        gcutw: f64,
        klist: KlistState,
    ) -> Result<Self, PwKernelError> {
        Self::with_fft_factors(at, bg, gcutm, gcutw, klist, None)
    }

    pub(super) fn with_fft_factors(
        at: &FArray<f64, 2>,
        bg: &FArray<f64, 2>,
        gcutm: f64,
        gcutw: f64,
        klist: KlistState,
        fft_fact: Option<&[i32; 3]>,
    ) -> Result<Self, PwKernelError> {
        if !gcutm.is_finite() || gcutm <= 0. {
            return Err(PwKernelError::UnsupportedWaveGrid);
        }
        let (dfftp, dffts) = data_structure(at, bg, gcutm, gcutw, &klist, fft_fact)?;
        let mut basis = Self::new(at, bg, gcutm, gcutw, dfftp.dimensions, dfftp.ngm, klist)?;
        if let Some(mut dffts) = dffts {
            let (g, gg, mill) = (&basis.g, &basis.gg, &basis.mill);
            let gcutms = 4. * gcutw;
            ggens(
                &mut dffts, false, at, g, gg, mill, gcutms, &mut 0, None, None,
            )?;
            let fft = WaveFft::new(&dffts)?;
            basis.smooth = Some(SmoothGrid { dffts, fft });
        }
        Ok(basis)
    }

    /// Dimensions of the grid of the density.
    pub fn dimensions(&self) -> FftDimensions {
        self.dfftp.dimensions
    }

    /// One common grid with the given dimensions.
    pub fn new(
        at: &FArray<f64, 2>,
        bg: &FArray<f64, 2>,
        gcutm: f64,
        gcutw: f64,
        dimensions: FftDimensions,
        ngm_g: i32,
        mut klist: KlistState,
    ) -> Result<Self, PwKernelError> {
        if ngm_g < 1
            || klist.nks < 1
            || !gcutw.is_finite()
            || !gcutm.is_finite()
            || gcutw < 0.0
            || gcutw > gcutm
        {
            return Err(PwKernelError::UnsupportedWaveGrid);
        }
        let mut dfftp = fft_type_descriptor::new(dimensions, ngm_g);
        realspace_grid_init(&mut dfftp, at, bg, gcutm, None)?;
        let count = extent(ngm_g);
        let mut ngm = ngm_g;
        let mut g = FArray::uninitialized([3, count], [1, 1])?;
        let mut gg = FArray::uninitialized([count], [1])?;
        let mut mill = FArray::uninitialized([3, count], [1, 1])?;
        let mut ig_l2g = FArray::uninitialized([count], [1])?;
        let mut gstart = None;
        ggen(
            &mut dfftp,
            false,
            at,
            bg,
            gcutm,
            ngm_g,
            &mut ngm,
            &mut g,
            &mut gg,
            &mut mill,
            &mut ig_l2g,
            &mut gstart,
            None,
        )?;
        let fft = WaveFft::new(&dfftp)?;
        let npwx = plane_waves(gcutw, &mut klist, &g, ngm)?;
        Ok(Self {
            dfftp,
            fft,
            smooth: None,
            klist,
            g,
            mill,
            gg,
            gstart: gstart.ok_or(PwKernelError::Unallocated("gstart"))?,
            npwx,
        })
    }

    /// Replace the k points and their plane waves on the same FFT grids.
    pub(super) fn set_klist(
        &mut self,
        gcutw: f64,
        mut klist: KlistState,
    ) -> Result<(), PwKernelError> {
        let ngm = i32::try_from(self.gg.len()).map_err(|_| PwKernelError::IntegerOverflow)?;
        self.npwx = plane_waves(gcutw, &mut klist, &self.g, ngm)?;
        self.klist = klist;
        Ok(())
    }

    pub fn klist(&self) -> &KlistState {
        &self.klist
    }
    pub fn g(&self) -> &FArray<f64, 2> {
        &self.g
    }
    pub fn mill(&self) -> &FArray<i32, 2> {
        &self.mill
    }
    pub fn gg(&self) -> &[f64] {
        self.gg
            .as_defined_slice()
            .expect("ggen assigns all squared lengths")
    }
    pub fn gstart(&self) -> i32 {
        self.gstart
    }
    pub(crate) fn fft(&self) -> &WaveFft {
        &self.fft
    }
    pub(crate) fn nl(&self) -> &[i32] {
        grid_positions(&self.dfftp)
    }
    pub fn npwx(&self) -> i32 {
        self.npwx
    }
    /// Number of points of the grid of the density.
    pub fn nnr(&self) -> usize {
        self.fft.nnr()
    }

    /// Dimensions of the grid of the orbitals.
    pub fn smooth_dimensions(&self) -> FftDimensions {
        let smooth = self.smooth.as_ref();
        smooth.map_or(&self.dfftp, |grid| &grid.dffts).dimensions
    }

    /// Whether the orbitals have a coarser grid than the density.
    pub fn doublegrid(&self) -> bool {
        self.smooth.is_some()
    }
    /// The transform and the positions of the G vectors on the grid of the
    /// orbitals, which is the one of the density without a coarser grid.
    pub(super) fn orbital_grid(&self) -> (&WaveFft, &[i32]) {
        match &self.smooth {
            Some(SmoothGrid { dffts, fft }) => (fft, grid_positions(dffts)),
            None => (&self.fft, self.nl()),
        }
    }
    /// Number of G vectors for the products of two orbitals.
    pub fn ngms(&self) -> usize {
        self.orbital_grid().1.len()
    }
    /// Number of points of the grid of the orbitals.
    pub fn nnrs(&self) -> usize {
        self.orbital_grid().0.nnr()
    }

    /// Select a one-based k point. The kinetic term is in Ry for this cell.
    pub fn at_k(&self, ik: i32, tpiba2: f64) -> Result<LocalHamiltonian<'_>, PwKernelError> {
        let ngk = self
            .klist
            .ngk
            .as_ref()
            .ok_or(PwKernelError::Unallocated("ngk"))?;
        let igk_k = self
            .klist
            .igk_k
            .as_ref()
            .ok_or(PwKernelError::Unallocated("igk_k"))?;
        let (plan, nl) = self.orbital_grid();
        let n = *ngk.get([ik])?;
        let mut g2kin = FArray::uninitialized([extent(n)], [1])?;
        g2_kin(
            ik,
            G2KinContext {
                tpiba2,
                ecfixed: 0.,
                qcutz: 0.,
                q2sigma: 1.,
                xk: &self.klist.xk,
                ngk,
                igk_k,
                g: &self.g,
                g2kin: &mut g2kin,
            },
        )?;
        let mut positions = workspace(extent(n), ArrayError::AllocationFailure)?;
        for ig in 1..=n {
            let index = extent(*igk_k.get([ig, ik])? - 1);
            let size = nl.len();
            let position = nl.get(index);
            let position = position.ok_or(ArrayError::LinearIndexOutOfBounds { index, size })?;
            positions[extent(ig - 1)] = extent(position - 1);
        }
        Ok(LocalHamiltonian {
            wave: WaveMap { plan, positions },
            g2kin,
        })
    }
}

fn grid_positions(dfft: &fft_type_descriptor) -> &[i32] {
    dfft.nl
        .as_ref()
        .expect("ggen allocates nl")
        .as_defined_slice()
        .expect("fft_set_nl assigns all positions")
}

pub struct LocalHamiltonian<'a> {
    wave: WaveMap<'a>,
    g2kin: FArray<f64, 1>,
}

struct Bands<'a> {
    lda: usize,
    n: usize,
    psi: &'a [Complex64],
    hpsi: &'a mut [Complex64],
}

impl Bands<'_> {
    fn columns(&mut self) -> impl Iterator<Item = (&[Complex64], &mut [Complex64])> {
        self.psi
            .chunks_exact(self.lda)
            .zip(self.hpsi.chunks_exact_mut(self.lda))
    }
}

impl LocalHamiltonian<'_> {
    pub fn wave(&self) -> &WaveMap<'_> {
        &self.wave
    }
    pub fn g2kin(&self) -> &[f64] {
        self.g2kin
            .as_defined_slice()
            .expect("g2_kin assigned all active entries")
    }

    /// Apply the serial branch of h_psi to m columns, each with lda elements.
    /// The leading dimension may exceed the number of active plane waves.
    pub fn h_psi(
        &self,
        lda: usize,
        m: usize,
        psi: &[Complex64],
        vrs: &[f64],
        hpsi: &mut [Complex64],
    ) -> Result<(), PwKernelError> {
        let len = lda.checked_mul(m).ok_or(PwKernelError::IntegerOverflow)?;
        let n = self.g2kin.len();
        if lda < n || n == 0 {
            return Err(PwKernelError::UnsupportedWaveGrid);
        }
        storage(psi.len(), len)?;
        storage(hpsi.len(), len)?;
        storage(vrs.len(), self.wave.plan.nnr())?;
        self.h_psi_(Bands { lda, n, psi, hpsi }, vrs)
    }

    fn h_psi_(&self, mut bands: Bands<'_>, vrs: &[f64]) -> Result<(), PwKernelError> {
        let n = bands.n;
        let g2kin = self.g2kin();
        for (input, out) in bands.columns() {
            for i in 0..n {
                out[i] = scale_parts(input[i], g2kin[i]);
            }
            out[n..].fill(Complex64::default());
        }
        self.vloc_psi_k_acc(bands, vrs)
    }

    fn vloc_psi_k_acc(&self, mut bands: Bands<'_>, v: &[f64]) -> Result<(), PwKernelError> {
        let n = bands.n;
        let mut psi1 = workspace(n, ArrayError::AllocationFailure)?;
        let mut psic = workspace(self.wave.plan.nnr(), ArrayError::AllocationFailure)?;
        for (input, out) in bands.columns() {
            self.local_band(&input[..n], v, &mut psic, &mut psi1)?;
            for i in 0..n {
                out[i] = complex_sum(out[i], psi1[i]);
            }
        }
        Ok(())
    }

    /// Compute just the projected local term for one active band.
    pub fn local_band(
        &self,
        input: &[Complex64],
        v: &[f64],
        psic: &mut [Complex64],
        psi1: &mut [Complex64],
    ) -> Result<(), PwKernelError> {
        storage(v.len(), self.wave.plan.nnr())?;
        self.wave.wave_g2r(input, psic)?;
        for (z, &potential) in psic.iter_mut().zip(v) {
            *z = scale_parts(*z, potential);
        }
        self.wave.wave_r2g(psic, psi1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pw::fft_types::identity;
    use crate::pw::geometry::kpoint_grid;

    fn basis(dims: [i32; 3]) -> Result<PlaneWaveBasis, PwKernelError> {
        let bg = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let s = bg.map(|col| col.map(|x| x as i32));
        let klist = kpoint_grid(1, true, false, &[s], &[0], &bg, 4, 0, 0, 0, 4, 1, 1, 0)?;
        let [nr1, nr2, nr3] = dims;
        PlaneWaveBasis::new(
            &identity(),
            &identity(),
            3.5,
            1.25,
            FftDimensions { nr1, nr2, nr3 },
            27,
            klist,
        )
    }

    #[test]
    fn local_constant_shifts_diagonal_and_time_reversal_reduces_the_mesh() {
        let basis = basis([8, 4, 4]).unwrap();
        assert_eq!(basis.klist().nks, 3);
        let wk = basis.klist().wk.as_ref().unwrap();
        assert_eq!(
            [1, 2, 3].map(|ik| *wk.get([ik]).unwrap()),
            [0.25, 0.5, 0.25]
        );
        let operator = basis.at_k(2, 2.).unwrap();
        let n = operator.g2kin().len();
        let lda = n + 1;
        let psi: Vec<_> = (0..2 * lda)
            .map(|i| Complex64 {
                re: i as f64 / 8.,
                im: -0.25,
            })
            .collect();
        let mut result = psi.clone();
        operator
            .h_psi(lda, 2, &psi, &vec![0.75; basis.nnr()], &mut result)
            .unwrap();
        for (i, z) in result.iter().enumerate() {
            if i % lda == n {
                assert_eq!(*z, Complex64::default());
                continue;
            }
            let expected = scale_parts(psi[i], operator.g2kin()[i % lda] + 0.75);
            assert!((expected.re - z.re).hypot(expected.im - z.im) < 1.0e-13);
        }
    }

    #[test]
    fn a_high_density_cutoff_adds_a_coarser_grid_for_the_orbitals() {
        let one = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        let bg = one.map(|column: [i32; 3]| column.map(f64::from));
        let basis = |gcutm: f64| {
            let klist = kpoint_grid(1, true, false, &[one], &[0], &bg, 4, 0, 0, 0, 1, 1, 1, 0);
            PlaneWaveBasis::automatic(&identity(), &identity(), gcutm, 1.25, klist.unwrap())
        };
        let single = basis(5.0).unwrap();
        assert!(!single.doublegrid());
        assert_eq!((single.ngms(), single.nnrs()), (57, single.nnr()));
        let double = basis(9.5).unwrap();
        assert!(double.doublegrid());
        assert_eq!((double.ngms(), double.nnrs()), (57, single.nnr()));
        assert!(double.nnr() > double.nnrs());
        assert!(double.gg()[56] <= 5.0 && double.gg()[57] > 5.0);
        // The local potential acts on the coarser grid.
        let h = double.at_k(1, 1.).unwrap();
        let n = h.g2kin().len();
        let psi = vec![Complex64::from_real(1.); n];
        let mut out = psi.clone();
        h.h_psi(n, 1, &psi, &vec![0.5; double.nnrs()], &mut out)
            .unwrap();
        for (z, kinetic) in out.iter().zip(h.g2kin()) {
            assert!((z.re - kinetic - 0.5).abs() < 1.0e-13 && z.im.abs() < 1.0e-13);
        }
        assert!(
            h.h_psi(n, 1, &psi, &vec![0.5; double.nnr()], &mut out)
                .is_err()
        );
    }

    #[test]
    fn single_fourier_mode_moves_the_zero_wave_to_two_neighbours() {
        let basis = basis([4, 4, 4]).unwrap();
        let h = basis.at_k(1, 1.).unwrap();
        let mut psi = vec![Complex64::default(); 7];
        psi[0].re = 1.;
        let mut out = psi.clone();
        let v: Vec<_> = (0..64).map(|j| [1., 0., -1., 0.][j % 4]).collect();
        h.h_psi(7, 1, &psi, &v, &mut out).unwrap();
        assert_eq!(out.iter().filter(|c| c.re == 0.5).count(), 2);
        assert!(
            out.iter()
                .all(|z| z.im == 0. && (z.re == 0. || z.re == 0.5))
        );
        assert!(h.h_psi(6, 1, &psi, &v, &mut out).is_err());
        assert!(super::tests::basis([6, 4, 4]).is_ok());
        assert!(matches!(
            super::tests::basis([7, 4, 4]),
            Err(PwKernelError::UnsupportedWaveGrid)
        ));
    }
}
