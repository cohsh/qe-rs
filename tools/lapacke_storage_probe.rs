//! Check public LAPACKE utilities on both layouts with independent guard regions.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, compare};
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::lapacke::*;

fn main() -> probe_values::ProbeResult {
    compare::<108, 10>(
        |[layout, m, n, kl, ku, kd, incx, uplo, diag, transr], v, result| {
            let (uplo, diag, transr) = (uplo as u8, diag as u8, transr as u8);
            macro_rules! observe {
                ($t:ty,$real:ty,[$vector:ident,$gt:ident,$pt:ident,$pp:ident,$ge:ident,$gb:ident,
              $hs:ident,$pb:ident,$tb:ident,$tf:ident,$tp:ident,$tr:ident],
              [$ge_t:ident,$gb_t:ident,$hs_t:ident,$pb_t:ident,$tb_t:ident,$tf_t:ident,$tp_t:ident,$tr_t:ident]) => {{
                    let x = <$t>::read::<49>(v);
                    let d = <$real>::read::<6>(v);
                    let flags = [
                        $vector(n, &x, incx)?,
                        $gt(n, &x, &x[6..], &x[12..])?,
                        $pt(n, &d, &x[6..])?,
                        $pp(n, &x)?,
                        $ge(layout, m, n, &x, 7)?,
                        $gb(layout, m, n, kl, ku, &x, 7)?,
                        $hs(layout, n, &x, 7)?,
                        $pb(layout, uplo, n, kd, &x, 7)?,
                        $tb(layout, uplo, diag, n, kd, &x, 7)?,
                        $tf(layout, transr, uplo, diag, n, &x)?,
                        $tp(layout, uplo, diag, n, &x)?,
                        $tr(layout, uplo, diag, n, &x, 7)?,
                    ];
                    result.extend(flags.map(|v| f64::from(u8::from(v))));
                    let mut out = [[<$t>::read::<1>(&[-17., 0.])[0]; 49]; 8];
                    $ge_t(layout, m, n, &x, 7, &mut out[0], 8)?;
                    $gb_t(layout, m, n, kl, ku, &x, 7, &mut out[1], 8)?;
                    $hs_t(layout, n, &x, 7, &mut out[2], 8)?;
                    $pb_t(layout, uplo, n, kd, &x, 7, &mut out[3], 8)?;
                    $tb_t(layout, uplo, diag, n, kd, &x, 7, &mut out[4], 8)?;
                    $tf_t(layout, transr, uplo, diag, n, &x, &mut out[5])?;
                    $tp_t(layout, uplo, diag, n, &x, &mut out[6])?;
                    $tr_t(layout, uplo, diag, n, &x, 7, &mut out[7], 8)?;
                    for values in out {
                        <$t>::append(result, &values);
                    }
                }};
            }
            observe!(
                f32,
                f32,
                [
                    LAPACKE_s_nancheck,
                    LAPACKE_sgt_nancheck,
                    LAPACKE_spt_nancheck,
                    LAPACKE_spp_nancheck,
                    LAPACKE_sge_nancheck,
                    LAPACKE_sgb_nancheck,
                    LAPACKE_shs_nancheck,
                    LAPACKE_spb_nancheck,
                    LAPACKE_stb_nancheck,
                    LAPACKE_stf_nancheck,
                    LAPACKE_stp_nancheck,
                    LAPACKE_str_nancheck
                ],
                [
                    LAPACKE_sge_trans,
                    LAPACKE_sgb_trans,
                    LAPACKE_shs_trans,
                    LAPACKE_spb_trans,
                    LAPACKE_stb_trans,
                    LAPACKE_stf_trans,
                    LAPACKE_stp_trans,
                    LAPACKE_str_trans
                ]
            );
            observe!(
                Complex32,
                f32,
                [
                    LAPACKE_c_nancheck,
                    LAPACKE_cgt_nancheck,
                    LAPACKE_cpt_nancheck,
                    LAPACKE_cpp_nancheck,
                    LAPACKE_cge_nancheck,
                    LAPACKE_cgb_nancheck,
                    LAPACKE_chs_nancheck,
                    LAPACKE_cpb_nancheck,
                    LAPACKE_ctb_nancheck,
                    LAPACKE_ctf_nancheck,
                    LAPACKE_ctp_nancheck,
                    LAPACKE_ctr_nancheck
                ],
                [
                    LAPACKE_cge_trans,
                    LAPACKE_cgb_trans,
                    LAPACKE_chs_trans,
                    LAPACKE_cpb_trans,
                    LAPACKE_ctb_trans,
                    LAPACKE_ctf_trans,
                    LAPACKE_ctp_trans,
                    LAPACKE_ctr_trans
                ]
            );
            observe!(
                f64,
                f64,
                [
                    LAPACKE_d_nancheck,
                    LAPACKE_dgt_nancheck,
                    LAPACKE_dpt_nancheck,
                    LAPACKE_dpp_nancheck,
                    LAPACKE_dge_nancheck,
                    LAPACKE_dgb_nancheck,
                    LAPACKE_dhs_nancheck,
                    LAPACKE_dpb_nancheck,
                    LAPACKE_dtb_nancheck,
                    LAPACKE_dtf_nancheck,
                    LAPACKE_dtp_nancheck,
                    LAPACKE_dtr_nancheck
                ],
                [
                    LAPACKE_dge_trans,
                    LAPACKE_dgb_trans,
                    LAPACKE_dhs_trans,
                    LAPACKE_dpb_trans,
                    LAPACKE_dtb_trans,
                    LAPACKE_dtf_trans,
                    LAPACKE_dtp_trans,
                    LAPACKE_dtr_trans
                ]
            );
            observe!(
                Complex64,
                f64,
                [
                    LAPACKE_z_nancheck,
                    LAPACKE_zgt_nancheck,
                    LAPACKE_zpt_nancheck,
                    LAPACKE_zpp_nancheck,
                    LAPACKE_zge_nancheck,
                    LAPACKE_zgb_nancheck,
                    LAPACKE_zhs_nancheck,
                    LAPACKE_zpb_nancheck,
                    LAPACKE_ztb_nancheck,
                    LAPACKE_ztf_nancheck,
                    LAPACKE_ztp_nancheck,
                    LAPACKE_ztr_nancheck
                ],
                [
                    LAPACKE_zge_trans,
                    LAPACKE_zgb_trans,
                    LAPACKE_zhs_trans,
                    LAPACKE_zpb_trans,
                    LAPACKE_ztb_trans,
                    LAPACKE_ztf_trans,
                    LAPACKE_ztp_trans,
                    LAPACKE_ztr_trans
                ]
            );
            Ok(())
        },
    )
}
