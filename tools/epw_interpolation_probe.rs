//! Call the EPW CPU interpolation kernels on the same column-major storage
//! as the independent Fortran process, including the entire paired k mesh.
pub mod probe_values;
use probe_values::{
    complex_pairs, complex_words, fields, integer_fields, parse_values, word_record,
};
use qe_rs::epw::interpolation::*;
use qe_rs::fortran::{ArrayError, Complex64, FArray};

fn tensor<const N: usize>(
    shape: [usize; N],
    values: &[Complex64],
) -> Result<FArray<Complex64, N>, ArrayError> {
    FArray::from_vec(shape, [1; N], values.to_vec())
}

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<450>(line).ok_or("expected 450 EPW interpolation words")?)?;
        let nkf = integer_fields(&v[..3])?;
        let nqf = integer_fields(&v[3..6])?;
        let [ik, iq] = integer_fields(&v[6..8])?;
        let mut fold = v[8..11].try_into()?;
        let [use_ws, use_momentum, eig_read, lpolar] =
            integer_fields::<4>(&v[11..15])?.map(|x| x != 0);
        let [irg_start, irn_start, irn_stop] = integer_fields(&v[15..18])?;
        let range = WignerRange {
            irg_start,
            irn_start,
            irn_stop,
        };
        let correction = LongRange {
            long: Some(!lpolar),
            lpolar,
            qrpl: false,
        };
        let energies = eig_read.then_some((&v[18..20], &v[20..22]));
        let etf_all = FArray::from_vec([3, 4], [1; 2], v[22..34].to_vec())?;
        let ndegen = FArray::from_vec([2; 3], [1; 3], integer_fields::<8>(&v[34..42])?.to_vec())?;
        let data = complex_pairs::<f64>(&v[42..330]);
        let u = tensor([6, 6], &complex_pairs(&v[330..402]))?;
        let cuf = tensor([2, 2, 4], &complex_pairs(&v[402..434]))?;
        let cfac = tensor([2, 4], &complex_pairs(&v[434..450]))?;
        let xxk = xkf_otf(ik, nkf)?;
        let xxq = xqf_otf(iq, nqf)?;
        backtoBZ(&mut fold, nkf)?;
        let plus = kpmq_map(xxk, xxq, 1, nkf)?;
        let minus = kpmq_map(xxk, xxq, -1, nkf)?;
        let mut ave = tensor([2; 3], &data[..8])?;
        let mut aver = FArray::from_vec([2; 3], [1; 3], ave.data().iter().map(|z| z.re).collect())?;
        degenerate_average_real(&mut aver, &etf_all, 2)?;
        degenerate_average_cmplx(&mut ave, &etf_all, 2)?;
        let crrw = tensor([3, 2, 2, 2], &data[..24])?;
        let cdmew = tensor(crrw.shape(), &data[24..48])?;
        let cpmew = tensor(crrw.shape(), &data[48..72])?;
        let epmatw = tensor([2, 2, 2, 6], &data[..48])?;
        let uk = tensor([2, 2], &cuf.data()[..4])?;
        let uq = tensor([2, 2], &cuf.data()[4..8])?;
        let phase = tensor([2], &cfac.data()[..2])?;
        let rrf = rrwan2bloch(&crrw, &phase)?;
        let rrfb = rrwan2bloch_batch(&crrw, &cfac)?;
        let dmef = dmewan2bloch(&cdmew, &cpmew, &uk, &phase, Some(use_momentum), energies)?;
        let epmatf = ephwan2bloch(&epmatw, &uk, &uq, &phase, correction)?;
        let batch = ephwan2bloch_batch(&epmatw, &cuf, &cfac, correction)?;
        let mem = ephwan2bloch_mem(
            &tensor([2; 3], &data[..8])?,
            &uk,
            &uq,
            &tensor([2; 3], cfac.data())?,
            use_ws,
        )?;
        let dw = dwwan2blochp(&tensor([2, 2, 3, 6], &data[..72])?, &u)?;
        let sth = sthwan2blochp(&tensor([2, 2, 6, 6], &data)?, &u)?;
        let dg = dgwan2blochp(&tensor([2, 2, 6], &data[..24])?, &u)?;
        let mut weights = tensor([2, 2, 2, 2, 6], &data[..96])?;
        let mut epweights = tensor([2, 2, 2, 6, 2], &data[48..144])?;
        wigner_divide_ndegen(&mut weights, &ndegen, use_ws)?;
        wigner_divide_ndegen_epmat(&mut epweights, &ndegen, use_ws, range)?;
        let mut out = Vec::with_capacity(955);
        out.extend(xxk);
        out.extend(xxq);
        out.extend(fold);
        out.extend([f64::from(plus), f64::from(minus)]);
        out.extend_from_slice(aver.as_defined_slice()?);
        // Mixed array ranks share the same column-major word stream.
        macro_rules! append_arrays {
            ($($array:ident),+) => {
                $(out.extend(complex_words($array.as_defined_slice()?));)+
            }
        }
        append_arrays!(
            ave, rrf, rrfb, dmef, epmatf, batch, mem, dw, sth, dg, weights, epweights
        );
        word_record(output, out)?;
        Ok(())
    })
}
