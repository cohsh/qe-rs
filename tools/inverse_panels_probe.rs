//! Observe queried workspace, complete factors and unused matrix triangles.
pub mod paired_probe;
pub mod probe_values;
square_driver!(inverse, |[n, lwork, part, diag], ld, size, v, result| {
    let cols = usize::try_from(n.max(1))?;
    if v.len() != 2 * (cols + size) {
        return Err("invalid inverse input".into());
    }
    let ipiv: Vec<_> = v[..2 * cols]
        .iter()
        .step_by(2)
        .map(|&value| value as i32)
        .collect();
    let (part, diag) = (part as u8, diag as u8);
    macro_rules! run {
        ($t:ty,$get:ident,[$ti2:ident,$tri:ident],[$uu2:ident,$uum:ident],$pot:ident) => {{
            let data = <$t>::unpack(&v[2 * cols..]);
            let mut a: [Vec<_>; 6] = std::array::from_fn(|_| data.clone());
            let mut query = [<$t>::default()];
            let mut work = vec![<$t>::read::<1>(&[-11., 0.])[0]; usize::try_from(lwork)? + 1];
            let mut info = [-12; 7];
            info[0] = $get(n, &mut a[0], ld, &ipiv, &mut query, -1)?;
            info[1] = $get(n, &mut a[0], ld, &ipiv, &mut work, lwork)?;
            if a[1][0] != <$t>::default() {
                info[2] = $ti2(part, diag, n, &mut a[1], ld)?;
            }
            info[3] = $tri(part, diag, n, &mut a[2], ld)?;
            info[4] = $uu2(part, n, &mut a[3], ld)?;
            info[5] = $uum(part, n, &mut a[4], ld)?;
            info[6] = $pot(part, n, &mut a[5], ld)?;
            result.extend(info.map(f64::from));
            for x in &a {
                <$t>::append(result, x);
            }
            <$t>::append(result, &query);
            <$t>::append(result, &work);
        }};
    }
    run!(f32, SGETRI, [STRTI2, STRTRI], [SLAUU2, SLAUUM], SPOTRI);
    run!(
        Complex<f32>,
        CGETRI,
        [CTRTI2, CTRTRI],
        [CLAUU2, CLAUUM],
        CPOTRI
    );
    run!(f64, DGETRI, [DTRTI2, DTRTRI], [DLAUU2, DLAUUM], DPOTRI);
    run!(
        Complex<f64>,
        ZGETRI,
        [ZTRTI2, ZTRTRI],
        [ZLAUU2, ZLAUUM],
        ZPOTRI
    );
    Ok(())
});
