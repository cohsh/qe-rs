//! Validation-only caller of the Rust PW initialization path. No reference
//! program, expected result or substitute numerical implementation is linked.

use qe_rs::fortran::{FArray, FPointer};
use qe_rs::pw::fft_types::fft_type_descriptor;
use qe_rs::pw::klist::KlistState;
use qe_rs::pw::recvec_subs::{ggen, ggens};
use qe_rs::pw::wavefunctions::Wavefunctions;
use qe_rs::pw::{
    AllocateWfcKContext, FftDimensions, G2KinContext, PreInitContext, SetCutoffContext,
    allocate_wfc_k, g2_kin, pre_init, set_cutoff,
};
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_ncpp::ReadNcpp;
use qe_rs::upf::uspp_param::{UsppParam, init_uspp_dims};
use std::collections::BTreeSet;
use std::io::{self, Read, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn finite(word: &str) -> Result<f64> {
    let value: f64 = word.parse()?;
    if !value.is_finite() {
        return Err("expected a finite decimal real".into());
    }
    Ok(value)
}

fn coordinates<'a>(words: impl Iterator<Item = &'a str>, count: i32) -> Result<FArray<f64, 2>> {
    let columns = usize::try_from(count)?;
    let data = words.map(finite).collect::<Result<Vec<_>>>()?;
    Ok(FArray::from_vec([3, columns], [1, 1], data)?)
}

fn vector_record(
    out: &mut impl Write,
    dfft: &fft_type_descriptor,
    g: &FArray<f64, 2>,
    gg: &FArray<f64, 1>,
    ng: i32,
) -> Result<()> {
    let nl = dfft.nl.as_ref().ok_or("nl not allocated")?.get([ng])?;
    let nlm = if dfft.lgamma {
        *dfft.nlm.as_ref().ok_or("nlm not allocated")?.get([ng])?
    } else {
        0
    };
    write!(out, " {nl} {nlm}")?;
    for axis in 1..=3 {
        write!(out, " {:016X}", g.get([axis, ng])?.to_bits())?;
    }
    writeln!(out, " {:016X}", gg.get([ng])?.to_bits())?;
    Ok(())
}

fn generate_grid(out: &mut impl Write, record: &str, ngm_g: i32) -> Result<FArray<f64, 2>> {
    use qe_rs::pw::fft_types::realspace_grid_init;
    use qe_rs::pw::gvecs::Gvecs;
    use qe_rs::pw::gvect::Gvect;

    let mut fields = record.split_ascii_whitespace();
    let mut integers = [0_i32; 9];
    for field in &mut integers {
        *field = fields.next().ok_or("missing grid integer")?.parse()?;
    }
    let [nr1, nr2, nr3, nr1x, nr2x, nr3x, gamma, local_sort, ngms] = integers;
    let flag = |v| match v {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err("grid flag must be 0 or 1"),
    };
    let gamma = flag(gamma)?;
    let local_sort = flag(local_sort)?;
    let gcutm = finite(fields.next().ok_or("missing gcutm")?)?;
    let gcutms = finite(fields.next().ok_or("missing gcutms")?)?;
    let at = coordinates(fields.by_ref().take(9), 3)?;
    let bg = coordinates(fields, 3)?;
    let mut dfftp = fft_type_descriptor::new(FftDimensions { nr1, nr2, nr3 }, ngm_g);
    if nr1 == 0 {
        realspace_grid_init(&mut dfftp, &at, &bg, gcutm, Some(&[2, 2, 2]))?;
    } else {
        dfftp.nr1x = nr1x;
        dfftp.nr2x = nr2x;
        dfftp.nr3x = nr3x;
    }
    let mut dffts = fft_type_descriptor {
        nr1x: dfftp.nr1x,
        nr2x: dfftp.nr2x,
        nr3x: dfftp.nr3x,
        ..fft_type_descriptor::new(dfftp.dimensions, ngms)
    };
    for desc in [&mut dfftp, &mut dffts] {
        desc.lgamma = gamma;
        let plane = usize::try_from(
            desc.nr1x
                .checked_mul(desc.nr2x)
                .ok_or("grid plane overflow")?,
        )?;
        let mut isind = FArray::uninitialized([plane], [1])?;
        isind.fill(1);
        desc.isind = Some(isind);
    }
    let mut gvect = Gvect::default();
    gvect.gvect_init(ngm_g, 0)?;
    gvect.gcutm = gcutm;
    let mut gvecs = Gvecs::default();
    gvecs.gvecs_init(ngms, 0);
    gvecs.gcutms = gcutms;
    let mut gs = FPointer::default();
    let mut ggs = FPointer::default();
    {
        let mut gg = gvect.gg.as_ref().ok_or("gg not allocated")?.borrow_mut()?;
        let g = gvect.g.as_mut().ok_or("g not allocated")?;
        let mill = gvect.mill.as_mut().ok_or("mill not allocated")?;
        ggen(
            &mut dfftp,
            gamma,
            &at,
            &bg,
            gvect.gcutm,
            gvect.ngm_g,
            &mut gvect.ngm,
            g,
            &mut gg,
            mill,
            gvect.ig_l2g.as_mut().ok_or("ig_l2g not allocated")?,
            &mut gvect.gstart,
            Some(local_sort),
        )?;
        ggens(
            &mut dffts,
            gamma,
            &at,
            g,
            &gg,
            mill,
            gvecs.gcutms,
            &mut gvecs.ngms,
            Some(&mut gs),
            Some(&mut ggs),
        )?;
    }
    gvect.gshells(local_sort)?;
    writeln!(
        out,
        "G {} {} {}",
        gvect.ngm,
        gvect.gstart.ok_or("undefined gstart")?,
        gvecs.ngms
    )?;
    writeln!(
        out,
        "F {} {} {} {} {} {}",
        dfftp.nr1, dfftp.nr2, dfftp.nr3, dfftp.nr1x, dfftp.nr2x, dfftp.nr3x
    )?;
    write!(out, "H {}", gvect.ngl)?;
    for index in gvect
        .igtongl()
        .ok_or("igtongl not allocated")?
        .as_defined_slice()?
    {
        write!(out, " {index}")?;
    }
    writeln!(out)?;
    write!(out, "L")?;
    for shell in 1..=gvect.ngl {
        write!(out, " {:016X}", gvect.gl().get([shell])?.to_bits())?;
    }
    writeln!(out)?;
    let g = gvect.g.take().ok_or("g not allocated")?;
    let gg = gvect.gg.as_ref().ok_or("gg not allocated")?.borrow()?;
    let mill = gvect.mill.as_ref().ok_or("mill not allocated")?;
    let ig_l2g = gvect.ig_l2g.as_ref().ok_or("ig_l2g not allocated")?;
    for ng in 1..=gvect.ngm {
        write!(out, "V {}", ig_l2g.get([ng])?)?;
        for axis in 1..=3 {
            write!(out, " {}", mill.get([axis, ng])?)?;
        }
        vector_record(out, &dfftp, &g, &gg, ng)?;
    }
    let gs = gs.borrow()?;
    let ggs = ggs.borrow()?;
    for ng in 1..=gvecs.ngms {
        write!(out, "S")?;
        vector_record(out, &dffts, &gs, &ggs, ng)?;
    }
    Ok(g)
}

fn species(mode: i32, silicon: &Path) -> Result<(UsppParam, FArray<i32, 1>)> {
    let (upf, ityp) = match mode {
        0 => {
            let mut si = pseudo_upf::default();
            let mut reader = ReadNcpp::from_bytes(&std::fs::read(silicon)?);
            if reader.read_ncpp(&mut si)? != 0 {
                return Err("Si.bhs reader failed".into());
            }
            (vec![si], vec![1, 1])
        }
        1 => {
            let mut records = Vec::new();
            for (tcoulombp, tvanp, nwfc, nbeta, lll) in [
                (false, false, 3, 2, Some(vec![0, 1])),
                (false, true, 2, 2, Some(vec![1, 2])),
                (true, false, 9, 7, None),
            ] {
                records.push(pseudo_upf {
                    tcoulombp: Some(tcoulombp),
                    tvanp: Some(tvanp),
                    nwfc: Some(nwfc),
                    nbeta: Some(nbeta),
                    lll: lll
                        .map(|v| FArray::from_vec([v.len()], [1], v))
                        .transpose()?,
                    ..pseudo_upf::default()
                });
            }
            (records, vec![2, 3, 1, 2])
        }
        2 => (Vec::new(), Vec::new()),
        _ => return Err("unknown species mode".into()),
    };
    let state = UsppParam {
        nsp: i32::try_from(upf.len())?,
        upf: Some(FArray::from_vec([upf.len()], [1], upf)?),
        ..UsppParam::default()
    };
    Ok((state, FArray::from_vec([ityp.len()], [1], ityp)?))
}

fn dimensions(out: &mut impl Write, state: &UsppParam) -> Result<()> {
    for field in [
        state.nhm,
        state.nbetam,
        state.nwfcm,
        state.lmaxkb,
        state.lmaxq,
    ] {
        write!(out, " {}", field.ok_or("undefined projector dimension")?)?;
    }
    // On the second call include the entire retained allocation, not just nsp.
    for nh in state
        .nh
        .as_ref()
        .ok_or("nh not allocated")?
        .as_defined_slice()?
    {
        write!(out, " {nh}")?;
    }
    writeln!(out)?;
    Ok(())
}

fn cutoff(out: &mut impl Write, mode: i32) -> Result<()> {
    let (mut ecutwfc_in, mut ecutrho_in, ecutwfc_pp, ecutrho_pp, nr1, nr2, nr3, nr1s, nr2s, nr3s) =
        match mode {
            0 => (12.0, 0.0, 8.0, 64.0, 16, 18, 20, 0, 0, 0),
            1 => (0.0, 0.0, 8.0, 48.0, 24, 26, 28, 10, 12, 14),
            2 => (0.0, 0.0, 9.0, 0.0, 12, 14, 0, 0, 0, 0),
            _ => return Err("unknown cutoff mode".into()),
        };
    let mut context = SetCutoffContext::default();
    let message = set_cutoff(
        &mut ecutwfc_in,
        &mut ecutrho_in,
        ecutwfc_pp,
        ecutrho_pp,
        nr1,
        nr2,
        nr3,
        nr1s,
        nr2s,
        nr3s,
        &mut context,
    )
    .map_err(|error| format!("set_cutoff failed: {error:?}"))?;
    if message.is_some() {
        return Err("unexpected cutoff warning".into());
    }
    assert_eq!(ecutwfc_in.to_bits(), context.ecutwfc.to_bits());
    assert_eq!(ecutrho_in.to_bits(), context.ecutrho.to_bits());
    let SetCutoffContext {
        dual, dfftp, dffts, ..
    } = context;
    writeln!(
        out,
        "C {:016X} {:016X} {:016X} {} {} {} {} {} {}",
        ecutwfc_in.to_bits(),
        ecutrho_in.to_bits(),
        dual.to_bits(),
        dfftp.nr1,
        dfftp.nr2,
        dfftp.nr3,
        dffts.nr1,
        dffts.nr2,
        dffts.nr3
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let silicon = args.next().ok_or("expected Si.bhs path")?;
    if args.next().is_some() {
        return Err("expected only the Si.bhs path".into());
    }
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    if input.is_empty() || !input.is_ascii() {
        return Err("expected nonempty ASCII input".into());
    }
    let mut lines = input.lines();
    let mut ids = BTreeSet::new();
    let mut out = io::BufWriter::new(io::stdout().lock());
    while let Some(header) = lines.next() {
        let mut fields: Vec<_> = header.split_ascii_whitespace().collect();
        let grid = fields.len() == 12 && fields.last() == Some(&"grid");
        if grid {
            fields.pop();
        }
        let [
            id,
            mode,
            nks,
            ngm,
            npol,
            nbnd,
            gcutw,
            tpiba2,
            ecfixed,
            qcutz,
            q2sigma,
        ]: [&str; 11] = fields.try_into().map_err(|_| "expected 11 header fields")?;
        let id = id.parse::<i32>()?;
        if id <= 0 || !ids.insert(id) {
            return Err("expected a distinct positive case id".into());
        }
        let mode = mode.parse()?;
        let nks = nks.parse()?;
        let ngm = ngm.parse()?;
        let npol = npol.parse()?;
        let nbnd = nbnd.parse()?;
        let gcutw = finite(gcutw)?;
        let tpiba2 = finite(tpiba2)?;
        let ecfixed = finite(ecfixed)?;
        let qcutz = finite(qcutz)?;
        let q2sigma = finite(q2sigma)?;
        let xk = coordinates(
            lines.next().ok_or("missing xk")?.split_ascii_whitespace(),
            nks,
        )?;
        let mut klist = KlistState::new(nks, xk);
        let record = lines.next().ok_or("missing G list or grid")?;
        let g = if grid {
            generate_grid(&mut out, record, ngm)?
        } else {
            coordinates(record.split_ascii_whitespace(), ngm)?
        };
        cutoff(&mut out, mode)?;
        let (mut uspp_param, ityp) = species(mode, Path::new(&silicon))?;
        let (mut nkb, mut nkbus) = (-1, -1);
        pre_init(PreInitContext {
            nat: i32::try_from(ityp.len())?,
            ityp: &ityp,
            uspp_param: &mut uspp_param,
            nkb: &mut nkb,
            nkbus: &mut nkbus,
        })?;
        write!(out, "D {id} {nkb} {nkbus}")?;
        dimensions(&mut out, &uspp_param)?;

        let mut wavefunctions = Wavefunctions::default();
        let (mut npwx, mut vkb, mut g2kin) = (-1, None, None);
        allocate_wfc_k(AllocateWfcKContext {
            npwx: &mut npwx,
            g2kin: &mut g2kin,
            nbnd,
            vkb: &mut vkb,
            nkb,
            gcutw,
            ngm,
            g: &g,
            klist: &mut klist,
            npol,
            wavefunctions: &mut wavefunctions,
        })?;
        let [er, ec] = wavefunctions
            .evc
            .as_ref()
            .ok_or("evc not allocated")?
            .shape();
        let [vr, vc] = vkb.ok_or("vkb not allocated")?.shape();
        let mut g2kin = g2kin.ok_or("g2kin not allocated")?;
        writeln!(out, "W {npwx} {er} {ec} {vr} {vc} {}", g2kin.len())?;
        let ngk = klist.ngk.as_ref().ok_or("ngk not allocated")?;
        let igk_k = klist.igk_k.as_ref().ok_or("igk_k not allocated")?;
        for ik in 1..=nks {
            let npw = *ngk.get([ik])?;
            write!(out, "K {ik} {npw}")?;
            for i in 1..=npwx {
                write!(out, " {}", igk_k.get([i, ik])?)?;
            }
            writeln!(out)?;
            g2_kin(
                ik,
                G2KinContext {
                    tpiba2,
                    ecfixed,
                    qcutz,
                    q2sigma,
                    xk: &klist.xk,
                    ngk,
                    igk_k,
                    g: &g,
                    g2kin: &mut g2kin,
                },
            )?;
            write!(out, "E")?;
            for i in 1..=npw {
                write!(out, " {:016X}", g2kin.get([i])?.to_bits())?;
            }
            writeln!(out)?;
        }
        klist.deallocate_igk();
        wavefunctions.deallocate_wfc();
        writeln!(
            out,
            "Z {} {} {}",
            i32::from(wavefunctions.evc.is_some()),
            i32::from(klist.ngk.is_some()),
            i32::from(klist.igk_k.is_some())
        )?;
        if mode == 1 {
            uspp_param.nsp = 1;
            init_uspp_dims(&mut uspp_param)?;
            write!(out, "R")?;
            dimensions(&mut out, &uspp_param)?;
        }
    }
    out.flush()?;
    Ok(())
}
