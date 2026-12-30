//! Sequential density record compatibility for the serial scalar solver.
use qe_rs::pw::{
    electrons::Result, read_cards_module::read_cards, read_namelists_module::split_input,
};
use std::path::Path;

#[test]
fn full_complex_density_preserves_components_and_rejects_damaged_records() -> Result<()> {
    let (params, cards) = split_input(include_str!("pw/ar.in"))?;
    let ions = read_cards(&cards, &params, Path::new("tests/fixtures/upf"))?;
    let density = ions.potinit()?;
    let mut data = Vec::new();
    ions.write_rhog(&mut data, &density)?;
    let recovered = ions.read_rhog(&mut &data[..])?;
    assert_eq!(recovered.of_g, density.of_g);
    assert_eq!(recovered.of_r, density.of_r);
    for i in [0, 4, 12, 16, 31, 104, data.len() - 1] {
        let mut changed = data.clone();
        changed[i] ^= 0x40;
        assert!(ions.read_rhog(&mut &changed[..]).is_err(), "byte {i}");
    }
    for end in [1, 19, 20, 99, data.len() - 2] {
        assert!(ions.read_rhog(&mut &data[..end]).is_err());
    }
    data.push(0);
    assert!(ions.read_rhog(&mut &data[..]).is_err());
    Ok(())
}
