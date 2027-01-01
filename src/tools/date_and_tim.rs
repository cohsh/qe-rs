//! Date output of QE 7.6 Modules/date_and_tim.f90.
//! Copyright (C) 2001 PWSCF group. GPL-2.0-or-later. Rust translation, 2027-01-01.

/// The atomic UPF writer uses only cdate. The shared intrinsic uses UTC.
pub fn date_and_tim() -> Result<String, std::time::SystemTimeError> {
    Ok(cdate(&crate::fortran::date_and_time()?))
}

fn cdate(date_time: &str) -> String {
    let months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let month: usize = date_time[4..6].parse().expect("DATE_AND_TIME month");
    let day = date_time[6..].trim_start_matches('0');
    format!("{day:>2}{}{}", months[month - 1], &date_time[..4])
}

#[cfg(test)]
mod tests {
    #[test]
    fn dates_use_the_i2_a3_i4_layout() {
        assert_eq!(super::cdate("20270101"), " 1Jan2027");
        assert_eq!(super::cdate("20000229"), "29Feb2000");
        assert_eq!(super::cdate("20261231"), "31Dec2026");
    }
}
