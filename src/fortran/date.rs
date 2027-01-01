use std::time::{SystemTime, SystemTimeError, UNIX_EPOCH};

/// DATE of the intrinsic DATE_AND_TIME, the current day as yyyymmdd. The
/// standard library does not know the local time: the day is that of UTC.
pub(crate) fn date_and_time() -> Result<String, SystemTimeError> {
    let seconds = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    Ok(date(seconds / (24 * 60 * 60)))
}

/// The day that is `days` days after 1 January 1970.
fn date(mut days: u64) -> String {
    let (mut year, mut length) = (1970, 365);
    while days >= length {
        days -= length;
        year += 1;
        let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
        length = 365 + u64::from(leap);
    }
    let february = length - 337;
    let mut month = 1;
    for length in [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30] {
        if days < length {
            break;
        }
        days -= length;
        month += 1;
    }
    format!("{year:04}{month:02}{:02}", days + 1)
}

#[cfg(test)]
mod tests {
    use super::date;

    #[test]
    fn days_are_counted_with_the_leap_years() {
        assert_eq!(date(0), "19700101");
        assert_eq!(date(364), "19701231");
        assert_eq!(date(11_016), "20000229");
        assert_eq!(date(11_017), "20000301");
        assert_eq!(date(20_818), "20261231");
    }
}
