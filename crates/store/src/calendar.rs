//! Calendar conversion at the millisecond index boundary. Logical boundaries
//! come from the caller's already resolved shared setting.
use crate::Result;
use jiff::{Timestamp, civil::Date};
use query_language::time::{DaySetting, TimeRange, label};

fn outside(problem: impl ToString) -> crate::StoreError {
    polylogue_model::Reason::OutsideCalendar {
        problem: problem.to_string(),
    }
    .into()
}

fn instant(ms: i64) -> Result<Timestamp> {
    Timestamp::from_millisecond(ms).map_err(outside)
}
/// The logical day holding an instant: the date whose boundaries
/// ([`DaySetting::day`]) contain it, as [`DaySetting::logical_day`] defines
/// it. Calendar SQL functions and daily measures call this once per row, and
/// rows read in time order fall mostly on the day just found, so each thread
/// keeps the last day's boundaries and answers an instant inside them without
/// another zone conversion.
pub fn date(day: &DaySetting, ms: i64) -> Result<Date> {
    let at = instant(ms)?;
    let cached = LAST_DAY.with_borrow(|last| {
        last.as_ref()
            .filter(|(setting, range, _)| range.contains(at) && setting == day)
            .map(|(_, _, date)| *date)
    });
    if let Some(date) = cached {
        return Ok(date);
    }
    // The same walk as `DaySetting::logical_day`, keeping the final range.
    let mut date = at.to_zoned(day.zone().clone()).date();
    loop {
        let range = day.day(date).map_err(outside)?;
        if at < range.start {
            let Ok(earlier) = date.yesterday() else {
                return day.logical_day(at).map_err(outside);
            };
            date = earlier;
        } else if !range.contains(at) {
            let Ok(later) = date.tomorrow() else {
                return day.logical_day(at).map_err(outside);
            };
            date = later;
        } else {
            LAST_DAY.set(Some((day.clone(), range, date)));
            return Ok(date);
        }
    }
}

thread_local! {
    static LAST_DAY: std::cell::RefCell<Option<(DaySetting, TimeRange, Date)>> =
        const { std::cell::RefCell::new(None) };
}
pub fn day_label(day: &DaySetting, ms: i64) -> Result<String> {
    Ok(label::day(date(day, ms)?))
}
pub fn week_label(day: &DaySetting, ms: i64) -> Result<String> {
    Ok(label::week(date(day, ms)?))
}
pub fn month_label(day: &DaySetting, ms: i64) -> Result<String> {
    Ok(label::month(date(day, ms)?))
}

pub(crate) fn weekday_label(day: &DaySetting, ms: i64) -> Result<String> {
    Ok(label::weekday(date(day, ms)?).into())
}
pub(crate) fn month_day_label(day: &DaySetting, ms: i64) -> Result<String> {
    Ok(label::month_day(date(day, ms)?))
}
pub(crate) fn hour_number(day: &DaySetting, ms: i64) -> Result<i64> {
    Ok(i64::from(instant(ms)?.to_zoned(day.zone().clone()).hour()))
}
pub(crate) fn year_number(day: &DaySetting, ms: i64) -> Result<i64> {
    Ok(i64::from(date(day, ms)?.year()))
}

#[cfg(test)]
mod tests;
