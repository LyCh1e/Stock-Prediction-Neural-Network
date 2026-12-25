//! US market session derived from the current Eastern time.

use chrono::{DateTime, Datelike, Timelike, Utc, Weekday};
use chrono_tz::America::New_York;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Session {
    PreMarket,
    Open,
    AfterHours,
    Closed,
    Weekend,
}

impl Session {
    pub fn at(now: DateTime<Utc>) -> Self {
        let et = now.with_timezone(&New_York);
        if matches!(et.weekday(), Weekday::Sat | Weekday::Sun) {
            return Self::Weekend;
        }
        match et.hour() * 60 + et.minute() {
            240..570 => Self::PreMarket,
            570..960 => Self::Open,
            960..1200 => Self::AfterHours,
            _ => Self::Closed,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PreMarket => "Pre-market",
            Self::Open => "Open",
            Self::AfterHours => "After hours",
            Self::Closed => "Closed",
            Self::Weekend => "Closed for the weekend",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(rfc3339: &str) -> Session {
        Session::at(rfc3339.parse().unwrap())
    }

    #[test]
    fn session_boundaries_in_eastern_time() {
        // Winter: ET = UTC-5
        assert_eq!(session("2026-01-06T08:59:00Z"), Session::Closed);
        assert_eq!(session("2026-01-06T09:00:00Z"), Session::PreMarket);
        assert_eq!(session("2026-01-06T14:29:59Z"), Session::PreMarket);
        assert_eq!(session("2026-01-06T14:30:00Z"), Session::Open);
        assert_eq!(session("2026-01-06T21:00:00Z"), Session::AfterHours);
        assert_eq!(session("2026-01-07T01:00:00Z"), Session::Closed);
        // Summer: ET = UTC-4
        assert_eq!(session("2026-07-07T13:30:00Z"), Session::Open);
        // Already Saturday in UTC, still Friday evening in New York
        assert_eq!(session("2026-01-10T00:30:00Z"), Session::AfterHours);
        assert_eq!(session("2026-01-10T15:00:00Z"), Session::Weekend);
    }
}
