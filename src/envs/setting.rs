use std::fmt;

/// A setting that an environment cannot use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingError {
    pub setting: &'static str,
    pub rule: &'static str,
}

impl fmt::Display for SettingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} must be {}", self.setting, self.rule)
    }
}

impl std::error::Error for SettingError {}

/// Returns a [`SettingError`] naming `setting` and `rule` unless `valid` is true.
pub(super) fn check(
    valid: bool,
    setting: &'static str,
    rule: &'static str,
) -> Result<(), SettingError> {
    if valid {
        Ok(())
    } else {
        Err(SettingError { setting, rule })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_setting_error_display() {
        let err = SettingError {
            setting: "ball_size",
            rule: "above 0 and below 0.5",
        };
        assert_eq!(err.to_string(), "ball_size must be above 0 and below 0.5");
    }

    #[test]
    fn test_check_returns_ok_or_error() {
        assert_eq!(check(true, "max_steps", "at least 1"), Ok(()));
        assert_eq!(
            check(false, "max_steps", "at least 1"),
            Err(SettingError {
                setting: "max_steps",
                rule: "at least 1",
            })
        );
    }
}
