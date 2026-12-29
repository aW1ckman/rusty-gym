use std::fmt;

/// Plain-data value of an environment setting.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Value {
    None,
    Flag(bool),
    Whole(i64),
    Real(f32),
    Text(String),
    List(Vec<Value>),
}

impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Value::Flag(value)
    }
}

impl From<i64> for Value {
    fn from(value: i64) -> Self {
        Value::Whole(value)
    }
}

impl From<i32> for Value {
    fn from(value: i32) -> Self {
        Value::Whole(i64::from(value))
    }
}

impl From<u32> for Value {
    fn from(value: u32) -> Self {
        Value::Whole(i64::from(value))
    }
}

impl From<f32> for Value {
    fn from(value: f32) -> Self {
        Value::Real(value)
    }
}

impl From<&str> for Value {
    fn from(value: &str) -> Self {
        Value::Text(value.to_string())
    }
}

impl From<String> for Value {
    fn from(value: String) -> Self {
        Value::Text(value)
    }
}

impl From<Vec<Value>> for Value {
    fn from(value: Vec<Value>) -> Self {
        Value::List(value)
    }
}

impl<A: Into<Value>, B: Into<Value>> From<(A, B)> for Value {
    fn from((first, second): (A, B)) -> Self {
        Value::List(vec![first.into(), second.into()])
    }
}

impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(value: Option<T>) -> Self {
        match value {
            Some(inner) => inner.into(),
            None => Value::None,
        }
    }
}

/// Panics above `i64::MAX`, which no setting needs.
impl From<usize> for Value {
    fn from(value: usize) -> Self {
        let whole = i64::try_from(value)
            .unwrap_or_else(|_| panic!("setting value {value} exceeds maximum of {}", i64::MAX));
        Value::Whole(whole)
    }
}

/// A setting that an environment cannot use.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SettingError {
    Unknown { setting: String, known: Vec<String> },
    WrongType { setting: String, expected: String },
    Invalid { setting: String, rule: String },
}

impl fmt::Display for SettingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SettingError::Unknown { setting, known } => {
                if known.is_empty() {
                    write!(
                        f,
                        "no setting {setting:?}; this environment has no settings"
                    )
                } else {
                    write!(f, "no setting {setting:?}; use {}", known.join(", "))
                }
            }
            SettingError::WrongType { setting, expected } => {
                write!(f, "{setting} has the wrong type; pass {expected}")
            }
            SettingError::Invalid { setting, rule } => {
                write!(f, "{setting} must be {rule}")
            }
        }
    }
}

impl std::error::Error for SettingError {}

pub(super) const MAX_STEPS_RULE: &str = "between 1 and 4294967295";

/// Checks a step limit. Episode lengths are reported as `u32`, so a longer episode could not be.
pub(super) fn check_max_steps(max_steps: usize) -> Result<(), SettingError> {
    check(
        max_steps >= 1 && u32::try_from(max_steps).is_ok(),
        "max_steps",
        MAX_STEPS_RULE,
    )
}

/// Returns a [`SettingError::Invalid`] naming `setting` and `rule` unless `valid` is true.
pub fn check(valid: bool, setting: &str, rule: &str) -> Result<(), SettingError> {
    if valid {
        Ok(())
    } else {
        Err(SettingError::Invalid {
            setting: setting.to_string(),
            rule: rule.to_string(),
        })
    }
}

/// A type that a setting can have.
pub trait Setting: Sized {
    /// Short phrase naming the kind of value expected, for error messages.
    fn expected() -> String;

    /// Converts this setting into a plain-data [`Value`].
    fn to_value(&self) -> Value;

    /// Reads this setting from `value`, naming `setting` in any error.
    /// Returns [`SettingError::WrongType`] if `value` has the wrong kind and
    /// [`SettingError::Invalid`] if a number or list length does not fit.
    fn from_value(setting: &str, value: &Value) -> Result<Self, SettingError>;
}

// Reads a whole number and fits it into `T`, whose range is `min` to `max`.
fn whole<T: TryFrom<i64>>(
    setting: &str,
    value: &Value,
    min: impl fmt::Display,
    max: impl fmt::Display,
) -> Result<T, SettingError> {
    let out_of_range = || SettingError::Invalid {
        setting: setting.to_string(),
        rule: format!("between {min} and {max}"),
    };
    match value {
        Value::Whole(n) => T::try_from(*n).map_err(|_| out_of_range()),
        // Python sends a whole number beyond `i64` as a real one.
        Value::Real(x) if x.abs() >= i64::MAX as f32 => Err(out_of_range()),
        _ => Err(SettingError::WrongType {
            setting: setting.to_string(),
            expected: "a whole number".to_string(),
        }),
    }
}

macro_rules! whole_setting {
    ($($ty:ty: $max:expr),+) => {$(
        impl Setting for $ty {
            fn expected() -> String {
                "a whole number".to_string()
            }

            fn to_value(&self) -> Value {
                Value::from(*self)
            }

            fn from_value(setting: &str, value: &Value) -> Result<Self, SettingError> {
                whole(setting, value, <$ty>::MIN, $max)
            }
        }
    )+};
}

whole_setting!(usize: i64::MAX, u32: u32::MAX, i32: i32::MAX, i64: i64::MAX);

impl Setting for f32 {
    fn expected() -> String {
        "a number".to_string()
    }

    fn to_value(&self) -> Value {
        Value::Real(*self)
    }

    fn from_value(setting: &str, value: &Value) -> Result<Self, SettingError> {
        match value {
            Value::Real(x) => Ok(*x),
            Value::Whole(n) => Ok(*n as f32),
            _ => Err(SettingError::WrongType {
                setting: setting.to_string(),
                expected: Self::expected(),
            }),
        }
    }
}

impl Setting for bool {
    fn expected() -> String {
        "a boolean".to_string()
    }

    fn to_value(&self) -> Value {
        Value::Flag(*self)
    }

    fn from_value(setting: &str, value: &Value) -> Result<Self, SettingError> {
        match value {
            Value::Flag(flag) => Ok(*flag),
            _ => Err(SettingError::WrongType {
                setting: setting.to_string(),
                expected: Self::expected(),
            }),
        }
    }
}

impl Setting for String {
    fn expected() -> String {
        "text".to_string()
    }

    fn to_value(&self) -> Value {
        Value::Text(self.clone())
    }

    fn from_value(setting: &str, value: &Value) -> Result<Self, SettingError> {
        match value {
            Value::Text(text) => Ok(text.clone()),
            _ => Err(SettingError::WrongType {
                setting: setting.to_string(),
                expected: Self::expected(),
            }),
        }
    }
}

impl<T: Setting> Setting for Option<T> {
    fn expected() -> String {
        format!("{} or nothing", T::expected())
    }

    fn to_value(&self) -> Value {
        match self {
            Some(inner) => inner.to_value(),
            None => Value::None,
        }
    }

    fn from_value(setting: &str, value: &Value) -> Result<Self, SettingError> {
        match value {
            Value::None => Ok(None),
            other => match T::from_value(setting, other) {
                Ok(inner) => Ok(Some(inner)),
                Err(SettingError::WrongType { setting, .. }) => Err(SettingError::WrongType {
                    setting,
                    expected: Self::expected(),
                }),
                Err(err) => Err(err),
            },
        }
    }
}

impl<A: Setting, B: Setting> Setting for (A, B) {
    fn expected() -> String {
        format!("a pair of ({}, {})", A::expected(), B::expected())
    }

    fn to_value(&self) -> Value {
        Value::List(vec![self.0.to_value(), self.1.to_value()])
    }

    fn from_value(setting: &str, value: &Value) -> Result<Self, SettingError> {
        match value {
            Value::List(items) => {
                if items.len() != 2 {
                    return Err(SettingError::Invalid {
                        setting: setting.to_string(),
                        rule: "a pair of 2 values".to_string(),
                    });
                }
                Ok((
                    A::from_value(setting, &items[0])?,
                    B::from_value(setting, &items[1])?,
                ))
            }
            _ => Err(SettingError::WrongType {
                setting: setting.to_string(),
                expected: Self::expected(),
            }),
        }
    }
}

/// Struct of named environment settings that can be listed, described and updated by name.
pub trait Settings: Clone + Default + Send + Sync + 'static {
    /// Returns every setting with its current value, in field order.
    fn list(&self) -> Vec<(&'static str, Value)>;

    /// Returns every setting with its description from its doc comments, in field order.
    fn describe() -> Vec<(&'static str, String)>;

    /// Replaces the setting named `setting` with `value`.
    /// Fails if the name is unknown, the value has the wrong type, or a number does not fit.
    fn set(&mut self, setting: &str, value: &Value) -> Result<(), SettingError>;
}

/// Defines a settings struct with public fields, `Debug`, `Clone`, `PartialEq`, `Default` and
/// [`Settings`].
///
/// Field doc comments become the descriptions returned by [`Settings::describe`].
#[macro_export]
macro_rules! settings {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $(
                $(#[doc = $doc:literal])*
                pub $field:ident : $ty:ty = $default:expr
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(::std::fmt::Debug, ::std::clone::Clone, ::std::cmp::PartialEq)]
        $vis struct $name {
            $(
                $(#[doc = $doc])*
                pub $field: $ty,
            )*
        }

        impl ::std::default::Default for $name {
            fn default() -> Self {
                Self {
                    $(
                        $field: $default,
                    )*
                }
            }
        }

        impl $crate::envs::setting::Settings for $name {
            fn list(&self) -> ::std::vec::Vec<(&'static str, $crate::envs::setting::Value)> {
                ::std::vec![
                    $(
                        (
                            ::std::stringify!($field),
                            $crate::envs::setting::Setting::to_value(&self.$field),
                        )
                    ),*
                ]
            }

            fn describe() -> ::std::vec::Vec<(&'static str, ::std::string::String)> {
                ::std::vec![
                    $(
                        (
                            ::std::stringify!($field),
                            ::std::vec::Vec::<&str>::from([$($doc.trim()),*]).join(" "),
                        )
                    ),*
                ]
            }

            fn set(
                &mut self,
                setting: &str,
                value: &$crate::envs::setting::Value,
            ) -> ::std::result::Result<(), $crate::envs::setting::SettingError> {
                match setting {
                    $(
                        ::std::stringify!($field) => {
                            self.$field =
                                $crate::envs::setting::Setting::from_value(setting, value)?;
                            ::std::result::Result::Ok(())
                        }
                    )*
                    _ => {
                        let _ = value;
                        ::std::result::Result::Err($crate::envs::setting::SettingError::Unknown {
                            setting: ::std::string::ToString::to_string(setting),
                            known: ::std::vec![
                                $(::std::string::ToString::to_string(::std::stringify!($field))),*
                            ],
                        })
                    }
                }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    settings! {
        /// Settings for a test environment.
        #[derive(Copy)]
        struct SampleCopyConfig {
            /// Cells on each side.
            /// Must be between 2 and 100.
            pub size: usize = 8,
            pub goal: Option<(usize, usize)> = None,
        }
    }

    settings! {
        struct SampleAllConfig {
            /// Step limit.
            pub steps: u32 = 10,
            /// Scale factor.
            pub scale: f32 = 0.5,
            /// Whether to wrap.
            pub wrap: bool = false,
            /// Mode name.
            pub mode: String = String::from("easy"),
            /// Optional pair.
            pub target: Option<(u32, f32)> = Some((1, 2.5)),
        }
    }

    settings! {
        struct EmptyConfig {}
    }

    #[test]
    fn test_setting_error_display() {
        let unknown = SettingError::Unknown {
            setting: "gird".to_string(),
            known: vec!["size".to_string(), "max_steps".to_string()],
        };
        assert_eq!(
            unknown.to_string(),
            "no setting \"gird\"; use size, max_steps"
        );

        let unknown_empty = SettingError::Unknown {
            setting: "x".to_string(),
            known: vec![],
        };
        assert_eq!(
            unknown_empty.to_string(),
            "no setting \"x\"; this environment has no settings"
        );

        let wrong_type = SettingError::WrongType {
            setting: "size".to_string(),
            expected: "a whole number".to_string(),
        };
        assert_eq!(
            wrong_type.to_string(),
            "size has the wrong type; pass a whole number"
        );

        let invalid = SettingError::Invalid {
            setting: "size".to_string(),
            rule: "between 2 and 100".to_string(),
        };
        assert_eq!(invalid.to_string(), "size must be between 2 and 100");
    }

    #[test]
    fn test_check_returns_ok_or_error() {
        assert_eq!(check(true, "max_steps", "at least 1"), Ok(()));
        assert_eq!(
            check(false, "max_steps", "at least 1"),
            Err(SettingError::Invalid {
                setting: "max_steps".to_string(),
                rule: "at least 1".to_string(),
            })
        );
    }

    #[test]
    fn test_value_conversions() {
        assert_eq!(Value::from(true), Value::Flag(true));
        assert_eq!(Value::from(42i64), Value::Whole(42));
        assert_eq!(Value::from(-7i32), Value::Whole(-7));
        assert_eq!(Value::from(9u32), Value::Whole(9));
        assert_eq!(Value::from(1.5f32), Value::Real(1.5));
        assert_eq!(Value::from("abc"), Value::Text("abc".to_string()));
        assert_eq!(
            Value::from(String::from("xyz")),
            Value::Text("xyz".to_string())
        );
        assert_eq!(Value::from(12usize), Value::Whole(12));
    }

    #[test]
    fn test_setting_types_round_trip_and_reject_bad_values() {
        // usize
        assert_eq!(usize::from_value("n", &Value::Whole(5)), Ok(5));
        assert!(matches!(
            usize::from_value("n", &Value::Whole(-1)),
            Err(SettingError::Invalid { .. })
        ));
        assert!(matches!(
            usize::from_value("n", &Value::Flag(true)),
            Err(SettingError::WrongType { .. })
        ));
        assert!(matches!(
            usize::from_value("n", &Value::Real(1.0)),
            Err(SettingError::WrongType { .. })
        ));

        // u32
        assert_eq!(
            u32::from_value("n", &Value::Whole(u32::MAX as i64)),
            Ok(u32::MAX)
        );
        assert!(matches!(
            u32::from_value("n", &Value::Whole(-1)),
            Err(SettingError::Invalid { .. })
        ));
        assert!(matches!(
            u32::from_value("n", &Value::Whole(i64::from(u32::MAX) + 1)),
            Err(SettingError::Invalid { .. })
        ));
        assert!(matches!(
            u32::from_value("n", &Value::Flag(false)),
            Err(SettingError::WrongType { .. })
        ));

        // f32 accepts Real and Whole, never Flag
        assert_eq!(f32::from_value("g", &Value::Real(9.8)), Ok(9.8));
        assert_eq!(f32::from_value("g", &Value::Whole(10)), Ok(10.0));
        assert_eq!(f32::from_value("g", &Value::Whole(-1)), Ok(-1.0));
        assert!(matches!(
            f32::from_value("g", &Value::Flag(true)),
            Err(SettingError::WrongType { .. })
        ));
        assert!(matches!(
            f32::from_value("g", &Value::Text("9.8".to_string())),
            Err(SettingError::WrongType { .. })
        ));

        // bool
        assert_eq!(bool::from_value("b", &Value::Flag(true)), Ok(true));
        assert!(matches!(
            bool::from_value("b", &Value::Whole(1)),
            Err(SettingError::WrongType { .. })
        ));

        // String
        assert_eq!(
            String::from_value("s", &Value::Text("hi".to_string())),
            Ok("hi".to_string())
        );
        assert!(matches!(
            String::from_value("s", &Value::Whole(1)),
            Err(SettingError::WrongType { .. })
        ));

        // Option<T>
        assert_eq!(Option::<usize>::from_value("o", &Value::None), Ok(None));
        assert_eq!(
            Option::<usize>::from_value("o", &Value::Whole(3)),
            Ok(Some(3))
        );
        assert!(matches!(
            Option::<usize>::from_value("o", &Value::Whole(-2)),
            Err(SettingError::Invalid { .. })
        ));
        assert!(matches!(
            Option::<usize>::from_value("o", &Value::Flag(true)),
            Err(SettingError::WrongType { expected, .. }) if expected.contains("or nothing")
        ));

        // (A, B)
        assert_eq!(
            <(usize, usize)>::from_value("p", &Value::from((3i32, 4i32))),
            Ok((3, 4))
        );
        assert!(matches!(
            <(usize, usize)>::from_value("p", &Value::Whole(5)),
            Err(SettingError::WrongType { .. })
        ));
        assert!(matches!(
            <(usize, usize)>::from_value("p", &Value::List(vec![Value::Whole(1)])),
            Err(SettingError::Invalid { .. })
        ));
        assert!(matches!(
            <(usize, usize)>::from_value("p", &Value::from((-1i32, 2i32))),
            Err(SettingError::Invalid { .. })
        ));
        assert!(matches!(
            <(usize, usize)>::from_value(
                "p",
                &Value::List(vec![Value::Flag(true), Value::Whole(2)])
            ),
            Err(SettingError::WrongType { .. })
        ));
    }

    #[test]
    fn test_settings_macro_lists_describes_and_updates() {
        let cfg = SampleCopyConfig::default();
        let copy = cfg;
        assert_eq!(cfg, copy);
        assert_eq!(cfg.size, 8);
        assert_eq!(cfg.goal, None);
        assert_eq!(
            cfg.list(),
            vec![("size", Value::Whole(8)), ("goal", Value::None)]
        );
        assert_eq!(
            SampleCopyConfig::describe(),
            vec![
                (
                    "size",
                    "Cells on each side. Must be between 2 and 100.".to_string()
                ),
                ("goal", String::new()),
            ]
        );

        let mut all = SampleAllConfig::default();
        all.set("steps", &Value::Whole(25)).unwrap();
        all.set("scale", &Value::Whole(3)).unwrap();
        all.set("wrap", &Value::Flag(true)).unwrap();
        all.set("mode", &Value::from("hard")).unwrap();
        all.set("target", &Value::None).unwrap();
        assert_eq!(all.steps, 25);
        assert_eq!(all.scale, 3.0);
        assert!(all.wrap);
        assert_eq!(all.mode, "hard");
        assert_eq!(all.target, None);

        assert_eq!(
            all.set("missing", &Value::Whole(1)),
            Err(SettingError::Unknown {
                setting: "missing".to_string(),
                known: vec![
                    "steps".to_string(),
                    "scale".to_string(),
                    "wrap".to_string(),
                    "mode".to_string(),
                    "target".to_string(),
                ],
            })
        );

        let mut empty = EmptyConfig::default();
        assert_eq!(empty.list(), vec![]);
        assert_eq!(EmptyConfig::describe(), vec![]);
        assert!(matches!(
            empty.set("anything", &Value::None),
            Err(SettingError::Unknown { known, .. }) if known.is_empty()
        ));
    }

    #[test]
    fn test_whole_numbers_out_of_range_break_a_rule() {
        let read = |value: Value| usize::from_value("size", &value);
        for value in [
            Value::Whole(-1),
            Value::Real(1e20),
            Value::Real(f32::NEG_INFINITY),
        ] {
            assert!(matches!(read(value), Err(SettingError::Invalid { .. })));
        }
        assert!(matches!(
            read(Value::Real(1.0)),
            Err(SettingError::WrongType { .. })
        ));
        assert_eq!(i32::from_value("offset", &Value::Whole(-3)), Ok(-3));
        assert_eq!(i64::MIN.to_value(), Value::Whole(i64::MIN));
        assert!(i32::from_value("offset", &Value::Whole(1 << 40)).is_err());
    }

    #[test]
    fn test_step_limits_fit_the_reported_length() {
        assert_eq!(check_max_steps(1), Ok(()));
        assert_eq!(check_max_steps(u32::MAX as usize), Ok(()));
        assert!(check_max_steps(0).is_err());
        assert!(check_max_steps(usize::MAX).is_err());
    }
}
