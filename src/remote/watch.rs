use std::{
    fmt,
    io::{self, Write},
    sync::Mutex,
};

struct WatchState<T> {
    active: T,
    pending: Option<T>,
    failed: Option<T>,
    last_error: Option<String>,
    #[cfg(test)]
    parse_count: usize,
}

/// Watches a value that is read repeatedly and applies a change once two readings in a row agree.
/// Keeps the active value on any read or parse error, reports each distinct error message once,
/// and never parses the same value twice.
pub(super) struct Watch<T> {
    state: Mutex<WatchState<T>>,
}

impl<T: PartialEq> Watch<T> {
    /// Creates a watch whose first active value is `initial`.
    pub(super) fn new(initial: T) -> Self {
        Watch {
            state: Mutex::new(WatchState {
                active: initial,
                pending: None,
                failed: None,
                last_error: None,
                #[cfg(test)]
                parse_count: 1,
            }),
        }
    }

    /// Reads a fresh value, parses it once two consecutive readings agree, and passes the parsed
    /// result to `apply`. Keeps the previous active value on any error from `read` or `parse` and
    /// calls `report` once for each distinct error message.
    pub(super) fn refresh<V, E1, E2>(
        &self,
        read: impl FnOnce() -> Result<T, E1>,
        parse: impl FnOnce(&T) -> Result<V, E2>,
        apply: impl FnOnce(V),
        mut report: impl FnMut(&str),
    ) where
        E1: fmt::Display,
        E2: fmt::Display,
    {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let value = match read() {
            Ok(value) => value,
            Err(err) => {
                // A read failure breaks any consecutive pair of readings.
                state.pending = None;
                state.failed = None;
                report_once(&mut state.last_error, err.to_string(), &mut report);
                return;
            }
        };

        if value == state.active {
            state.pending = None;
            state.failed = None;
            state.last_error = None;
            return;
        }
        if state.failed.as_ref() == Some(&value) {
            state.pending = None;
            return;
        }
        if state.pending.as_ref() != Some(&value) {
            state.pending = Some(value);
            return;
        }

        #[cfg(test)]
        {
            state.parse_count += 1;
        }

        let parsed = match parse(&value) {
            Ok(parsed) => parsed,
            Err(err) => {
                state.pending = None;
                state.failed = Some(value);
                report_once(&mut state.last_error, err.to_string(), &mut report);
                return;
            }
        };

        apply(parsed);
        state.active = value;
        state.pending = None;
        state.failed = None;
        state.last_error = None;
    }

    #[cfg(test)]
    pub(super) fn parse_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .parse_count
    }
}

/// Writes a line to stderr. Unlike `eprintln!`, it does not panic if stderr is closed, which would
/// end the thread that withdraws access.
pub(super) fn warn(message: &str) {
    let _ = writeln!(io::stderr(), "warning: {message}");
}

fn report_once(last_error: &mut Option<String>, message: String, report: &mut impl FnMut(&str)) {
    if last_error.as_deref() != Some(message.as_str()) {
        report(&message);
        *last_error = Some(message);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_watch_requires_two_readings_and_avoids_duplicate_parses_and_reports() {
        let watch = Watch::new((1u8, 1u8));
        let mut applied = Vec::new();
        let mut errors = Vec::new();

        // Unchanged reading does not parse.
        watch.refresh(
            || Ok::<_, &str>((1, 1)),
            |v| Ok::<_, &str>(*v),
            |v| applied.push(v),
            |msg| errors.push(msg.to_string()),
        );
        assert_eq!(watch.parse_count(), 1);
        assert!(applied.is_empty());
        assert!(errors.is_empty());

        // One reading of a new value does not apply, and returning to active clears it.
        watch.refresh(
            || Ok::<_, &str>((2, 1)),
            |v| Ok::<_, &str>(*v),
            |v| applied.push(v),
            |msg| errors.push(msg.to_string()),
        );
        watch.refresh(
            || Ok::<_, &str>((1, 1)),
            |v| Ok::<_, &str>(*v),
            |v| applied.push(v),
            |msg| errors.push(msg.to_string()),
        );
        assert_eq!(watch.parse_count(), 1);
        assert!(applied.is_empty());

        // Two matching readings apply once, and a third does not re-parse.
        for _ in 0..3 {
            watch.refresh(
                || Ok::<_, &str>((2, 2)),
                |v| Ok::<_, &str>(*v),
                |v| applied.push(v),
                |msg| errors.push(msg.to_string()),
            );
        }
        assert_eq!(applied, vec![(2, 2)]);
        assert_eq!(watch.parse_count(), 2);

        // A failing value parses once, reports once, and does not re-parse while unchanged.
        for _ in 0..4 {
            watch.refresh(
                || Ok::<_, &str>((3, 2)),
                |_| Err::<(u8, u8), _>("mismatch"),
                |v| applied.push(v),
                |msg| errors.push(msg.to_string()),
            );
        }
        assert_eq!(watch.parse_count(), 3);
        assert_eq!(errors, vec!["mismatch"]);

        // Read errors break pending pairs and report once until the message changes.
        watch.refresh(
            || Ok::<_, &str>((4, 4)),
            |v| Ok::<_, &str>(*v),
            |v| applied.push(v),
            |msg| errors.push(msg.to_string()),
        );
        for _ in 0..2 {
            watch.refresh(
                || Err::<(u8, u8), _>("missing"),
                |v| Ok::<_, &str>(*v),
                |v| applied.push(v),
                |msg| errors.push(msg.to_string()),
            );
        }
        assert_eq!(errors, vec!["mismatch", "missing"]);
        watch.refresh(
            || Ok::<_, &str>((4, 4)),
            |v| Ok::<_, &str>(*v),
            |v| applied.push(v),
            |msg| errors.push(msg.to_string()),
        );
        assert_eq!(applied, vec![(2, 2)]);
        watch.refresh(
            || Ok::<_, &str>((4, 4)),
            |v| Ok::<_, &str>(*v),
            |v| applied.push(v),
            |msg| errors.push(msg.to_string()),
        );
        assert_eq!(applied, vec![(2, 2), (4, 4)]);
    }
}
