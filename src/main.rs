use std::{env, process::ExitCode};

fn main() -> ExitCode {
    rusty_gym::program::run(env::args_os().skip(1))
}
