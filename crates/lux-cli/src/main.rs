//! Binary entry point for `lux` (Lux v1.0 pure-Rust CLI).
#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match lux_cli::run_from_args(&args) {
        Ok(out) => {
            println!("{}", out.stdout);
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
