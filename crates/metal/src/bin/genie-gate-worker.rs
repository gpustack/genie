//! The worker the validation gate drives.
//!
//! The program reads one gate request, runs the host program the request
//! names, and writes one gate answer. It holds no reference, no threshold and
//! no deadline, and the answer type has nowhere to put a verdict.
//!
//! The gate starts a fresh copy of this program for every case, so a
//! candidate that crashes or hangs is contained by the parent and cannot
//! affect the cases around it.

fn main() {
    std::process::exit(metal::validation::worker::run_from_args());
}
