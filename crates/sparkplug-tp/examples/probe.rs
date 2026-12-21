//! Prints what this machine offers to TP = 2: `cargo run -p sparkplug-tp --example probe`.
//! Run it on both Sparks at bring-up; it opens no device and sends nothing.
use sparkplug_tp::provider::{plan, probe};

fn main() {
    let found = probe();
    println!("verbs: {:?}", found.verbs);
    println!("nccl:  {:?}", found.nccl);
    println!("plan for two ranks: {:?}", plan(2, &found));
}
