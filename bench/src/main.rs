//! Benchmark CLI for signature and blob proofs, recursion, and the Fibonacci demo.

#[global_allocator]
static ALLOCATOR: allocator::Jemalloc = allocator::Jemalloc;

use clap::{Parser, Subcommand};
use experimental_dispatch::ExperimentalProver;
use stable_lean_vm_core::StableProver;

mod benchmark;
mod circuit;
mod fibonacci;
mod report;

/// Run the CLI's command on prover `P`.
fn run<P: isa::Prover>(cli: Cli) {
    P::set_num_threads(cli.threads);
    P::set_low_memory(cli.low_memory);
    P::init();
    let plan = bench_harness::Plan::new(cli.repeat, cli.cooldown);
    if cli.tracing && !matches!(&cli.command, Command::Recursion { .. }) {
        bench_harness::init_tracing();
    }
    match cli.command {
        Command::Aggregate { xmss, sphincs, blobs } => {
            benchmark::run_aggregation::<P>(xmss, sphincs, blobs, cli.log_inv_rate, plan);
        }
        Command::Recursion {
            n,
            xmss_per_leaf,
            sphincs_per_leaf,
            blobs_per_leaf,
            leaf_log_inv_rate,
            over_aggregates,
        } => {
            benchmark::run_recursion::<P>(
                n,
                xmss_per_leaf,
                sphincs_per_leaf,
                blobs_per_leaf,
                leaf_log_inv_rate.unwrap_or(cli.log_inv_rate),
                cli.log_inv_rate,
                over_aggregates,
                cli.tracing,
                plan,
            );
        }
        Command::Fibonacci { n } => fibonacci::run_fibonacci::<P>(n, cli.log_inv_rate, plan),
        // The circuit prover is built on the stable prover's primitives.
        Command::CircuitRecursion {
            n,
            xmss_per_leaf,
            leaf_log_inv_rate,
            over_node,
            distinct,
            cold,
        } => {
            assert_eq!(
                P::NAME,
                "stable",
                "the circuit proves on the stable prover's pool: pass --prover stable"
            );
            let leaf_log_inv_rate = leaf_log_inv_rate.unwrap_or(cli.log_inv_rate);
            let children = circuit::Children {
                n,
                xmss_per_leaf,
                leaf_log_inv_rate,
                over_node,
                distinct,
                cold,
            };
            circuit::run_node(&children, cli.log_inv_rate, plan);
        }
        Command::CircuitAggregate {
            xmss,
            sphincs,
            blobs,
            n,
            xmss_per_child,
            blobs_per_child,
            child_log_inv_rate,
            over_aggregates,
        } => {
            assert_eq!(
                P::NAME,
                "stable",
                "the circuit proves on the stable prover's pool: pass --prover stable"
            );
            assert!(
                n > 0 || !over_aggregates,
                "--over-aggregates is of the children: pass --n"
            );
            let inputs = circuit::ApiInputs {
                n,
                xmss_per_child,
                blobs_per_child,
                child_log_inv_rate: child_log_inv_rate.unwrap_or(cli.log_inv_rate),
                over_aggregates,
                xmss,
                sphincs,
                blobs,
            };
            circuit::run_api(&inputs, cli.log_inv_rate, plan);
        }
        Command::Circuit {
            xmss,
            sphincs,
            blobs,
            describe,
        } => {
            assert_eq!(
                P::NAME,
                "stable",
                "the circuit proves on the stable prover's pool: pass --prover stable"
            );
            if describe {
                circuit::describe_circuit(xmss, sphincs, blobs);
            } else {
                circuit::run_circuit(xmss, sphincs, blobs, cli.log_inv_rate, plan);
            }
        }
    }
}

/// Which of the two provers runs.
#[derive(Clone, Copy, clap::ValueEnum)]
enum Prover {
    /// The stable prover.
    Stable,
    /// The experimental prover.
    Experimental,
}

#[derive(Parser)]
#[command(name = "leanvm-bench")]
struct Cli {
    /// WHIR inverse-rate logarithm (1 through 4).
    #[arg(
        long,
        global = true,
        default_value_t = 1,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=4)
    )]
    log_inv_rate: usize,

    /// Enable hierarchical timing traces. Use RUST_LOG to adjust verbosity.
    #[arg(long, global = true)]
    tracing: bool,

    /// Measured proving passes after warmup.
    #[arg(
        long,
        global = true,
        default_value_t = 1,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    repeat: usize,

    /// Thread count (0: one per physical core).
    #[arg(long, global = true, default_value_t = 0)]
    threads: usize,

    /// Lower peak memory, slower proving (`lean_vm::set_low_memory`), experimental prover only.
    #[arg(long, global = true)]
    low_memory: bool,

    /// Idle seconds before each measured pass.
    #[arg(long, global = true, default_value_t = 2)]
    cooldown: u64,

    /// The prover to run, before the subcommand.
    #[arg(long, value_enum)]
    prover: Prover,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Prove signatures and blobs, then verify the proof. At least one count must be nonzero.
    Aggregate {
        /// leanXMSS signatures to aggregate.
        #[arg(long, default_value = "0")]
        xmss: usize,
        /// leanSPHINCS signatures to aggregate.
        #[arg(long, default_value = "0")]
        sphincs: usize,
        /// Blobs in one LeanDA commitment (128 KiB each).
        #[arg(
            long,
            default_value_t = 0,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(0..=lean_da::DA_MAX_ROWS as u64)
        )]
        blobs: usize,
    },
    /// Aggregate n child proofs into one proof.
    Recursion {
        /// Number of child aggregates.
        #[arg(long, default_value = "2")]
        n: usize,
        /// leanXMSS signatures in each child. Sets the child proof's committed size,
        /// which is what the recursion cost should be quoted against.
        #[arg(long, default_value = "900")]
        xmss_per_leaf: usize,
        /// leanSPHINCS signatures in each child, on top of the leanXMSS ones.
        #[arg(long, default_value = "0")]
        sphincs_per_leaf: usize,
        /// Blobs in each child's LeanDA commitment. Use --xmss-per-leaf 0 for blobs alone.
        #[arg(
            long,
            default_value_t = 0,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(0..=lean_da::DA_MAX_ROWS as u64)
        )]
        blobs_per_leaf: usize,
        /// WHIR inverse-rate logarithm of the leaves (1 through 4)
        #[arg(
            long,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=4)
        )]
        leaf_log_inv_rate: Option<usize>,
        /// Take as each child an aggregate over one leaf, in place of the leaf.
        #[arg(long)]
        over_aggregates: bool,
    },
    /// Prove the same signatures and blobs as `aggregate`, as a fixed circuit with no virtual machine.
    Circuit {
        /// leanXMSS signatures to aggregate.
        #[arg(long, default_value = "0")]
        xmss: usize,
        /// leanSPHINCS signatures to aggregate.
        #[arg(long, default_value = "0")]
        sphincs: usize,
        /// Blobs in one LeanDA commitment (128 KiB each).
        #[arg(long, default_value_t = 0)]
        blobs: usize,
        /// Print the circuit's structure as JSON, for `bench/cost_model`, and prove nothing.
        #[arg(long)]
        describe: bool,
    },
    /// Aggregate n child proofs into one proof with the recursion node, a circuit: the children are leanXMSS
    /// circuit leaves, or the node's own proofs over them.
    CircuitRecursion {
        /// Number of children.
        #[arg(long, default_value = "2")]
        n: usize,
        /// leanXMSS signatures in each leaf.
        #[arg(long, default_value = "900")]
        xmss_per_leaf: usize,
        /// WHIR inverse-rate logarithm of the leaves (1 through 4)
        #[arg(
            long,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=4)
        )]
        leaf_log_inv_rate: Option<usize>,
        /// Take as the child the node's own proof over the leaf, in place of the leaf's.
        #[arg(long)]
        over_node: bool,
        /// Give each child a leaf of its own size, a signature fewer than the child before: no two children of one
        /// shape.
        #[arg(long)]
        distinct: bool,
        /// Have the node forget its children's shapes before each pass, as a node that proves for the first time.
        #[arg(long)]
        cold: bool,
    },
    /// `aggregate` on the circuits: the signatures and blobs of `aggregate`, the children of `recursion`, or both,
    /// in one call of leanVM's interface.
    CircuitAggregate {
        /// leanXMSS signatures to aggregate, beside the children.
        #[arg(long, default_value = "0")]
        xmss: usize,
        /// leanSPHINCS signatures to aggregate, beside the children.
        #[arg(long, default_value = "0")]
        sphincs: usize,
        /// Blobs in one LeanDA commitment, beside the children.
        #[arg(
            long,
            default_value_t = 0,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(0..=lean_da::DA_MAX_ROWS as u64)
        )]
        blobs: usize,
        /// Number of child aggregates.
        #[arg(long, default_value = "0")]
        n: usize,
        /// leanXMSS signatures in each child.
        #[arg(long, default_value = "0")]
        xmss_per_child: usize,
        /// Blobs in each child's LeanDA commitment.
        #[arg(
            long,
            default_value_t = 0,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(0..=lean_da::DA_MAX_ROWS as u64)
        )]
        blobs_per_child: usize,
        /// WHIR inverse-rate logarithm of the children (1 through 4)
        #[arg(
            long,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=4)
        )]
        child_log_inv_rate: Option<usize>,
        /// Take as each child an aggregate over the aggregate of its raw inputs, in place of that one.
        #[arg(long)]
        over_aggregates: bool,
    },
    /// Prove and verify Fibonacci in the exponent (demo).
    Fibonacci {
        /// Number of recurrence steps.
        #[arg(long, default_value = "2000000")]
        n: usize,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.prover {
        Prover::Stable => run::<StableProver>(cli),
        Prover::Experimental => {
            eprintln!("experimental prover tier: {:?}", experimental_dispatch::tier());
            run::<ExperimentalProver>(cli)
        }
    }
}
