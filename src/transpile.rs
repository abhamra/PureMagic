#!/usr/bin/env -S cargo run --bin transpile --
//! Transpile a Clifford+T circuit (QASM) to Pauli basis measurements (.trans).
//!
//! Input must be a `.cliffordt.qasm` file produced by one of the Clifford+T
//! compilers in `data_processing/`.

use clap::Parser;
use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::ops::Range;
use std::path::Path;

#[allow(dead_code)]
mod frame;
#[allow(dead_code)]
mod node;
#[allow(dead_code)]
mod pauliproduct;
mod tableau;
#[allow(dead_code)]
mod topograph;
#[allow(dead_code)]
mod topograph_plotter;
#[allow(dead_code)]
mod treegraph;
#[allow(dead_code)]
#[macro_use]
mod utils;

use tableau::{Gate1Q, Gate2Q, PauliString, Tableau};
use utils::Timer;

#[derive(Parser, Debug)]
#[command(author, version, about = "Transpile a Clifford+T circuit to Pauli basis measurements")]
struct Args {
    #[arg(short, long = "input_file")]
    input_file: String,

    /// Defaults to the input stem with a .trans<max_width> suffix.
    #[arg(short, long = "output_file", default_value = "")]
    output_file: String,

    /// Maximum Pauli product weight; 0 = no limit. Ignored when --auto is set.
    #[arg(short = 'm', long = "max_width", default_value = "0")]
    max_width: i32,

    /// Choose the max Pauli-product weight automatically, by transpiling at each candidate
    /// weight and keeping the one with the lowest predicted circuit depth. Ignores --max_width.
    #[arg(long = "auto", default_value_t = false)]
    auto: bool,

    /// Hold back each qubit's trailing single-qubit Clifford run at a flush. Orthogonal to the
    /// weight threshold; always on under --auto.
    #[arg(long = "defer_trailing", default_value_t = false)]
    defer_trailing: bool,

    /// Choose a max Pauli-product weight (1 or no limit) per segment of the circuit, with
    /// --selector. Ignores --max_width.
    #[arg(long = "auto_segments", default_value_t = false, conflicts_with = "auto")]
    auto_segments: bool,

    /// How --auto_segments chooses. dp: a beam-pruned DP over windows of about --window_ts
    /// T gates, each window at weight 1 or none, each boundary carrying or flushing the
    /// Clifford queue; honours --defer_trailing (off by default). random: a seeded random
    /// weight per window, carrying across every boundary, with --defer_trailing implied.
    #[arg(long = "selector", value_enum, default_value_t = SelectorKind::Dp)]
    selector: SelectorKind,

    /// T gates per window under --auto_segments.
    #[arg(long = "window_ts", visible_alias = "segment_ts", default_value_t = 1000, value_parser = clap::value_parser!(u64).range(1..))]
    window_ts: u64,

    /// Window layout for --selector dp.
    #[arg(long = "windows", value_enum, default_value_t = WindowMode::Adaptive)]
    windows: WindowMode,

    /// States the DP keeps per boundary, for clean and for carrying states each.
    #[arg(long = "beam", default_value_t = 32, value_parser = clap::value_parser!(u64).range(1..))]
    beam: u64,

    /// Best DP paths compared at the end, alongside the global weights.
    #[arg(long = "candidates", default_value_t = 4, value_parser = clap::value_parser!(u64).range(1..))]
    candidates: u64,

    /// T-failure patterns the DP plans against: every candidate is scored on the same M
    /// samples, each T gate failing with probability 1/2. 0 plans without failures.
    #[arg(long = "fail_samples", default_value_t = 8)]
    fail_samples: u64,

    /// Seed for drawing the failure samples.
    #[arg(long = "plan_seed", default_value_t = 29)]
    plan_seed: u64,

    /// Magic-state rate the DP plans against, per magic patch per lcycle, as puremagic's
    /// --magic-state-lambda: T gates in each failure sample also wait for a cultivated
    /// state. 0 leaves magic supply out. Needs --fail_samples above 0.
    #[arg(long = "magic_lambda", default_value_t = 0.0268536)]
    magic_lambda: f64,

    /// Minimum cultivation time in lcycles, as puremagic's --cultivation-floor.
    #[arg(long = "cultivation_floor", default_value_t = 1.4706)]
    cultivation_floor: f64,

    /// Magic patches the DP plans with. Default: as many as puremagic's generated topology
    /// (one ancilla row) has for this circuit's qubit count.
    #[arg(long = "magic_qubits")]
    magic_qubits: Option<usize>,

    /// Count magic patches for puremagic's magic routing (its -u), not its default bus
    /// routing. Only sets the default of --magic_qubits.
    #[arg(long = "magic_routing")]
    magic_routing: bool,

    /// Seed for --selector random.
    #[arg(long = "seed", default_value_t = 29)]
    seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, clap::ValueEnum)]
enum SelectorKind {
    Dp,
    Random,
}

#[derive(Debug, Clone, PartialEq)]
enum QasmGate {
    Clifford1Q { gate: Gate1Q, qubit: usize },
    Clifford2Q { gate: Gate2Q, control: usize, target: usize },
    T { qubit: usize },
    Tdg { qubit: usize },
    Measure { qubit: usize },
    Barrier,
}

impl QasmGate {
    fn qubits(&self) -> Vec<usize> {
        match self {
            QasmGate::Clifford1Q { qubit, .. } => vec![*qubit],
            QasmGate::Clifford2Q { control, target, .. } => {
                let mut v = vec![*control, *target];
                v.sort_unstable();
                v
            }
            QasmGate::T { qubit } => vec![*qubit],
            QasmGate::Tdg { qubit } => vec![*qubit],
            QasmGate::Measure { qubit } => vec![*qubit],
            QasmGate::Barrier => vec![],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Sign {
    Plus,
    Minus,
}

impl fmt::Display for Sign {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Sign::Plus => write!(f, "+"),
            Sign::Minus => write!(f, "-"),
        }
    }
}

#[derive(Debug, Clone)]
struct TransPauli {
    sign: Sign,
    /// One char per qubit: 'I', 'X', 'Y', 'Z'.
    ops: Vec<char>,
    /// "T" or "M".
    label: String,
}

impl TransPauli {
    fn from_pauli_string(ps: &PauliString, label: &str) -> Self {
        let sign = if ps.sign { Sign::Minus } else { Sign::Plus };
        let ops: Vec<char> = (0..ps.n).map(|q| ps.pauli_at(q)).collect();
        TransPauli { sign, ops, label: label.to_string() }
    }
}

impl fmt::Display for TransPauli {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.sign)?;
        for &c in &self.ops {
            if c == 'I' {
                write!(f, "_")?;
            } else {
                write!(f, "{}", c)?;
            }
        }
        write!(f, "<{}>", self.label)
    }
}

#[derive(Debug, Clone)]
struct TransClifford {
    /// One char per qubit: '_', 'X', or 'Z'.
    ops: Vec<char>,
    /// Gate name: "CX", "S", "Sdg", "SX", "SXdg".
    name: String,
}

impl TransClifford {
    /// Returns `None` for gates not emitted in the .trans format (X, Z, H, Y, CZ, SWAP).
    fn from_qasm_gate(gate: &QasmGate, n_qubits: usize) -> Option<Self> {
        let mut ops = vec!['_'; n_qubits];
        let name = match gate {
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control, target } => {
                ops[*control] = 'Z';
                ops[*target] = 'X';
                "CX".to_string()
            }
            QasmGate::Clifford1Q { gate: Gate1Q::S, qubit } => {
                ops[*qubit] = 'Z';
                "S".to_string()
            }
            QasmGate::Clifford1Q { gate: Gate1Q::Sdg, qubit } => {
                ops[*qubit] = 'Z';
                "Sdg".to_string()
            }
            QasmGate::Clifford1Q { gate: Gate1Q::SX, qubit } => {
                ops[*qubit] = 'X';
                "SX".to_string()
            }
            QasmGate::Clifford1Q { gate: Gate1Q::SXdg, qubit } => {
                ops[*qubit] = 'X';
                "SXdg".to_string()
            }
            _ => return None,
        };
        Some(TransClifford { ops, name })
    }
}

impl fmt::Display for TransClifford {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "+")?;
        for &c in &self.ops {
            write!(f, "{}", c)?;
        }
        write!(f, "<{}>", self.name)
    }
}

#[derive(Debug, Clone)]
enum TransItem {
    Pauli(TransPauli),
    Clifford(TransClifford),
    /// The weight limit (0: none) for the products after it, up to the next marker.
    /// Written as a `# max-weight N` directive.
    MaxWeight(i32),
}

impl fmt::Display for TransItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransItem::Pauli(p) => write!(f, "{}", p),
            TransItem::Clifford(c) => write!(f, "{}", c),
            TransItem::MaxWeight(w) => write!(f, "# max-weight {}", w),
        }
    }
}

/// Parse a `.cliffordt.qasm` file into a gate list and qubit count.
/// Unrecognised lines (headers, custom gate defs, creg, etc.) are silently skipped.
fn parse_qasm(path: &str) -> io::Result<(usize, Vec<QasmGate>)> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut n_qubits = 0usize;
    let mut gates = Vec::new();

    for line in reader.lines() {
        let line = line?;
        let line = line.trim();

        if line.is_empty()
            || line.starts_with("//")
            || line.starts_with("OPENQASM")
            || line.starts_with("include")
            || line.starts_with("creg")
            || line.starts_with("gate ")
            || line.starts_with('{')
            || line.starts_with('}')
            || line.starts_with("U(")
        {
            continue;
        }

        if line.starts_with("barrier") {
            gates.push(QasmGate::Barrier);
            continue;
        }

        if line.starts_with("qreg") {
            if let Some(n) = parse_qreg(line) {
                n_qubits = n;
            }
            continue;
        }

        if line.starts_with("measure") {
            if let Some(q) = parse_single_qubit_index(line) {
                gates.push(QasmGate::Measure { qubit: q });
            }
            continue;
        }

        if let Some(g) = try_parse_2q(line) {
            gates.push(g);
            continue;
        }
        if let Some(g) = try_parse_1q(line) {
            gates.push(g);
            continue;
        }
    }

    let gates = reorder_by_cycles(gates, n_qubits);
    Ok((n_qubits, gates))
}

/// Reorder gates into cycle-based order: pack each gate into the earliest
/// cycle where all its qubits are free, then sort within each cycle by
/// minimum qubit index.  This is a semantics-preserving reordering of
/// independent (commuting) gates.
fn reorder_by_cycles(gates: Vec<QasmGate>, n_qubits: usize) -> Vec<QasmGate> {
    if n_qubits == 0 {
        return gates;
    }

    let mut next_cycle = vec![0usize; n_qubits];
    let mut cycles: Vec<Vec<(usize, QasmGate)>> = Vec::new();

    for gate in gates {
        if matches!(gate, QasmGate::Barrier) {
            // Advance all qubits to the same cycle, place barrier, then advance past it.
            let sync = next_cycle.iter().copied().max().unwrap_or(0);
            if sync >= cycles.len() {
                cycles.resize_with(sync + 1, Vec::new);
            }
            cycles[sync].push((usize::MAX, gate));
            let after = sync + 1;
            for q in next_cycle.iter_mut() {
                *q = after;
            }
            continue;
        }

        let qubits = gate.qubits();
        let cycle = qubits.iter().map(|&q| next_cycle[q]).max().unwrap_or(0);
        if cycle >= cycles.len() {
            cycles.resize_with(cycle + 1, Vec::new);
        }
        let min_q = *qubits.iter().min().unwrap();
        cycles[cycle].push((min_q, gate));
        for &q in &qubits {
            next_cycle[q] = cycle + 1;
        }
    }

    let mut result = Vec::new();
    for cycle in cycles {
        let mut sorted = cycle;
        sorted.sort_by_key(|(min_q, _)| *min_q);
        for (_, gate) in sorted {
            if !matches!(gate, QasmGate::Barrier) {
                result.push(gate);
            }
        }
    }
    result
}

fn parse_qreg(line: &str) -> Option<usize> {
    let start = line.find('[')? + 1;
    let end = line.find(']')?;
    line[start..end].parse().ok()
}

fn parse_single_qubit_index(line: &str) -> Option<usize> {
    let start = line.find('[')? + 1;
    let end = line.find(']')?;
    line[start..end].parse().ok()
}

fn parse_two_qubit_indices(line: &str) -> Option<(usize, usize)> {
    let mut indices = line.split('[').skip(1);
    let a: usize = indices.next()?.split(']').next()?.parse().ok()?;
    let b: usize = indices.next()?.split(']').next()?.parse().ok()?;
    Some((a, b))
}

fn try_parse_2q(line: &str) -> Option<QasmGate> {
    let lower = line.to_lowercase();
    if lower.starts_with("cx ") || lower.starts_with("cx\t") {
        let (a, b) = parse_two_qubit_indices(line)?;
        return Some(QasmGate::Clifford2Q { gate: Gate2Q::CX, control: a, target: b });
    }
    if lower.starts_with("cz ") || lower.starts_with("cz\t") {
        let (a, b) = parse_two_qubit_indices(line)?;
        return Some(QasmGate::Clifford2Q { gate: Gate2Q::CZ, control: a, target: b });
    }
    if lower.starts_with("swap ") || lower.starts_with("swap\t") {
        let (a, b) = parse_two_qubit_indices(line)?;
        return Some(QasmGate::Clifford2Q { gate: Gate2Q::Swap, control: a, target: b });
    }
    None
}

fn try_parse_1q(line: &str) -> Option<QasmGate> {
    let mut parts = line.splitn(2, |c: char| c.is_whitespace());
    let name = parts.next()?.trim().to_lowercase();
    let name = name.trim_end_matches(';');
    let q = parse_single_qubit_index(line)?;
    let gate = match name {
        "h" => QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: q },
        "s" => QasmGate::Clifford1Q { gate: Gate1Q::S, qubit: q },
        "sdg" => QasmGate::Clifford1Q { gate: Gate1Q::Sdg, qubit: q },
        "sx" => QasmGate::Clifford1Q { gate: Gate1Q::SX, qubit: q },
        "sxdg" => QasmGate::Clifford1Q { gate: Gate1Q::SXdg, qubit: q },
        "x" => QasmGate::Clifford1Q { gate: Gate1Q::X, qubit: q },
        "y" => QasmGate::Clifford1Q { gate: Gate1Q::Y, qubit: q },
        "z" => QasmGate::Clifford1Q { gate: Gate1Q::Z, qubit: q },
        "t" => QasmGate::T { qubit: q },
        "tdg" => QasmGate::Tdg { qubit: q },
        _ => return None,
    };
    Some(gate)
}

// Each of the 24 single-qubit Cliffords is uniquely identified by the pair
// (X-image, Z-image) of its conjugation action on the Pauli group.

/// Encode a signed single-qubit Pauli as a u8.
/// Pauli type: 0=X, 1=Y, 2=Z.  Sign bit 2: 0=+, 1=−.
#[inline]
fn pauli_code(pauli: u8, neg: bool) -> u8 {
    pauli | ((neg as u8) << 2)
}

/// Apply a single-qubit gate to a Clifford state `(x_img, z_img)` and return
/// the updated state.  Each image is a [`pauli_code`]-encoded signed Pauli
/// representing where the gate sends X (resp. Z) under conjugation.
fn apply_1q_to_state(gate: Gate1Q, x_img: u8, z_img: u8) -> (u8, u8) {
    // Conjugation rules (P → G·P·G†); composing states applies each gate to
    // x_img and z_img independently.
    fn apply_gate_to_pauli(gate: Gate1Q, p: u8) -> u8 {
        let pauli = p & 0x3;
        let neg = (p >> 2) & 1 != 0;
        let (new_pauli, extra_neg) = match gate {
            Gate1Q::H => match pauli {
                0 => (2, false), // X→Z
                1 => (1, true),  // Y→-Y
                2 => (0, false), // Z→X
                _ => unreachable!(),
            },
            Gate1Q::S => match pauli {
                0 => (1, false), // X→Y
                1 => (0, true),  // Y→-X
                2 => (2, false), // Z→Z
                _ => unreachable!(),
            },
            Gate1Q::Sdg => match pauli {
                0 => (1, true),  // X→-Y
                1 => (0, false), // Y→X
                2 => (2, false), // Z→Z
                _ => unreachable!(),
            },
            Gate1Q::SX => match pauli {
                0 => (0, false), // X→X
                1 => (2, true),  // Y→-Z
                2 => (1, true),  // Z→-Y
                _ => unreachable!(),
            },
            Gate1Q::SXdg => match pauli {
                0 => (0, false), // X→X
                1 => (2, false), // Y→Z
                2 => (1, false), // Z→Y
                _ => unreachable!(),
            },
            Gate1Q::X => match pauli {
                0 => (0, false), // X→X
                1 => (1, true),  // Y→-Y
                2 => (2, true),  // Z→-Z
                _ => unreachable!(),
            },
            Gate1Q::Y => match pauli {
                0 => (0, true),  // X→-X
                1 => (1, false), // Y→Y
                2 => (2, true),  // Z→-Z
                _ => unreachable!(),
            },
            Gate1Q::Z => match pauli {
                0 => (0, true),  // X→-X
                1 => (1, true),  // Y→-Y
                2 => (2, false), // Z→Z
                _ => unreachable!(),
            },
        };
        pauli_code(new_pauli, neg ^ extra_neg)
    }
    (apply_gate_to_pauli(gate, x_img), apply_gate_to_pauli(gate, z_img))
}

/// Compose a sequence of single-qubit gates into a single Clifford state
/// `(x_img, z_img)` by applying each gate in order to the identity state
/// `(X+, Z+)`.
fn simulate_gate_sequence(gates: &[Gate1Q]) -> (u8, u8) {
    let mut x_img = pauli_code(0, false); // X+
    let mut z_img = pauli_code(2, false); // Z+
    for &g in gates {
        let (nx, nz) = apply_1q_to_state(g, x_img, z_img);
        x_img = nx;
        z_img = nz;
    }
    (x_img, z_img)
}

/// Build a lookup table mapping each of the 24 single-qubit Clifford states
/// `(x_img, z_img)` to a minimal gate sequence (at most 4 gates, from
/// {I, S, Sdg, SX, SXdg, X, Z}) that produces it; no two sequences collide.
fn build_clifford_table() -> std::collections::HashMap<(u8, u8), Vec<Gate1Q>> {
    use Gate1Q::*;
    let sequences: &[&[Gate1Q]] = &[
        &[],             // I
        &[X],            // X
        &[X, Z],         // X·Z
        &[Z],            // Z
        &[S, SX, S],     // S·SX·S  (= H up to global phase)
        &[S],            // S
        &[Sdg],          // Sdg
        &[S, X],         // S·X
        &[Sdg, X],       // Sdg·X
        &[Z, SX, S],     // Z·SX·S
        &[SX, S],        // SX·S
        &[S, SX, Z],     // S·SX·Z
        &[Z, SX, Z],     // Z·SX·Z
        &[Z, SX, Z, X],  // Z·SX·Z·X
        &[Z, SXdg],      // Z·SXdg
        &[Z, SX],        // Z·SX
        &[Sdg, SX, S],   // Sdg·SX·S
        &[Sdg, SX, Sdg], // Sdg·SX·Sdg
        &[S, SX, Sdg],   // S·SX·Sdg
        &[S, SXdg, Z],   // S·SXdg·Z
        &[S, SXdg],      // S·SXdg
        &[S, SX],        // S·SX
        &[SX, Sdg],      // SX·Sdg
        &[Z, SX, Sdg],   // Z·SX·Sdg
    ];
    let mut table = std::collections::HashMap::new();
    for seq in sequences {
        let state = simulate_gate_sequence(seq);
        table.insert(state, seq.to_vec());
    }
    table
}

/// Reduce a sequence of single-qubit Clifford gates on one qubit to the
/// minimal equivalent sequence.  Returns an empty vec for the identity.
///
/// The lookup table is built once per thread and cached for subsequent calls.
fn optimize_single_qubit_sequence(gates: &[Gate1Q]) -> Vec<Gate1Q> {
    if gates.is_empty() {
        return vec![];
    }
    let state = simulate_gate_sequence(gates);
    use std::cell::RefCell;
    thread_local! {
        static TABLE: RefCell<Option<std::collections::HashMap<(u8, u8), Vec<Gate1Q>>>> =
            RefCell::new(None);
    }
    TABLE.with(|t| {
        let mut borrow = t.borrow_mut();
        if borrow.is_none() {
            *borrow = Some(build_clifford_table());
        }
        borrow.as_ref().unwrap().get(&state).cloned().unwrap_or_default()
    })
}

/// Reduce a sequence of Clifford gates to a minimal equivalent sequence and
/// return the result as [`TransClifford`] items ready for the .trans output.
///
/// Single-qubit gates per qubit are compressed via the 24-element lookup;
/// a 2-qubit gate flushes and optimizes the pending sequences on its two
/// qubits first. X and Z are Pauli corrections omitted from the output.
/// Splits an accumulated Clifford queue into gates to emit and a trailing single-qubit layer.
///
/// Per-qubit runs of 1Q gates are collapsed by `optimize_single_qubit_sequence` and flushed
/// whenever a 2Q gate touches that qubit. Whatever remains at the end is each qubit's run *after*
/// its last 2Q gate, so the residual is a tensor product of single-qubit Cliffords acting last on
/// their own wires — `U = R · E` with `R` local, needing no commutation or resynthesis.
///
/// Keeping `R` pending is sound for width: a local Clifford maps `Z_q` to a single-qubit Pauli on
/// `q`, so products stay weight 1, merely rotated. Only 2Q gates ever spread support.
fn split_trailing_1q(gates: &[QasmGate], n_qubits: usize) -> (Vec<QasmGate>, Vec<QasmGate>) {
    let mut per_qubit: Vec<Vec<Gate1Q>> = vec![Vec::new(); n_qubits];
    let mut emitted: Vec<QasmGate> = Vec::new();

    fn flush_qubit(qubit: usize, per_qubit: &mut [Vec<Gate1Q>], out: &mut Vec<QasmGate>) {
        let seq = std::mem::take(&mut per_qubit[qubit]);
        if seq.is_empty() {
            return;
        }
        for gate in optimize_single_qubit_sequence(&seq) {
            out.push(QasmGate::Clifford1Q { gate, qubit });
        }
    }

    for gate in gates {
        match gate {
            QasmGate::Clifford1Q { gate: g, qubit } => per_qubit[*qubit].push(*g),
            QasmGate::Clifford2Q { control, target, .. } => {
                flush_qubit(*control, &mut per_qubit, &mut emitted);
                flush_qubit(*target, &mut per_qubit, &mut emitted);
                emitted.push(gate.clone());
            }
            _ => {}
        }
    }

    let mut residual: Vec<QasmGate> = Vec::new();
    for qubit in 0..n_qubits {
        flush_qubit(qubit, &mut per_qubit, &mut residual);
    }
    (emitted, residual)
}

/// Rebuilds the tableau for a pending Clifford sequence.
fn tableau_of(gates: &[QasmGate], n_qubits: usize) -> Tableau {
    let mut tableau = Tableau::new(n_qubits);
    for gate in gates {
        match gate {
            QasmGate::Clifford1Q { gate: g, qubit } => tableau.prepend_1q_correct(*g, *qubit),
            QasmGate::Clifford2Q { gate: g, control, target } => {
                tableau.prepend_2q(*g, *control, *target)
            }
            _ => {}
        }
    }
    tableau
}

fn to_trans_cliffords(gates: &[QasmGate], n_qubits: usize) -> Vec<TransClifford> {
    gates.iter().filter_map(|g| TransClifford::from_qasm_gate(g, n_qubits)).collect()
}

#[cfg(test)]
fn optimize_clifford_sequence(gates: &[QasmGate], n_qubits: usize) -> Vec<TransClifford> {
    let (emitted, residual) = split_trailing_1q(gates, n_qubits);
    let mut all = emitted;
    all.extend(residual);
    to_trans_cliffords(&all, n_qubits)
}

/// Layer occupancy of each emitted product, mirroring the expansion in
/// `Circuit::estimate_num_layers`: a CX spans 2 logical cycles, an S/SX spans 3, and a
/// T or measurement spans 1. Set all four to 1 for an unweighted DAG-depth model.
const LAYER_COST_T: usize = 1;
const LAYER_COST_M: usize = 1;
const LAYER_COST_CX: usize = 2;
const LAYER_COST_S: usize = 3;

/// Predicts the layer each emitted product will land in, mirroring `Circuit::compute_layers`.
///
/// Downstream, `Circuit::gen_deps` makes a product's parents the last product on each of its
/// qubits and `compute_layers` runs Kahn's algorithm over that DAG, so a product's layer is
/// `1 + max(layer of parents)`. Tracking the layer of the last product on each qubit reduces
/// that to an O(|support|) update, letting the transpiler predict layering without the
/// scheduler.
#[derive(Debug, Clone)]
struct LayerModel {
    /// Last layer occupied by a product touching this qubit; 0 = untouched.
    depth: Vec<usize>,
}

impl LayerModel {
    fn new(n_qubits: usize) -> Self {
        LayerModel { depth: vec![0; n_qubits] }
    }

    /// The layer a product on `qubits` would land in, without placing it.
    fn peek(&self, qubits: &[usize]) -> usize {
        qubits.iter().map(|&q| self.depth[q]).max().unwrap_or(0) + 1
    }

    /// Places a product spanning `cost` layers and returns the layer it starts in.
    fn place(&mut self, qubits: &[usize], cost: usize) -> usize {
        let layer = self.peek(qubits);
        for &q in qubits {
            self.depth[q] = layer + cost - 1;
        }
        layer
    }

    /// Deepest layer reached on any qubit so far.
    fn max_depth(&self) -> usize {
        self.depth.iter().copied().max().unwrap_or(0)
    }
}

/// Qubits acted on by a Pauli product ('I' entries are identity).
fn pauli_support(p: &TransPauli) -> Vec<usize> {
    (0..p.ops.len()).filter(|&q| p.ops[q] != 'I').collect()
}

/// Qubits acted on by a Clifford, with its layer occupancy.
fn clifford_support(c: &TransClifford) -> (Vec<usize>, usize) {
    let qubits: Vec<usize> = (0..c.ops.len()).filter(|&q| c.ops[q] != '_').collect();
    let cost = if c.name == "CX" { LAYER_COST_CX } else { LAYER_COST_S };
    (qubits, cost)
}

/// Applies the Cliffords a flush would emit to `layers`, as `flush_clifford_queue` would,
/// returning the qubits they touch.
#[cfg(test)]
fn apply_flushed_cliffords(
    layers: &mut LayerModel, queue: &[QasmGate], n_qubits: usize,
) -> Vec<usize> {
    let mut touched = Vec::new();
    for tc in optimize_clifford_sequence(queue, n_qubits) {
        let (qubits, cost) = clifford_support(&tc);
        layers.place(&qubits, cost);
        touched.extend(qubits);
    }
    touched
}

#[cfg(test)]
fn transpile(n_qubits: usize, gates: &[QasmGate], max_weight: i32) -> Vec<TransItem> {
    transpile_full(n_qubits, gates, max_weight, false)
}

/// Transpiles at a fixed max Pauli-product weight.
///
/// `defer_trailing` holds back each qubit's trailing single-qubit Clifford run at every flush.
/// It is orthogonal to the weight threshold and reduces predicted depth by up to 32%, since
/// S/SX gates span 3 logical cycles apiece and buy no width.
fn transpile_full(
    n_qubits: usize, gates: &[QasmGate], max_weight: i32, defer_trailing: bool,
) -> Vec<TransItem> {
    let mut items = transpile_segmented(n_qubits, gates, &|_| max_weight, defer_trailing);
    items.retain(|i| !matches!(i, TransItem::MaxWeight(_)));
    items
}

/// Transpiles with a weight limit per gate: `weight_at(i)` is the limit (0: none) for
/// `gates[i]`, and the Z measurements appended after the last gate take the limit of
/// `weight_at(gates.len())`. A [`TransItem::MaxWeight`] marker precedes the first T gate
/// or measurement and each one whose limit differs from the one before.
///
/// Changing the limit needs no forced flush: entering a lower limit flushes the Clifford
/// queue at the first T gate that conjugates past it, exactly as a fixed limit would.
fn transpile_segmented(
    n_qubits: usize, gates: &[QasmGate], weight_at: &dyn Fn(usize) -> i32, defer_trailing: bool,
) -> Vec<TransItem> {
    warn_if_no_t(gates);
    let mut state = TranspileState::new(n_qubits, defer_trailing);
    let mut ops: Vec<TransItem> = Vec::new();
    for (gate_idx, gate) in with_appended_measurements(gates, n_qubits).iter().enumerate() {
        state.feed(gate, weight_at(gate_idx.min(gates.len())), &mut ops);
    }
    ops
}

fn warn_if_no_t(gates: &[QasmGate]) {
    if !gates.iter().any(|g| matches!(g, QasmGate::T { .. } | QasmGate::Tdg { .. })) {
        eprintln!("Warning: circuit has no T gates");
    }
}

/// Z-basis measurements for every qubit `gates` does not already measure, in qubit order.
fn appended_measurements(gates: &[QasmGate], n_qubits: usize) -> Vec<QasmGate> {
    let mut measured = vec![false; n_qubits];
    for g in gates {
        if let QasmGate::Measure { qubit } = g {
            measured[*qubit] = true;
        }
    }
    (0..n_qubits).filter(|&q| !measured[q]).map(|q| QasmGate::Measure { qubit: q }).collect()
}

/// `gates` followed by [`appended_measurements`].
fn with_appended_measurements(gates: &[QasmGate], n_qubits: usize) -> Vec<QasmGate> {
    let mut all = gates.to_vec();
    all.extend(appended_measurements(gates, n_qubits));
    all
}

/// Everything the transpiler carries from one gate to the next: the queued Cliffords and
/// their tableau, the last T gate's conjugated weight (for the measurement flush rule),
/// the current weight limit (for markers), and the layering of what has been emitted so far.
///
/// The layering is exactly [`predicted_depth`] of the items emitted, so a search over weight
/// choices can branch on a cloned state and read each branch's depth off `layers` directly.
#[derive(Debug, Clone)]
struct TranspileState {
    n_qubits: usize,
    defer_trailing: bool,
    tableau: Tableau,
    clifford_queue: Vec<QasmGate>,
    last_weight: Option<usize>,
    current_weight: Option<i32>,
    layers: LayerModel,
    /// Flushes so far (forced ones included).
    n_flushes: usize,
    /// Whether to warn about a measurement before any T gate. Off for search branches.
    warn: bool,
}

impl TranspileState {
    fn new(n_qubits: usize, defer_trailing: bool) -> Self {
        TranspileState {
            n_qubits,
            defer_trailing,
            tableau: Tableau::new(n_qubits),
            clifford_queue: Vec::new(),
            last_weight: None,
            current_weight: None,
            layers: LayerModel::new(n_qubits),
            n_flushes: 0,
            warn: true,
        }
    }

    /// Emits the queue and resets the tableau to whatever stays pending.
    ///
    /// With `defer_trailing`, each qubit's trailing single-qubit run is held back rather than
    /// emitted. That layer is local, so deferring it keeps every later product weight 1 while
    /// avoiding S/SX gates that cost 3 logical cycles each and buy no width. The held-back gates
    /// stay queued and merge with the next segment's leading 1Q gates, where
    /// `optimize_single_qubit_sequence` can collapse the combined run.
    fn flush_with(&mut self, defer_trailing: bool, ops: &mut Vec<TransItem>) {
        let n_qubits = self.n_qubits;
        let (emitted, residual) = split_trailing_1q(&self.clifford_queue, n_qubits);
        let mut to_emit = emitted;
        if !defer_trailing {
            to_emit.extend(residual.iter().cloned());
        }
        for c in to_trans_cliffords(&to_emit, n_qubits) {
            let (qubits, cost) = clifford_support(&c);
            self.layers.place(&qubits, cost);
            ops.push(TransItem::Clifford(c));
        }
        self.clifford_queue = if defer_trailing { residual } else { Vec::new() };
        self.tableau = tableau_of(&self.clifford_queue, n_qubits);
        self.n_flushes += 1;
    }

    /// A flush forced at a segment boundary, deferring as the state was configured to.
    fn flush(&mut self, ops: &mut Vec<TransItem>) {
        if !self.clifford_queue.is_empty() {
            let defer = self.defer_trailing;
            self.flush_with(defer, ops);
        }
    }

    /// Whether nothing is queued: the state then depends on its past only through `layers`
    /// and `last_weight`.
    fn is_clean(&self) -> bool {
        self.clifford_queue.is_empty()
    }

    /// Transpiles one gate under weight limit `w` (0: none), appending what it emits.
    fn feed(&mut self, gate: &QasmGate, w: i32, ops: &mut Vec<TransItem>) {
        let n_qubits = self.n_qubits;
        if matches!(gate, QasmGate::T { .. } | QasmGate::Tdg { .. } | QasmGate::Measure { .. }) {
            if self.current_weight != Some(w) {
                self.current_weight = Some(w);
                ops.push(TransItem::MaxWeight(w));
            }
        }
        let effective_max_weight = match self.current_weight.unwrap_or(0) {
            w if w <= 0 => n_qubits + 1,
            w => w as usize,
        };
        match gate {
            QasmGate::Clifford1Q { gate: g, qubit } => {
                self.clifford_queue.push(gate.clone());
                self.tableau.prepend_1q_correct(*g, *qubit);
            }
            QasmGate::Clifford2Q { gate: g, control, target } => {
                self.clifford_queue.push(gate.clone());
                self.tableau.prepend_2q(*g, *control, *target);
            }
            QasmGate::T { qubit } | QasmGate::Tdg { qubit } => {
                // Tdg uses a negative-sign Z Pauli (−Z rotation).
                let negative = matches!(gate, QasmGate::Tdg { .. });
                let pre_pauli = make_z_pauli(n_qubits, *qubit, negative);
                let conjugated = self.tableau.conjugate(&pre_pauli);
                let weight = conjugated.weight();
                self.last_weight = Some(weight);
                let emitted = if weight > effective_max_weight {
                    let defer = self.defer_trailing;
                    self.flush_with(defer, ops);
                    let conjugated =
                        self.tableau.conjugate(&make_z_pauli(n_qubits, *qubit, negative));
                    TransPauli::from_pauli_string(&conjugated, "T")
                } else {
                    TransPauli::from_pauli_string(&conjugated, "T")
                };
                self.layers.place(&pauli_support(&emitted), LAYER_COST_T);
                ops.push(TransItem::Pauli(emitted));
            }
            QasmGate::Measure { qubit } => {
                if self.last_weight.is_none() && self.warn {
                    eprintln!("Warning: measurement on qubit {} before any T gate", qubit);
                }
                let pre_pauli = make_z_pauli(n_qubits, *qubit, false);
                let conjugated = self.tableau.conjugate(&pre_pauli);
                // Static policy flushes only when the preceding T gate's conjugated weight
                // exceeded max_weight; the measurement's own conjugated weight is not checked.
                // The dynamic policy never flushes here: there is no final flush after the loop
                // either, and that is sound because every qubit gets an appended measurement
                // whose Pauli is conjugated through the tableau, so the queued Cliffords' effect
                // is already captured in the measurement basis.
                let should_flush = self.last_weight.map_or(false, |w| w > effective_max_weight);
                let emitted = if should_flush {
                    self.flush_with(false, ops);
                    let fresh_pauli = make_z_pauli(n_qubits, *qubit, false);
                    TransPauli::from_pauli_string(&fresh_pauli, "M")
                } else {
                    TransPauli::from_pauli_string(&conjugated, "M")
                };
                self.layers.place(&pauli_support(&emitted), LAYER_COST_M);
                ops.push(TransItem::Pauli(emitted));
            }
            QasmGate::Barrier => {}
        }
    }
}

fn make_z_pauli(n: usize, q: usize, negative: bool) -> PauliString {
    let mut ps = PauliString::identity(n);
    ps.z_bits[q] = true;
    ps.sign = negative;
    ps
}

/// Predicted depth of a transpiled circuit: the layering `Circuit::compute_layers` will derive
/// from it downstream, with each product charged its logical-cycle span.
fn predicted_depth(items: &[TransItem], n_qubits: usize) -> usize {
    layering(items, n_qubits).max_depth()
}

/// The layering behind [`predicted_depth`].
fn layering(items: &[TransItem], n_qubits: usize) -> LayerModel {
    let mut layers = LayerModel::new(n_qubits);
    for item in items {
        let (qubits, cost) = match item {
            TransItem::Pauli(p) => {
                (pauli_support(p), if p.label == "M" { LAYER_COST_M } else { LAYER_COST_T })
            }
            TransItem::Clifford(c) => clifford_support(c),
            TransItem::MaxWeight(_) => continue,
        };
        layers.place(&qubits, cost);
    }
    layers
}

/// Weight thresholds tried by [`transpile_best`]: 1, and 0 for no limit. With
/// T-failure corrections tracked exactly, the best weight has been one of the two
/// on every circuit measured: intermediate weights leave multi-qubit corrections
/// that the Cliffords still in the circuit must then wait for.
/// Weight 1 is first so that it wins a tie: it schedules faster, single-qubit
/// products being routed by A* rather than Steiner trees.
const CANDIDATE_WEIGHTS: [i32; 2] = [1, 0];

/// Seeds the failure-aware depth is averaged over.
const FAILURE_SEEDS: u64 = 3;

/// The operations of a transpiled circuit as the correction frame sees them, each with
/// the weight limit it runs under: `max_weight` until the first [`TransItem::MaxWeight`]
/// marker, then the marker's.
fn frame_steps(
    items: &[TransItem], max_weight: i32,
) -> Vec<(frame::Kind, Vec<pauliproduct::Operator>, usize)> {
    let mut limit = max_weight.max(0) as usize;
    items.iter().filter_map(|item| frame_step(item, &mut limit)).collect()
}

/// One transpiled item as the correction frame sees it, with the weight limit it runs
/// under. `limit` is the current limit; a [`TransItem::MaxWeight`] marker updates it and
/// gives no step.
fn frame_step(
    item: &TransItem, limit: &mut usize,
) -> Option<(frame::Kind, Vec<pauliproduct::Operator>, usize)> {
    use frame::Kind;
    use pauliproduct::Operator;
    let on = |ops: &[char]| -> Vec<Operator> {
        ops.iter()
            .enumerate()
            .filter(|(_, c)| **c != 'I' && **c != '_')
            .map(|(q, &c)| Operator { qubit: q as u16, basis: c })
            .collect()
    };
    match item {
        TransItem::Pauli(p) => {
            Some((if p.label == "M" { Kind::M } else { Kind::T }, on(&p.ops), *limit))
        }
        TransItem::Clifford(c) => {
            let kind = match c.name.as_str() {
                "CX" => Kind::CX,
                "SX" | "SXdg" => Kind::SX,
                _ => Kind::S,
            };
            Some((kind, on(&c.ops), *limit))
        }
        TransItem::MaxWeight(w) => {
            *limit = (*w).max(0) as usize;
            None
        }
    }
}

/// Predicted depth with T-injection failures, averaged over [`FAILURE_SEEDS`]: the
/// layering of [`predicted_depth`], plus the corrections failures leave, which widen
/// products up to their weight limit or are emitted as gates (see `frame.rs`). Products
/// before any [`TransItem::MaxWeight`] marker take `max_weight`.
fn failure_aware_depth(items: &[TransItem], n_qubits: usize, max_weight: i32) -> f64 {
    let steps = frame_steps(items, max_weight);
    let total: usize = (0..FAILURE_SEEDS)
        .map(|seed| {
            frame::predicted_depth_with_failures(
                steps.iter().map(|(k, o, l)| (*k, &o[..], *l)),
                n_qubits,
                0.5,
                seed,
            )
        })
        .sum();
    total as f64 / FAILURE_SEEDS as f64
}

/// Transpiles at each candidate weight and keeps the one with the lowest predicted depth
/// once T-injection failures are accounted for. A failure owes an S over the failed
/// product's qubits, and how much that costs depends on the weight: wide products
/// leave wide corrections, which Cliffords then have to wait for.
fn transpile_best(n_qubits: usize, gates: &[QasmGate]) -> (Vec<TransItem>, i32) {
    let mut best: Option<(Vec<TransItem>, i32, f64)> = None;
    for max_weight in CANDIDATE_WEIGHTS {
        let items = transpile_full(n_qubits, gates, max_weight, true);
        let plain = predicted_depth(&items, n_qubits);
        let depth = failure_aware_depth(&items, n_qubits, max_weight);
        println!(
            "  candidate max_width {:<3} predicted depth {} ({:.1} with failures)",
            max_weight, plain, depth
        );
        if best.as_ref().is_none_or(|(_, _, d)| depth < *d) {
            best = Some((items, max_weight, depth));
        }
    }
    let (items, weight, depth) = best.expect("at least one candidate");
    println!("Selected max_width {} (predicted depth {:.1} with failures)", weight, depth);
    (items, weight)
}

/// Splits `gates` into contiguous segments of `segment_ts` T gates each (the last may hold
/// fewer). Each boundary falls just before a T gate, so the Cliffords leading up to a
/// segment's first T gate belong to it. Covers every gate; a circuit with no T gates is
/// one segment.
fn segments_by_t_count(gates: &[QasmGate], segment_ts: usize) -> Vec<Range<usize>> {
    let mut starts = vec![0];
    let mut n_ts = 0usize;
    let mut last_t = 0usize;
    for (i, g) in gates.iter().enumerate() {
        if matches!(g, QasmGate::T { .. } | QasmGate::Tdg { .. }) {
            if n_ts > 0 && n_ts % segment_ts == 0 {
                // Start the new segment just after the previous segment's last T gate.
                starts.push(last_t + 1);
            }
            n_ts += 1;
            last_t = i;
        }
    }
    let mut ends: Vec<usize> = starts[1..].to_vec();
    ends.push(gates.len());
    starts.into_iter().zip(ends).map(|(a, b)| a..b).collect()
}

/// Chooses a weight limit for each segment of a circuit.
trait SegmentWeightSelector {
    /// One weight per segment, each from [`CANDIDATE_WEIGHTS`] (0: no limit).
    /// `segments` partition `gates` in order. An implementation may transpile candidate
    /// assignments itself, with [`transpile_with_segment_weights`], and score them with
    /// [`predicted_depth`] or [`failure_aware_depth`].
    fn select(
        &mut self, n_qubits: usize, gates: &[QasmGate], segments: &[Range<usize>],
    ) -> Vec<i32>;

    /// A short description for the log.
    fn name(&self) -> String;
}

/// Placeholder selector: a uniformly random candidate weight per segment, seeded.
struct RandomSelector {
    rng: rand::rngs::StdRng,
    seed: u64,
}

impl RandomSelector {
    fn new(seed: u64) -> Self {
        use rand::SeedableRng;
        RandomSelector { rng: rand::rngs::StdRng::seed_from_u64(seed), seed }
    }
}

impl SegmentWeightSelector for RandomSelector {
    fn select(&mut self, _: usize, _: &[QasmGate], segments: &[Range<usize>]) -> Vec<i32> {
        use rand::seq::SliceRandom;
        segments.iter().map(|_| *CANDIDATE_WEIGHTS.choose(&mut self.rng).unwrap()).collect()
    }

    fn name(&self) -> String {
        format!("random (seed {})", self.seed)
    }
}

/// Transpiles with weight `weights[k]` for every gate in `segments[k]` (with
/// `--defer_trailing`, as under `--auto`). `segments` must partition `gates` in order.
fn transpile_with_segment_weights(
    n_qubits: usize, gates: &[QasmGate], segments: &[Range<usize>], weights: &[i32],
) -> Vec<TransItem> {
    let plan = SegmentPlan {
        windows: segments.to_vec(),
        weights: weights.to_vec(),
        flush_after: vec![false; segments.len()],
        defer_trailing: true,
    };
    transpile_plan(n_qubits, gates, &plan)
}

/// Splits the circuit into segments of `segment_ts` T gates, lets `selector` choose each
/// one's weight limit, and transpiles with them. Returns the items and the first
/// segment's weight, for the file header.
fn transpile_auto_segments(
    n_qubits: usize, gates: &[QasmGate], segment_ts: usize,
    selector: &mut dyn SegmentWeightSelector,
) -> (Vec<TransItem>, i32) {
    let segments = segments_by_t_count(gates, segment_ts);
    let weights = selector.select(n_qubits, gates, &segments);
    assert_eq!(weights.len(), segments.len(), "selector must choose one weight per segment");
    let items = transpile_with_segment_weights(n_qubits, gates, &segments, &weights);
    println!(
        "Segments: {} of up to {} T gates, selector {}",
        segments.len(),
        segment_ts,
        selector.name()
    );
    for (k, (r, w)) in segments.iter().zip(&weights).enumerate() {
        let n_ts = gates[r.clone()]
            .iter()
            .filter(|g| matches!(g, QasmGate::T { .. } | QasmGate::Tdg { .. }))
            .count();
        println!(
            "  segment {:<4} gates {:>8}..{:<8} {:>6} T gates  max_width {}",
            k, r.start, r.end, n_ts, w
        );
    }
    let n_unlimited = weights.iter().filter(|&&w| w == 0).count();
    println!(
        "Selected {} segments at max_width 1, {} at no limit (predicted depth {}, {:.1} with failures)",
        weights.len() - n_unlimited,
        n_unlimited,
        predicted_depth(&items, n_qubits),
        failure_aware_depth(&items, n_qubits, weights[0])
    );
    let header = first_weight(&items).unwrap_or(weights[0]);
    (items, header)
}

/// The weight of the first [`TransItem::MaxWeight`] marker, for the file header.
fn first_weight(items: &[TransItem]) -> Option<i32> {
    items.iter().find_map(|i| if let TransItem::MaxWeight(w) = i { Some(*w) } else { None })
}

fn is_t(g: &QasmGate) -> bool {
    matches!(g, QasmGate::T { .. } | QasmGate::Tdg { .. })
}

/// Weight and boundary choices for a circuit split into windows. Window k runs under
/// `weights[k]`, and at its end the Clifford queue is either flushed or carried into the
/// next window. Carrying across a boundary with the same weight on both sides is exactly
/// as if the boundary were not there, so a run of carried windows is one segment of
/// unlimited length, and segments are as unequal as the choices make them. Carrying into
/// a different weight changes the limit without a forced flush. The last window never
/// flushes: the appended measurements conjugate through whatever is still queued.
#[derive(Debug, Clone, PartialEq)]
struct SegmentPlan {
    /// A partition of the gates, in order.
    windows: Vec<Range<usize>>,
    weights: Vec<i32>,
    flush_after: Vec<bool>,
    defer_trailing: bool,
}

impl SegmentPlan {
    /// One weight everywhere and no forced flushes: the same as [`transpile_full`].
    fn uniform(windows: Vec<Range<usize>>, w: i32, defer_trailing: bool) -> Self {
        let n = windows.len();
        SegmentPlan { windows, weights: vec![w; n], flush_after: vec![false; n], defer_trailing }
    }

    fn validate(&self, n_gates: usize) {
        let n = self.windows.len();
        assert!(n >= 1, "a plan needs at least one window");
        assert_eq!(self.weights.len(), n);
        assert_eq!(self.flush_after.len(), n);
        assert!(!self.flush_after[n - 1], "the last window must not flush");
        assert_eq!(self.windows[0].start, 0);
        assert_eq!(self.windows[n - 1].end, n_gates);
        for w in self.windows.windows(2) {
            assert_eq!(w[0].end, w[1].start, "windows must be contiguous");
        }
    }

    /// Segments as (gate range, weight, how it ends): maximal runs of windows joined by
    /// a carry at the same weight.
    fn segments(&self) -> Vec<(Range<usize>, i32, &'static str)> {
        let mut out: Vec<(Range<usize>, i32, &'static str)> = Vec::new();
        let n = self.windows.len();
        let mut start = 0;
        for k in 0..n {
            let end = if k + 1 == n {
                Some("end")
            } else if self.flush_after[k] {
                Some("flush")
            } else if self.weights[k + 1] != self.weights[k] {
                Some("carry")
            } else {
                None
            };
            if let Some(how) = end {
                out.push((self.windows[start].start..self.windows[k].end, self.weights[k], how));
                start = k + 1;
            }
        }
        out
    }
}

/// Feeds window `r` of `gates` under weight `w`, followed by the appended measurements
/// `tail` if it is the last window.
fn feed_window(
    state: &mut TranspileState, gates: &[QasmGate], r: &Range<usize>, w: i32, is_last: bool,
    tail: &[QasmGate], ops: &mut Vec<TransItem>,
) {
    for g in &gates[r.clone()] {
        state.feed(g, w, ops);
    }
    if is_last {
        for g in tail {
            state.feed(g, w, ops);
        }
    }
}

/// Transpiles under a [`SegmentPlan`].
fn transpile_plan(n_qubits: usize, gates: &[QasmGate], plan: &SegmentPlan) -> Vec<TransItem> {
    plan.validate(gates.len());
    warn_if_no_t(gates);
    let tail = appended_measurements(gates, n_qubits);
    let mut state = TranspileState::new(n_qubits, plan.defer_trailing);
    let mut ops = Vec::new();
    let last = plan.windows.len() - 1;
    for (k, r) in plan.windows.iter().enumerate() {
        feed_window(&mut state, gates, r, plan.weights[k], k == last, &tail, &mut ops);
        if plan.flush_after[k] {
            state.flush(&mut ops);
        }
    }
    ops
}

/// How the DP's windows are laid out.
#[derive(Debug, Clone, Copy, PartialEq, clap::ValueEnum)]
enum WindowMode {
    /// Every window holds `window_ts` T gates (the last may hold fewer).
    Uniform,
    /// Uniform boundaries moved to the nearest T gate at which a global weight-1 transpile
    /// flushes on its own, within half a window, so windows are unequal and a forced flush
    /// there costs a weight-1 segment nothing.
    Adaptive,
    /// The boundaries of both: a finer grid whose search space contains both of theirs.
    Union,
}

/// Gate indices of the T gates at which a global weight-1 transpile flushes on its own.
fn natural_flush_points(n_qubits: usize, gates: &[QasmGate], defer_trailing: bool) -> Vec<usize> {
    let mut state = TranspileState::new(n_qubits, defer_trailing);
    state.warn = false;
    let mut scratch = Vec::new();
    let mut points = Vec::new();
    for (i, g) in gates.iter().enumerate() {
        let before = state.n_flushes;
        state.feed(g, 1, &mut scratch);
        scratch.clear();
        if state.n_flushes > before && is_t(g) {
            points.push(i);
        }
    }
    points
}

fn ranges_from_starts(mut starts: Vec<usize>, n_gates: usize) -> Vec<Range<usize>> {
    starts.sort_unstable();
    starts.dedup();
    starts.retain(|&s| s < n_gates || s == 0);
    let mut ends: Vec<usize> = starts[1..].to_vec();
    ends.push(n_gates);
    starts.into_iter().zip(ends).map(|(a, b)| a..b).collect()
}

/// Windows of about `window_ts` T gates, laid out as `mode` says.
fn dp_windows(
    n_qubits: usize, gates: &[QasmGate], window_ts: usize, mode: WindowMode, defer_trailing: bool,
) -> Vec<Range<usize>> {
    let uniform = segments_by_t_count(gates, window_ts);
    if mode == WindowMode::Uniform {
        return uniform;
    }
    let t_idx: Vec<usize> = (0..gates.len()).filter(|&i| is_t(&gates[i])).collect();
    let t_rank = |i: usize| t_idx.partition_point(|&t| t < i);
    let points = natural_flush_points(n_qubits, gates, defer_trailing);
    let half = window_ts.div_ceil(2);
    let mut adaptive = vec![0];
    for r in &uniform[1..] {
        let b = r.start;
        let k = points.partition_point(|&p| p < b);
        let nearest = [k.checked_sub(1), Some(k)]
            .into_iter()
            .flatten()
            .filter_map(|k| points.get(k).copied())
            .filter(|&p| p > 0)
            .map(|p| (t_rank(p).abs_diff(t_rank(b)), p))
            .filter(|&(d, _)| d <= half)
            .min();
        adaptive.push(nearest.map_or(b, |(_, p)| p));
    }
    let starts = match mode {
        WindowMode::Adaptive => adaptive,
        _ => adaptive.into_iter().chain(uniform.iter().map(|r| r.start)).collect(),
    };
    ranges_from_starts(starts, gates.len())
}

/// Settings for [`transpile_dp`].
#[derive(Debug, Clone)]
struct DpConfig {
    window_ts: usize,
    windows: WindowMode,
    /// States kept per boundary, separately for clean (nothing queued) and carrying states.
    beam: usize,
    /// Final paths re-ranked with the failure model.
    candidates: usize,
    defer_trailing: bool,
    /// T-failure patterns planned against (0: plan without failures).
    fail_samples: usize,
    /// Seed for drawing them.
    plan_seed: u64,
    /// Magic-state supply each sample also waits on, if any.
    magic: Option<MagicModel>,
}

/// Magic-state supply for the DP's failure samples: `n_patches` patches cultivating
/// states as puremagic does, `floor` plus an exponential, with mean 1/`lambda` lcycles.
#[derive(Debug, Clone, Copy)]
struct MagicModel {
    n_patches: usize,
    lambda: f64,
    floor: f64,
}

/// Magic patches in the topology puremagic generates for `n_qubits` data qubits, with
/// magic routing (its -u) or bus routing (its default).
fn default_magic_qubits(n_qubits: usize, magic_routing: bool) -> usize {
    let mut topo = topograph::TopoGraph::new();
    topo.set_topo(n_qubits, &String::new(), &String::new(), &0, magic_routing, 1, false);
    topo.n_magic_qubits
}

/// Probability that a T gate fails, as in the scheduler.
const P_T_FAIL: f64 = 0.5;

/// T-failure outcomes shared by every plan the DP compares: `fail[m][k]` is whether the
/// k-th T gate fails in sample m. The transpiler emits exactly one T product per T gate,
/// in order, so the k-th T product of any plan is the k-th T gate. Sample m draws as
/// [`frame::predicted_depth_with_failures`] does with seed `seed + m`.
///
/// With a [`MagicModel`], `cultivation[m]` holds sample m's cultivation times: one per
/// patch for its first state, then the k-th T gate's patch cultivates for entry
/// `n_patches + k`. Drawn from a separate stream, so adding magic supply leaves the
/// failure outcomes as they were.
struct FailureSamples {
    fail: Vec<Vec<bool>>,
    cultivation: Vec<Vec<usize>>,
    n_patches: usize,
}

impl FailureSamples {
    #[cfg(test)]
    fn draw(n_samples: usize, n_ts: usize, seed: u64) -> Self {
        Self::draw_with_magic(n_samples, n_ts, seed, None)
    }

    fn draw_with_magic(
        n_samples: usize, n_ts: usize, seed: u64, magic: Option<MagicModel>,
    ) -> Self {
        use rand::{Rng, SeedableRng};
        let fail = (0..n_samples as u64)
            .map(|m| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(seed.wrapping_add(m));
                (0..n_ts).map(|_| rng.gen_bool(P_T_FAIL)).collect()
            })
            .collect();
        let (cultivation, n_patches) = match magic {
            None => (Vec::new(), 0),
            Some(mm) => {
                assert!(mm.n_patches > 0, "a magic model needs at least one patch");
                assert!(mm.lambda > 0.0 && mm.floor >= 0.0 && mm.floor < 1.0 / mm.lambda);
                let exp_mean = 1.0 / mm.lambda - mm.floor;
                let c = (0..n_samples as u64)
                    .map(|m| {
                        let mut rng = rand::rngs::StdRng::seed_from_u64(
                            seed.wrapping_add(m) ^ 0x6d61_6769_635f_7374,
                        );
                        (0..mm.n_patches + n_ts)
                            .map(|_| {
                                let u: f64 = rng.gen_range(f64::EPSILON..1.0);
                                (mm.floor - exp_mean * u.ln()).round() as usize
                            })
                            .collect()
                    })
                    .collect();
                (c, mm.n_patches)
            }
        };
        FailureSamples { fail, cultivation, n_patches }
    }

    fn len(&self) -> usize {
        self.fail.len()
    }
}

/// A DP state: the transpiler's state, and per failure sample the correction frame and
/// depths of what has been emitted so far, run through `frame.rs` exactly as the scheduler
/// and [`failure_aware_depth`] run it.
#[derive(Clone)]
struct DpNode {
    st: TranspileState,
    sims: Vec<frame::FailureSim>,
    /// T products emitted so far, indexing [`FailureSamples::fail`].
    n_t: usize,
    /// The weight limit the next frame step runs under, following the markers.
    limit: usize,
}

impl DpNode {
    fn new(st: TranspileState, samples: &FailureSamples) -> Self {
        let n = st.n_qubits;
        let sims = (0..samples.len())
            .map(|m| {
                let mut sim = frame::FailureSim::new(n);
                if samples.n_patches > 0 {
                    let first = &samples.cultivation[m][..samples.n_patches];
                    sim.magic = Some(frame::MagicPool::new(first.iter().copied()));
                }
                sim
            })
            .collect();
        DpNode { st, sims, n_t: 0, limit: 0 }
    }

    /// Runs newly emitted items through every sample's frame.
    fn absorb(&mut self, items: &[TransItem], samples: &FailureSamples) {
        if self.sims.is_empty() {
            return;
        }
        for item in items {
            if let Some((kind, ops, lim)) = frame_step(item, &mut self.limit) {
                let t = (kind == frame::Kind::T).then(|| {
                    self.n_t += 1;
                    self.n_t - 1
                });
                for (m, sim) in self.sims.iter_mut().enumerate() {
                    let fails = t.is_some_and(|k| samples.fail[m][k]);
                    let next = match t {
                        Some(k) if samples.n_patches > 0 => {
                            samples.cultivation[m][samples.n_patches + k]
                        }
                        _ => 0,
                    };
                    sim.step_with_magic(kind, &ops, lim, fails, next);
                }
            }
        }
    }

    /// Rank: total over samples of the predicted depth, then of qubit busy time. Without
    /// samples, the failure-free layering's.
    fn key(&self) -> (usize, usize) {
        if self.sims.is_empty() {
            return dp_key(&self.st);
        }
        self.sims
            .iter()
            .fold((0, 0), |(a, b), s| (a + s.max_depth(), b + s.depth.iter().sum::<usize>()))
    }
}

/// One choice the DP made to reach a state: from state `parent` of the previous boundary,
/// window run at `w`, then flushed or not.
#[derive(Debug, Clone, Copy)]
struct DpStep {
    parent: usize,
    w: i32,
    flush: bool,
}

/// Rank of a state: the predicted depth so far, then total qubit busy time.
fn dp_key(s: &TranspileState) -> (usize, usize) {
    (s.layers.max_depth(), s.layers.depth.iter().sum())
}

/// `a` is at least as good as `b` from here on: the same Cliffords queued (so the same
/// tableau and the same future output), the same last T weight (the measurement flush
/// rule), and every qubit free no later.
///
/// With failure samples, only when no sample owes a correction in either state, since
/// frames with owed corrections are almost never equal; the beam does the rest.
fn dp_dominates(a: &DpNode, b: &DpNode) -> bool {
    let no_worse = |x: &[usize], y: &[usize]| x.iter().zip(y).all(|(p, q)| p <= q);
    a.st.last_weight == b.st.last_weight
        && a.st.clifford_queue == b.st.clifford_queue
        && if a.sims.is_empty() {
            no_worse(&a.st.layers.depth, &b.st.layers.depth)
        } else {
            a.sims.iter().zip(&b.sims).all(|(x, y)| {
                x.frame.open() == 0 && y.frame.open() == 0 && no_worse(&x.depth, &y.depth)
            })
        }
}

/// Drops dominated states and keeps the best `beam` clean and `beam` carrying states.
fn dp_prune(mut cands: Vec<(DpNode, DpStep)>, beam: usize) -> Vec<(DpNode, DpStep)> {
    // Stable: on a tie the earlier candidate (a carry, then weight 1) is kept.
    cands.sort_by_cached_key(|(s, _)| s.key());
    let mut kept: Vec<(DpNode, DpStep)> = Vec::new();
    let (mut n_clean, mut n_dirty) = (0, 0);
    for (s, step) in cands {
        let n = if s.st.is_clean() { &mut n_clean } else { &mut n_dirty };
        if *n >= beam || kept.iter().any(|(k, _)| dp_dominates(k, &s)) {
            continue;
        }
        *n += 1;
        kept.push((s, step));
    }
    kept
}

/// The best final paths of the DP over windows, best first, as plans with their key
/// ([`DpNode::key`]).
///
/// At each window boundary it keeps a set of states, each with the choices that led to
/// it. Every state is extended by the next window at each candidate weight, and then
/// either carries its Clifford queue across the boundary or flushes it there. Each branch
/// is scored on the same failure samples, so plans differ only by their choices.
fn dp_search(
    n_qubits: usize, gates: &[QasmGate], windows: &[Range<usize>], cfg: &DpConfig,
    samples: &FailureSamples,
) -> Vec<(SegmentPlan, (usize, usize))> {
    let tail = appended_measurements(gates, n_qubits);
    let mut root = TranspileState::new(n_qubits, cfg.defer_trailing);
    root.warn = false;
    let mut current: Vec<(DpNode, DpStep)> = vec![(
        DpNode::new(root, samples),
        DpStep { parent: usize::MAX, w: 0, flush: false },
    )];
    // steps[k][i]: how state i after window k was reached.
    let mut steps: Vec<Vec<DpStep>> = Vec::with_capacity(windows.len());
    let mut scratch = Vec::new();
    let last = windows.len() - 1;
    for (k, r) in windows.iter().enumerate() {
        let is_last = k == last;
        let mut cands = Vec::with_capacity(current.len() * 4);
        for (pi, (p, _)) in current.iter().enumerate() {
            for w in CANDIDATE_WEIGHTS {
                let mut s = p.clone();
                feed_window(&mut s.st, gates, r, w, is_last, &tail, &mut scratch);
                s.absorb(&scratch, samples);
                scratch.clear();
                if !is_last && !s.st.is_clean() {
                    let mut f = s.clone();
                    f.st.flush(&mut scratch);
                    f.absorb(&scratch, samples);
                    scratch.clear();
                    cands.push((s, DpStep { parent: pi, w, flush: false }));
                    cands.push((f, DpStep { parent: pi, w, flush: true }));
                } else {
                    cands.push((s, DpStep { parent: pi, w, flush: false }));
                }
            }
        }
        current = dp_prune(cands, cfg.beam);
        steps.push(current.iter().map(|(_, st)| *st).collect());
    }
    // Final states are sorted best first by dp_prune; rebuild each one's plan.
    current
        .iter()
        .enumerate()
        .take(cfg.candidates.max(1))
        .map(|(i, (s, _))| {
            let mut weights = vec![0; windows.len()];
            let mut flush_after = vec![false; windows.len()];
            let mut idx = i;
            for k in (0..windows.len()).rev() {
                let st = steps[k][idx];
                weights[k] = st.w;
                flush_after[k] = st.flush;
                idx = st.parent;
            }
            let plan = SegmentPlan {
                windows: windows.to_vec(),
                weights,
                flush_after,
                defer_trailing: cfg.defer_trailing,
            };
            (plan, s.key())
        })
        .collect()
}

/// Transpiles under `plan` and scores the result as the DP would: its items and the
/// final [`DpNode`] (whose `key` the DP ranks by).
fn score_plan(
    n_qubits: usize, gates: &[QasmGate], plan: &SegmentPlan, samples: &FailureSamples,
) -> (Vec<TransItem>, DpNode) {
    let items = transpile_plan(n_qubits, gates, plan);
    let mut st = TranspileState::new(n_qubits, plan.defer_trailing);
    st.layers = layering(&items, n_qubits);
    let mut node = DpNode::new(st, samples);
    node.absorb(&items, samples);
    (items, node)
}

/// Chooses per-segment weights with [`dp_search`] and transpiles with them. The global
/// weights (every window at one weight, nothing forced) are always candidates too, scored
/// on the same failure samples, so the result is never predicted worse than either.
/// Returns the items, the header weight and the chosen plan.
fn transpile_dp(
    n_qubits: usize, gates: &[QasmGate], cfg: &DpConfig,
) -> (Vec<TransItem>, i32, SegmentPlan) {
    let started = std::time::Instant::now();
    let windows = dp_windows(n_qubits, gates, cfg.window_ts, cfg.windows, cfg.defer_trailing);
    let n_ts = gates.iter().filter(|g| is_t(g)).count();
    let samples =
        FailureSamples::draw_with_magic(cfg.fail_samples, n_ts, cfg.plan_seed, cfg.magic);
    if let Some(mm) = cfg.magic.filter(|_| cfg.fail_samples > 0) {
        println!(
            "Magic supply: {} patches, lambda {}, cultivation floor {} (mean {:.1} lcycles)",
            mm.n_patches,
            mm.lambda,
            mm.floor,
            1.0 / mm.lambda
        );
    }
    println!(
        "DP over {} windows ({:?}, ~{} T gates each, {} T gates), beam {}, defer_trailing {}, {} failure samples (seed {})",
        windows.len(),
        cfg.windows,
        cfg.window_ts,
        n_ts,
        cfg.beam,
        cfg.defer_trailing,
        samples.len(),
        cfg.plan_seed
    );
    let found = dp_search(n_qubits, gates, &windows, cfg, &samples);
    let mut cands: Vec<(String, SegmentPlan, Option<(usize, usize)>)> = Vec::new();
    for (i, (plan, key)) in found.into_iter().enumerate() {
        cands.push((format!("dp #{}", i + 1), plan, Some(key)));
    }
    for w in CANDIDATE_WEIGHTS {
        let plan = SegmentPlan::uniform(windows.clone(), w, cfg.defer_trailing);
        cands.push((format!("global w={}", w), plan, None));
    }
    let m = samples.len().max(1) as f64;
    let mut best: Option<((usize, usize), usize)> = None; // (key, index)
    let mut items_of: Vec<Option<Vec<TransItem>>> = vec![None; cands.len()];
    for (i, (name, plan, dp_key)) in cands.iter().enumerate() {
        let (items, node) = score_plan(n_qubits, gates, plan, &samples);
        let key = node.key();
        if let Some(k) = dp_key {
            assert_eq!(key.0, k.0, "{}: replayed score differs from the DP's", name);
        }
        let segs = plan.segments();
        let n_flush = segs.iter().filter(|s| s.2 == "flush").count();
        let n_w1: usize = segs
            .iter()
            .filter(|s| s.1 == 1)
            .map(|s| gates[s.0.clone()].iter().filter(|g| is_t(g)).count())
            .sum();
        let failures = if node.sims.is_empty() {
            String::new()
        } else {
            let mean = |f: &dyn Fn(&frame::FailureSim) -> usize| {
                node.sims.iter().map(f).sum::<usize>() as f64 / m
            };
            format!(
                " ({:.1} with failures; {:.0} corrections emitted, {:.0} by CX{})",
                key.0 as f64 / m,
                mean(&|s| s.n_emitted),
                mean(&|s| s.n_cx_emitted),
                if samples.n_patches > 0 {
                    format!(", {:.0} lcycles waiting for magic", mean(&|s| {
                        s.magic.as_ref().map_or(0, |p| p.wait)
                    }))
                } else {
                    String::new()
                }
            )
        };
        println!(
            "  candidate {:<12} predicted depth {:>8}{}  {} segments, {} forced flushes, {:.0}% of T gates at weight 1",
            name,
            predicted_depth(&items, n_qubits),
            failures,
            segs.len(),
            n_flush,
            if n_ts > 0 { 100.0 * n_w1 as f64 / n_ts as f64 } else { 0.0 }
        );
        if best.is_none_or(|(bk, _)| key < bk) {
            best = Some((key, i));
        }
        items_of[i] = Some(items);
    }
    let (_, bi) = best.expect("at least one candidate");
    let (name, plan, _) = cands.swap_remove(bi);
    let items = items_of.swap_remove(bi).unwrap();
    println!("Selected {}", name);
    let segs = plan.segments();
    for (k, (r, w, how)) in segs.iter().enumerate().take(40) {
        let ts = gates[r.clone()].iter().filter(|g| is_t(g)).count();
        println!(
            "  segment {:<4} gates {:>8}..{:<8} {:>7} T gates  max_width {}  ends {}",
            k, r.start, r.end, ts, w, how
        );
    }
    if segs.len() > 40 {
        println!("  ... {} more segments", segs.len() - 40);
    }
    println!("Planning took {:.2} s", started.elapsed().as_secs_f64());
    let header = first_weight(&items).unwrap_or(0);
    (items, header, plan)
}

/// Writes the products, after a `# max-weight N` header (0: no limit) that tells the
/// scheduler how far T-failure corrections may widen a product.
fn write_trans(
    output_path: &str, items: &[TransItem], max_weight: i32,
) -> io::Result<(usize, usize)> {
    let file = File::create(output_path)?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "# max-weight {}", max_weight)?;
    let mut n_ts = 0usize;
    let mut n_cliffords = 0usize;
    let mut current = max_weight;

    for item in items {
        match item {
            TransItem::MaxWeight(w) => {
                // The header covers the first segment; write only actual changes.
                if *w != current {
                    writeln!(writer, "{}", item)?;
                    current = *w;
                }
            }
            TransItem::Pauli(p) => {
                writeln!(writer, "{}", p)?;
                if p.label == "T" {
                    n_ts += 1;
                }
            }
            TransItem::Clifford(c) => {
                writeln!(writer, "{}", c)?;
                n_cliffords += 1;
            }
        }
    }

    Ok((n_ts, n_cliffords))
}

fn count_stats(items: &[TransItem]) -> (usize, usize, usize, f64) {
    let n_markers = items.iter().filter(|i| matches!(i, TransItem::MaxWeight(_))).count();
    let n_cliffords = items.iter().filter(|i| matches!(i, TransItem::Clifford(_))).count();
    let pps: Vec<&TransPauli> = items
        .iter()
        .filter_map(|i| {
            if let TransItem::Pauli(p) = i {
                if p.label == "T" { Some(p) } else { None }
            } else {
                None
            }
        })
        .collect();
    let n_pps = pps.len();
    let avg_weight = if n_pps > 0 {
        let tot_weight: usize =
            pps.iter().map(|p| p.ops.iter().filter(|&&c| c != 'I').count()).sum();
        tot_weight as f64 / n_pps as f64
    } else {
        0.0
    };
    (n_cliffords, n_pps, items.len() - n_markers, avg_weight)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    utils::print_banner("transpile");
    let _total_timer = Timer::new("transpilation");

    let input_file = &args.input_file;
    if !input_file.ends_with(".cliffordt.qasm") {
        return Err(format!(
            "Input file must be a .cliffordt.qasm file produced by a Clifford+T compiler in data_processing/, got: {}",
            input_file
        )
        .into());
    }

    println!("Loading compiled circuit from {}", input_file);
    let _load_timer = Timer::new("load circuit");
    let (n_qubits, gates) = parse_qasm(input_file)?;
    drop(_load_timer);

    let tot_gates = gates.iter().filter(|g| !matches!(g, QasmGate::Measure { .. })).count();
    let clifford_gates = gates
        .iter()
        .filter(|g| matches!(g, QasmGate::Clifford1Q { .. } | QasmGate::Clifford2Q { .. }))
        .count();

    println!("Circuit has {} gates on {} qubits", tot_gates, n_qubits);

    let mut gate_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for g in &gates {
        let name = match g {
            QasmGate::Clifford1Q { gate, .. } => format!("{:?}", gate),
            QasmGate::Clifford2Q { gate, .. } => format!("{:?}", gate),
            QasmGate::T { .. } => "T".to_string(),
            QasmGate::Tdg { .. } => "Tdg".to_string(),
            QasmGate::Measure { .. } => "Measure".to_string(),
            QasmGate::Barrier => continue,
        };
        gate_names.insert(name);
    }
    println!("Gate set: {}", gate_names.iter().cloned().collect::<Vec<_>>().join(", "));

    if args.auto {
        println!("Weight selection: auto (lowest failure-aware predicted depth, weight 1 or none)");
    } else if args.auto_segments {
        println!(
            "Weight selection: per segment, {:?} selector, windows of ~{} T gates (weight 1 or none)",
            args.selector, args.window_ts
        );
    } else {
        println!("Weight selection: fixed (max weight {})", args.max_width);
    }

    let _tableau_timer = Timer::new("tableau");
    let (items, weight) = if args.auto {
        transpile_best(n_qubits, &gates)
    } else if args.auto_segments && args.selector == SelectorKind::Random {
        let mut selector = RandomSelector::new(args.seed);
        transpile_auto_segments(n_qubits, &gates, args.window_ts as usize, &mut selector)
    } else if args.auto_segments {
        let cfg = DpConfig {
            window_ts: args.window_ts as usize,
            windows: args.windows,
            beam: args.beam as usize,
            candidates: args.candidates as usize,
            defer_trailing: args.defer_trailing,
            fail_samples: args.fail_samples as usize,
            plan_seed: args.plan_seed,
            magic: (args.magic_lambda > 0.0).then(|| MagicModel {
                n_patches: args
                    .magic_qubits
                    .unwrap_or_else(|| default_magic_qubits(n_qubits, args.magic_routing)),
                lambda: args.magic_lambda,
                floor: args.cultivation_floor,
            }),
        };
        let (items, header, _) = transpile_dp(n_qubits, &gates, &cfg);
        (items, header)
    } else {
        (transpile_full(n_qubits, &gates, args.max_width, args.defer_trailing), args.max_width)
    };
    drop(_tableau_timer);

    let (n_cliffords, n_pps, tot_post, avg_weight) = count_stats(&items);
    let tot_delta = tot_gates as i64 - tot_post as i64;
    let clifford_delta = clifford_gates as i64 - n_cliffords as i64;

    if tot_gates > 0 {
        println!("Circuit length:    {} (before) -> {} (after transpilation)", tot_gates, tot_post);
        println!(
            "  Overall reduction: {} operations removed ({:.1}% reduction)",
            tot_delta,
            100.0 * tot_delta as f64 / tot_gates as f64
        );
    } else {
        println!("  Overall reduction: N/A (empty circuit)");
    }
    println!(
        "  Clifford gates:    {} (before) -> {} (after transpilation)",
        clifford_gates, n_cliffords
    );
    if clifford_gates > 0 {
        println!(
            "  Clifford reduction: {} gates removed ({:.1}% reduction)",
            clifford_delta,
            100.0 * clifford_delta as f64 / clifford_gates as f64
        );
    } else {
        println!("  Clifford reduction: N/A (no Cliffords before transpilation)");
    }
    println!("  Non-Clifford Pauli products: {}", n_pps);
    println!("  Average Pauli product weight: {:.2}", avg_weight);

    let output_stem = if args.output_file.is_empty() {
        let p = Path::new(input_file);
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
        // stem is "foo.cliffordt" — strip the inner extension
        if stem.ends_with(".cliffordt") {
            stem[..stem.len() - ".cliffordt".len()].to_string()
        } else {
            stem.to_string()
        }
    } else {
        args.output_file.clone()
    };
    let output_path = if args.output_file.is_empty() {
        // Auto-selected output must not collide with the .trans<N> sweep artifacts.
        if args.auto {
            format!("{}.transauto", output_stem)
        } else if args.auto_segments {
            format!("{}.transseg", output_stem)
        } else {
            format!("{}.trans{}", output_stem, args.max_width)
        }
    } else {
        args.output_file
    };

    let (n_ts, n_cliffords_written) = write_trans(&output_path, &items, weight)?;
    println!("Wrote transpiled circuit to {}", output_path);
    println!("Wrote {} T gates and {} Cliffords", n_ts, n_cliffords_written);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn write_qasm(lines: &[&str]) -> NamedTempFile {
        let mut f = NamedTempFile::with_suffix(".cliffordt.qasm").unwrap();
        for line in lines {
            writeln!(f, "{}", line).unwrap();
        }
        f
    }

    #[test]
    fn parse_qasm_basic() {
        let f = write_qasm(&[
            "OPENQASM 2.0;",
            "include \"qelib1.inc\";",
            "qreg q[2];",
            "h q[0];",
            "t q[1];",
            "cx q[0], q[1];",
        ]);
        let (n, gates) = parse_qasm(f.path().to_str().unwrap()).unwrap();
        assert_eq!(n, 2);
        assert_eq!(gates.len(), 3);
        assert!(matches!(gates[0], QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: 0 }));
        assert!(matches!(gates[1], QasmGate::T { qubit: 1 }));
        assert!(matches!(
            gates[2],
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 }
        ));
    }

    #[test]
    fn parse_qasm_sdg_tdg() {
        let f = write_qasm(&["qreg q[1];", "sdg q[0];", "tdg q[0];"]);
        let (_, gates) = parse_qasm(f.path().to_str().unwrap()).unwrap();
        assert!(matches!(gates[0], QasmGate::Clifford1Q { gate: Gate1Q::Sdg, qubit: 0 }));
        assert!(matches!(gates[1], QasmGate::Tdg { qubit: 0 }));
    }

    #[test]
    fn make_z_pauli_positive() {
        let p = make_z_pauli(3, 1, false);
        assert_eq!(p.pauli_at(0), 'I');
        assert_eq!(p.pauli_at(1), 'Z');
        assert_eq!(p.pauli_at(2), 'I');
        assert!(!p.sign);
    }

    #[test]
    fn make_z_pauli_negative() {
        let p = make_z_pauli(2, 0, true);
        assert_eq!(p.pauli_at(0), 'Z');
        assert!(p.sign);
    }

    #[test]
    fn trans_pauli_display_t_gate() {
        let ps = PauliString::from_str("+ZII");
        let tp = TransPauli::from_pauli_string(&ps, "T");
        assert_eq!(format!("{}", tp), "+Z__<T>");
    }

    #[test]
    fn trans_pauli_display_measurement() {
        let ps = PauliString::from_str("-IZI");
        let tp = TransPauli::from_pauli_string(&ps, "M");
        assert_eq!(format!("{}", tp), "-_Z_<M>");
    }

    #[test]
    fn trans_clifford_cx_display() {
        let gate = QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 };
        let tc = TransClifford::from_qasm_gate(&gate, 2).unwrap();
        assert_eq!(format!("{}", tc), "+ZX<CX>");
    }

    #[test]
    fn trans_clifford_s_display() {
        let gate = QasmGate::Clifford1Q { gate: Gate1Q::S, qubit: 1 };
        let tc = TransClifford::from_qasm_gate(&gate, 3).unwrap();
        assert_eq!(format!("{}", tc), "+_Z_<S>");
    }

    #[test]
    fn trans_clifford_x_is_dropped() {
        let gate = QasmGate::Clifford1Q { gate: Gate1Q::X, qubit: 0 };
        assert!(TransClifford::from_qasm_gate(&gate, 2).is_none());
    }

    #[test]
    fn trans_clifford_z_is_dropped() {
        let gate = QasmGate::Clifford1Q { gate: Gate1Q::Z, qubit: 0 };
        assert!(TransClifford::from_qasm_gate(&gate, 2).is_none());
    }

    #[test]
    fn transpile_single_t_gate_no_cliffords() {
        let gates = vec![QasmGate::T { qubit: 0 }];
        let items = transpile(2, &gates, 0);
        let t_items: Vec<_> =
            items.iter().filter(|i| matches!(i, TransItem::Pauli(p) if p.label == "T")).collect();
        assert_eq!(t_items.len(), 1);
        if let TransItem::Pauli(p) = &t_items[0] {
            assert_eq!(p.sign, Sign::Plus);
            assert_eq!(p.ops[0], 'Z');
            assert_eq!(p.ops[1], 'I');
        }
    }

    #[test]
    fn transpile_h_then_t_gives_x_pauli() {
        // H maps Z→X, so T (a Z rotation) becomes an X rotation after conjugation.
        let gates =
            vec![QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: 0 }, QasmGate::T { qubit: 0 }];
        let items = transpile(2, &gates, 0);
        let t_items: Vec<_> =
            items.iter().filter(|i| matches!(i, TransItem::Pauli(p) if p.label == "T")).collect();
        assert_eq!(t_items.len(), 1);
        if let TransItem::Pauli(p) = &t_items[0] {
            assert_eq!(p.ops[0], 'X');
        }
    }

    #[test]
    fn transpile_tdg_gives_negative_sign() {
        let gates = vec![QasmGate::Tdg { qubit: 0 }];
        let items = transpile(1, &gates, 0);
        let t_items: Vec<_> =
            items.iter().filter(|i| matches!(i, TransItem::Pauli(p) if p.label == "T")).collect();
        assert_eq!(t_items.len(), 1);
        if let TransItem::Pauli(p) = &t_items[0] {
            assert_eq!(p.sign, Sign::Minus);
            assert_eq!(p.ops[0], 'Z');
        }
    }

    #[test]
    fn transpile_measurements_appended_for_all_qubits() {
        let gates = vec![QasmGate::T { qubit: 0 }];
        let items = transpile(2, &gates, 0);
        let m_items: Vec<_> =
            items.iter().filter(|i| matches!(i, TransItem::Pauli(p) if p.label == "M")).collect();
        assert_eq!(m_items.len(), 2);
    }

    #[test]
    fn transpile_max_weight_1_flushes_cliffords() {
        let gates =
            vec![QasmGate::Clifford1Q { gate: Gate1Q::S, qubit: 0 }, QasmGate::T { qubit: 0 }];
        let items_unlimited = transpile(2, &gates, 0);
        let cliffords_unlimited: Vec<_> =
            items_unlimited.iter().filter(|i| matches!(i, TransItem::Clifford(_))).collect();
        assert_eq!(cliffords_unlimited.len(), 0);
    }

    #[test]
    fn count_stats_basic() {
        let items = vec![
            TransItem::Pauli(TransPauli {
                sign: Sign::Plus,
                ops: vec!['Z', 'I'],
                label: "T".to_string(),
            }),
            TransItem::Pauli(TransPauli {
                sign: Sign::Plus,
                ops: vec!['Z', 'Z'],
                label: "T".to_string(),
            }),
            TransItem::Clifford(TransClifford { ops: vec!['Z', '_'], name: "S".to_string() }),
        ];
        let (n_cliffords, n_paulis, tot, avg_weight) = count_stats(&items);
        assert_eq!(n_cliffords, 1);
        assert_eq!(n_paulis, 2);
        assert_eq!(tot, 3);
        assert!((avg_weight - 1.5).abs() < 1e-9);
    }

    #[test]
    fn count_stats_all_cliffords() {
        let items = vec![
            TransItem::Clifford(TransClifford { ops: vec!['X', '_'], name: "CX".to_string() }),
            TransItem::Clifford(TransClifford { ops: vec!['Z', '_'], name: "S".to_string() }),
        ];
        let (n_cliffords, n_paulis, tot, _avg_weight) = count_stats(&items);
        assert_eq!(n_cliffords, 2);
        assert_eq!(n_paulis, 0);
        assert_eq!(tot, 2);
    }

    #[test]
    fn count_stats_empty() {
        let items: Vec<TransItem> = vec![];
        let (n_cliffords, n_paulis, tot, avg_weight) = count_stats(&items);
        assert_eq!(n_cliffords, 0);
        assert_eq!(n_paulis, 0);
        assert_eq!(tot, 0);
        assert_eq!(avg_weight, 0.0);
    }

    #[test]
    fn make_z_pauli_has_weight_one() {
        let ps = make_z_pauli(4, 2, false);
        assert_eq!(ps.weight(), 1);
    }

    #[test]
    fn make_z_pauli_correct_qubit() {
        let ps = make_z_pauli(4, 1, false);
        assert_eq!(ps.pauli_at(1), 'Z');
        assert_eq!(ps.pauli_at(0), 'I');
        assert_eq!(ps.pauli_at(2), 'I');
    }

    #[test]
    fn parse_qasm_sdg_and_tdg_gates() {
        let f = write_qasm(&["OPENQASM 2.0;", "qreg q[2];", "sdg q[0];", "tdg q[1];"]);
        let (n_qubits, gates) = parse_qasm(f.path().to_str().unwrap()).unwrap();
        assert_eq!(n_qubits, 2);
        assert_eq!(gates.len(), 2);
    }

    #[test]
    fn transpile_sx_gate_produces_clifford() {
        // Clifford gates are only flushed when a T gate's conjugated weight exceeds
        // max_weight. Use a 2-qubit circuit: cx entangles qubits so that T on q[1]
        // has weight 2 (> max_weight=1), triggering a flush of the clifford queue
        // which contains the preceding sx gate.
        let f =
            write_qasm(&["OPENQASM 2.0;", "qreg q[2];", "cx q[0],q[1];", "sx q[0];", "t q[1];"]);
        let (n_qubits, gates) = parse_qasm(f.path().to_str().unwrap()).unwrap();
        let items = transpile(n_qubits, &gates, 1);
        let has_clifford = items.iter().any(|i| matches!(i, TransItem::Clifford(_)));
        assert!(has_clifford, "SX gate should produce a Clifford TransItem");
    }

    #[test]
    fn transpile_two_qubit_circuit_appends_two_measurements() {
        let f = write_qasm(&["OPENQASM 2.0;", "qreg q[2];", "t q[0];"]);
        let (n_qubits, gates) = parse_qasm(f.path().to_str().unwrap()).unwrap();
        let items = transpile(n_qubits, &gates, 0);
        let measurement_count = items
            .iter()
            .filter(|i| matches!(i, TransItem::Pauli(p) if p.label.contains('M')))
            .count();
        assert_eq!(measurement_count, 2, "should append one measurement per qubit");
    }

    #[test]
    fn trans_pauli_display_negative_sign() {
        let ps = make_z_pauli(2, 0, true); // negative
        let tp = TransPauli::from_pauli_string(&ps, "T");
        let s = format!("{}", tp);
        assert!(s.starts_with('-'), "negative pauli should start with '-': {}", s);
    }

    #[test]
    fn trans_clifford_cx_has_two_qubit_paulis() {
        // Clifford gates are only flushed when a T gate's conjugated weight exceeds
        // max_weight. After cx q[0],q[1], Z on q[1] maps to Z_0*Z_1 (weight 2).
        // With max_weight=1, weight 2 > 1 triggers a flush of the clifford queue
        // which contains the CX gate.
        let f = write_qasm(&["OPENQASM 2.0;", "qreg q[2];", "cx q[0],q[1];", "t q[1];"]);
        let (n_qubits, gates) = parse_qasm(f.path().to_str().unwrap()).unwrap();
        let items = transpile(n_qubits, &gates, 1);
        let cx_item = items
            .iter()
            .find(|i| if let TransItem::Clifford(c) = i { c.name == "CX" } else { false });
        assert!(cx_item.is_some(), "CX gate should produce a CX Clifford item");
        if let Some(TransItem::Clifford(c)) = cx_item {
            assert_eq!(c.ops.len(), 2, "CX should have 2 qubit entries");
        }
    }

    // --- Dynamic (layer-aware) flush policy ---

    //fn n_cliffords(items: &[TransItem]) -> usize {
    //    items.iter().filter(|i| matches!(i, TransItem::Clifford(_))).count()
    //}

    /// Reference layer count: rebuilds the qubit-overlap DAG over the emitted stream and runs
    /// Kahn's algorithm, exactly as `Circuit::gen_deps` + `Circuit::compute_layers` do.
    fn layers_via_kahn(items: &[TransItem], n_qubits: usize) -> usize {
        let supports: Vec<Vec<usize>> = items
            .iter()
            .map(|i| match i {
                TransItem::Pauli(p) => pauli_support(p),
                TransItem::Clifford(c) => clifford_support(c).0,
                TransItem::MaxWeight(_) => unreachable!("transpile_full strips markers"),
            })
            .collect();
        let mut parents: Vec<Vec<usize>> = vec![Vec::new(); items.len()];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); items.len()];
        let mut last: Vec<Option<usize>> = vec![None; n_qubits];
        for (id, support) in supports.iter().enumerate() {
            for &q in support {
                if let Some(prev) = last[q] {
                    parents[id].push(prev);
                    children[prev].push(id);
                }
                last[q] = Some(id);
            }
        }
        let mut in_degrees: Vec<usize> = parents.iter().map(|p| p.len()).collect();
        let mut ready: Vec<usize> = (0..items.len()).filter(|&i| in_degrees[i] == 0).collect();
        let mut n_layers = 0;
        while !ready.is_empty() {
            n_layers += 1;
            let mut next = Vec::new();
            for &cur in &ready {
                for &child in &children[cur] {
                    in_degrees[child] -= 1;
                    if in_degrees[child] == 0 {
                        next.push(child);
                    }
                }
            }
            ready = next;
        }
        n_layers
    }

    /// Layer count the `LayerModel` predicts for an emitted stream, at unit cost per product.
    fn layers_via_model(items: &[TransItem], n_qubits: usize) -> usize {
        let mut lm = LayerModel::new(n_qubits);
        let mut max_layer = 0;
        for item in items {
            let support = match item {
                TransItem::Pauli(p) => pauli_support(p),
                TransItem::Clifford(c) => clifford_support(c).0,
                TransItem::MaxWeight(_) => unreachable!("transpile_full strips markers"),
            };
            max_layer = max_layer.max(lm.place(&support, 1));
        }
        max_layer
    }

    #[test]
    fn layer_model_matches_compute_layers() {
        // Correctness anchor: at unit cost the model must reproduce the Kahn layering that
        // Circuit::compute_layers performs downstream on the same emitted stream.
        let gates = vec![
            QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: 0 },
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 },
            QasmGate::T { qubit: 1 },
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 1, target: 2 },
            QasmGate::T { qubit: 2 },
            QasmGate::T { qubit: 0 },
            QasmGate::Clifford1Q { gate: Gate1Q::S, qubit: 3 },
            QasmGate::T { qubit: 3 },
        ];
        for max_width in [0, 1, 2] {
            let items = transpile(4, &gates, max_width);
            assert_eq!(
                layers_via_model(&items, 4),
                layers_via_kahn(&items, 4),
                "model and Kahn layering disagree at max_width {}",
                max_width
            );
        }
    }

    #[test]
    fn layer_model_peek_place_basics() {
        let mut lm = LayerModel::new(4);
        // Disjoint qubits share a layer.
        assert_eq!(lm.place(&[0], 1), 1);
        assert_eq!(lm.place(&[1], 1), 1);
        // Same qubit serialises.
        assert_eq!(lm.place(&[0], 1), 2);
        // peek does not mutate.
        assert_eq!(lm.peek(&[0]), 3);
        assert_eq!(lm.peek(&[0]), 3);
        // A multi-layer product advances depth by its cost.
        let mut lm2 = LayerModel::new(2);
        assert_eq!(lm2.place(&[0, 1], 3), 1);
        assert_eq!(lm2.peek(&[0]), 4, "a 3-layer product should occupy layers 1..=3");
        // An empty support still consumes a layer slot.
        assert_eq!(LayerModel::new(1).peek(&[]), 1);
    }

    /// Depth added to an empty layer model by flushing `queue`.
    fn flush_depth(queue: &[QasmGate], n_qubits: usize) -> usize {
        let mut lm = LayerModel::new(n_qubits);
        apply_flushed_cliffords(&mut lm, queue, n_qubits);
        lm.max_depth()
    }

    #[test]
    fn flush_cost_accounts_for_clifford_parallelism() {
        let one_cx = vec![QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 }];
        let disjoint_cx = vec![
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 },
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 2, target: 3 },
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 4, target: 5 },
        ];
        assert_eq!(flush_depth(&one_cx, 8), LAYER_COST_CX);
        assert_eq!(
            flush_depth(&disjoint_cx, 8),
            LAYER_COST_CX,
            "CX gates on disjoint qubits run in parallel and must not be charged cumulatively"
        );
    }

    #[test]
    fn flush_cost_serialises_overlapping_cliffords() {
        // Two CX gates sharing a qubit cannot run in parallel, so they cost twice as much.
        let chained = vec![
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 },
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 1, target: 2 },
        ];
        assert_eq!(flush_depth(&chained, 4), 2 * LAYER_COST_CX);
    }

    /// Compares two tableaus by their action on every basis Pauli, ignoring sign. Signs are
    /// discarded downstream (`PauliProduct::set_from_str` skips the sign character) and X/Y/Z
    /// gates are never emitted, being tracked in the Pauli frame.
    fn same_up_to_sign(a: &Tableau, b: &Tableau, n: usize) -> bool {
        (0..n).all(|q| {
            [false, true].iter().all(|&use_x| {
                let mut p = PauliString::identity(n);
                if use_x {
                    p.x_bits[q] = true;
                } else {
                    p.z_bits[q] = true;
                }
                let (ia, ib) = (a.conjugate(&p), b.conjugate(&p));
                ia.x_bits == ib.x_bits && ia.z_bits == ib.z_bits
            })
        })
    }

    #[test]
    fn predicted_depth_matches_kahn_when_every_product_spans_one_layer() {
        // T and M products span a single layer each, so with no Cliffords emitted the scorer must
        // agree exactly with the Kahn layering the model is validated against.
        let gates =
            vec![QasmGate::T { qubit: 0 }, QasmGate::T { qubit: 1 }, QasmGate::T { qubit: 0 }];
        let items = transpile_full(2, &gates, 0, false);
        assert!(items.iter().all(|i| matches!(i, TransItem::Pauli(_))));
        assert_eq!(predicted_depth(&items, 2), layers_via_kahn(&items, 2));
    }

    #[test]
    fn predicted_depth_charges_cliffords_their_full_span() {
        // A CX spans 2 logical cycles and an S/SX 3, so an emitted Clifford must cost more than
        // the single layer a unit-cost layering would assign it.
        let gates = vec![
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 },
            QasmGate::T { qubit: 1 },
        ];
        let items = transpile_full(2, &gates, 1, false);
        assert!(items.iter().any(|i| matches!(i, TransItem::Clifford(_))));
        assert!(predicted_depth(&items, 2) > layers_via_kahn(&items, 2));
    }

    #[test]
    fn transpile_best_never_loses_to_any_candidate() {
        // Selection is by failure-aware predicted depth, so the chosen transpilation is at least
        // as shallow by it as every candidate weight, including 0, the never-flush policy.
        let mut gates = vec![QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 }];
        for _ in 0..8 {
            gates.push(QasmGate::T { qubit: 1 });
        }
        let (best, bw) = transpile_best(2, &gates);
        let best_depth = failure_aware_depth(&best, 2, bw);
        for w in CANDIDATE_WEIGHTS {
            let candidate = transpile_full(2, &gates, w, true);
            assert!(
                best_depth <= failure_aware_depth(&candidate, 2, w),
                "lost to max_width {}",
                w
            );
        }
    }

    #[test]
    fn transpile_best_picks_weight_one_on_a_tie() {
        // T gates alone, one per qubit: every weight transpiles them the same.
        let gates: Vec<QasmGate> = (0..4).map(|q| QasmGate::T { qubit: q }).collect();
        let (_, w) = transpile_best(4, &gates);
        assert_eq!(w, 1);
    }

    #[test]
    fn trailing_deferral_does_not_change_product_count() {
        // Deferring the trailing single-qubit layer changes which Cliffords are emitted, never
        // how many T products or measurements the circuit has.
        let mut gates = vec![QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 }];
        for _ in 0..8 {
            gates.push(QasmGate::T { qubit: 0 });
            gates.push(QasmGate::T { qubit: 1 });
        }
        let paulis =
            |items: &[TransItem]| items.iter().filter(|i| matches!(i, TransItem::Pauli(_))).count();
        assert_eq!(
            paulis(&transpile_full(2, &gates, 1, true)),
            paulis(&transpile_full(2, &gates, 1, false))
        );
    }

    #[test]
    fn split_trailing_1q_preserves_the_clifford() {
        // U = R · E: emitting E and keeping R pending must act exactly as the original queue.
        let queue = vec![
            QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: 0 },
            QasmGate::Clifford1Q { gate: Gate1Q::S, qubit: 1 },
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 },
            QasmGate::Clifford1Q { gate: Gate1Q::SX, qubit: 2 },
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 1, target: 2 },
            QasmGate::Clifford1Q { gate: Gate1Q::Sdg, qubit: 1 },
            QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: 2 },
        ];
        let (emitted, residual) = split_trailing_1q(&queue, 3);
        let mut recombined = emitted.clone();
        recombined.extend(residual.iter().cloned());
        assert!(
            same_up_to_sign(&tableau_of(&recombined, 3), &tableau_of(&queue, 3), 3),
            "split must preserve the accumulated Clifford"
        );
    }

    #[test]
    fn split_trailing_1q_residual_is_local() {
        // The residual must be a tensor product of single-qubit Cliffords: at most one wire each,
        // no 2Q gates. That is what keeps later products weight 1.
        let queue = vec![
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 },
            QasmGate::Clifford1Q { gate: Gate1Q::S, qubit: 0 },
            QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: 1 },
            QasmGate::Clifford1Q { gate: Gate1Q::SX, qubit: 2 },
        ];
        let (_, residual) = split_trailing_1q(&queue, 3);
        assert!(!residual.is_empty());
        assert!(residual.iter().all(|g| matches!(g, QasmGate::Clifford1Q { .. })));
    }

    #[test]
    fn local_residual_keeps_products_weight_one() {
        // Every product conjugated through a purely single-qubit tableau stays weight 1.
        let queue = vec![
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 },
            QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: 0 },
            QasmGate::Clifford1Q { gate: Gate1Q::S, qubit: 1 },
            QasmGate::Clifford1Q { gate: Gate1Q::SX, qubit: 2 },
        ];
        let (_, residual) = split_trailing_1q(&queue, 3);
        let tab = tableau_of(&residual, 3);
        for q in 0..3 {
            assert_eq!(
                tab.conjugate(&make_z_pauli(3, q, false)).weight(),
                1,
                "a local residual must not spread support on qubit {}",
                q
            );
        }
    }

    /// A seeded random circuit of H/S/CX/T gates on `n` qubits, entangling enough that
    /// weight 1 and no limit transpile it differently.
    fn random_circuit(n: usize, n_gates: usize, seed: u64) -> Vec<QasmGate> {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n_gates)
            .map(|_| {
                let q = rng.gen_range(0..n);
                match rng.gen_range(0..4) {
                    0 => QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: q },
                    1 => QasmGate::Clifford1Q { gate: Gate1Q::S, qubit: q },
                    2 => {
                        let t = (q + rng.gen_range(1..n)) % n;
                        QasmGate::Clifford2Q { gate: Gate2Q::CX, control: q, target: t }
                    }
                    _ => QasmGate::T { qubit: q },
                }
            })
            .collect()
    }

    fn is_t(g: &QasmGate) -> bool {
        matches!(g, QasmGate::T { .. } | QasmGate::Tdg { .. })
    }

    fn without_markers(items: &[TransItem]) -> Vec<String> {
        items
            .iter()
            .filter(|i| !matches!(i, TransItem::MaxWeight(_)))
            .map(|i| i.to_string())
            .collect()
    }

    #[test]
    fn segments_partition_the_gates_by_t_count() {
        let gates = random_circuit(4, 200, 1);
        let n_ts = gates.iter().filter(|g| is_t(g)).count();
        for segment_ts in [1, 3, 7, n_ts, n_ts + 5] {
            let segs = segments_by_t_count(&gates, segment_ts);
            assert_eq!(segs.first().unwrap().start, 0);
            assert_eq!(segs.last().unwrap().end, gates.len());
            for w in segs.windows(2) {
                assert_eq!(w[0].end, w[1].start, "segments must be contiguous");
            }
            assert_eq!(segs.len(), n_ts.div_ceil(segment_ts).max(1));
            for (k, r) in segs.iter().enumerate() {
                let ts = gates[r.clone()].iter().filter(|g| is_t(g)).count();
                if k + 1 < segs.len() {
                    assert_eq!(ts, segment_ts, "segment {} at segment_ts {}", k, segment_ts);
                    // Each boundary falls just after a T gate.
                    assert!(is_t(&gates[r.end - 1]));
                } else {
                    assert!(ts >= 1 && ts <= segment_ts);
                }
            }
        }
    }

    #[test]
    fn segments_of_a_circuit_without_t_gates_is_one_segment() {
        let gates = vec![QasmGate::Clifford1Q { gate: Gate1Q::H, qubit: 0 }];
        assert_eq!(segments_by_t_count(&gates, 4), vec![0..1]);
    }

    #[test]
    fn uniform_segment_weights_match_a_fixed_weight() {
        for seed in 0..5 {
            let gates = random_circuit(5, 150, seed);
            let segs = segments_by_t_count(&gates, 4);
            for w in CANDIDATE_WEIGHTS {
                let seg = transpile_with_segment_weights(5, &gates, &segs, &vec![w; segs.len()]);
                let fixed = transpile_full(5, &gates, w, true);
                assert_eq!(without_markers(&seg), without_markers(&fixed), "seed {} w {}", seed, w);
                // One marker: the limit never changes.
                assert_eq!(seg.iter().filter(|i| matches!(i, TransItem::MaxWeight(_))).count(), 1);
            }
        }
    }

    #[test]
    fn mixed_segment_weights_hold_t_products_to_their_segment_limit() {
        for seed in 0..5 {
            let gates = random_circuit(5, 200, seed);
            let segs = segments_by_t_count(&gates, 3);
            let weights: Vec<i32> =
                (0..segs.len()).map(|k| if k % 2 == 0 { 1 } else { 0 }).collect();
            let items = transpile_with_segment_weights(5, &gates, &segs, &weights);
            let mut limit = None;
            let mut markers = Vec::new();
            let mut n_ts = 0;
            for item in &items {
                match item {
                    TransItem::MaxWeight(w) => {
                        limit = Some(*w);
                        markers.push(*w);
                    }
                    TransItem::Pauli(p) if p.label == "T" => {
                        n_ts += 1;
                        let w = pauli_support(p).len();
                        assert!(limit.is_some(), "a T product before any marker");
                        if limit == Some(1) {
                            assert_eq!(w, 1, "seed {}: weight-{} T in a weight-1 segment", seed, w);
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(n_ts, gates.iter().filter(|g| is_t(g)).count());
            // Markers alternate, one per segment (the measurements share the last one's).
            assert_eq!(markers, weights, "seed {}", seed);
        }
    }

    #[test]
    fn written_directives_mark_only_changes_of_limit() {
        let gates = random_circuit(4, 120, 3);
        let segs = segments_by_t_count(&gates, 5);
        assert!(segs.len() >= 3);
        let directives = |items: &[TransItem], header: i32| {
            let f = NamedTempFile::new().unwrap();
            let path = f.path().to_string_lossy().to_string();
            write_trans(&path, items, header).unwrap();
            std::fs::read_to_string(&path)
                .unwrap()
                .lines()
                .filter(|l| l.starts_with("# max-weight"))
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
        };
        let uniform = transpile_with_segment_weights(4, &gates, &segs, &vec![1; segs.len()]);
        assert_eq!(directives(&uniform, 1), vec!["# max-weight 1"]);
        let mut weights = vec![1; segs.len()];
        weights[1] = 0;
        let mixed = transpile_with_segment_weights(4, &gates, &segs, &weights);
        assert_eq!(directives(&mixed, 1), vec![
            "# max-weight 1",
            "# max-weight 0",
            "# max-weight 1"
        ]);
    }

    #[test]
    fn random_selector_is_reproducible_and_picks_candidates() {
        let gates = random_circuit(4, 300, 2);
        let segs = segments_by_t_count(&gates, 2);
        let a = RandomSelector::new(7).select(4, &gates, &segs);
        let b = RandomSelector::new(7).select(4, &gates, &segs);
        assert_eq!(a, b);
        assert_eq!(a.len(), segs.len());
        assert!(a.iter().all(|w| CANDIDATE_WEIGHTS.contains(w)));
        // Over this many segments a fair coin picks both.
        assert!(a.contains(&1) && a.contains(&0));
    }

    #[test]
    fn failure_aware_depth_reads_limits_from_markers() {
        // Markers override the default weight passed in, so the default does not matter
        // once the first marker precedes every product.
        let gates = random_circuit(5, 200, 4);
        let segs = segments_by_t_count(&gates, 4);
        let weights: Vec<i32> = (0..segs.len()).map(|k| if k % 2 == 0 { 0 } else { 1 }).collect();
        let items = transpile_with_segment_weights(5, &gates, &segs, &weights);
        assert_eq!(failure_aware_depth(&items, 5, 0), failure_aware_depth(&items, 5, 1));
    }

    fn dp_cfg(beam: usize, defer_trailing: bool) -> DpConfig {
        DpConfig {
            window_ts: 1,
            windows: WindowMode::Uniform,
            beam,
            candidates: 1,
            defer_trailing,
            fail_samples: 0,
            plan_seed: 29,
            magic: None,
        }
    }

    fn counts(items: &[TransItem]) -> (usize, usize) {
        let n = |l: &str| {
            items.iter().filter(|i| matches!(i, TransItem::Pauli(p) if p.label == l)).count()
        };
        (n("T"), n("M"))
    }

    #[test]
    fn one_unlimited_segment_reproduces_a_fixed_weight() {
        // One window over the whole circuit, or many windows carried at one weight (a single
        // segment of unlimited length), is exactly the fixed-weight transpile, markers and all.
        for seed in 0..6 {
            let gates = random_circuit(5, 160, seed);
            for defer in [false, true] {
                for w in CANDIDATE_WEIGHTS {
                    let reference = transpile_segmented(5, &gates, &|_| w, defer);
                    let one = SegmentPlan::uniform(vec![0..gates.len()], w, defer);
                    assert_eq!(
                        transpile_plan(5, &gates, &one).iter().map(|i| i.to_string()).collect::<Vec<_>>(),
                        reference.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
                        "seed {} w {} defer {}", seed, w, defer
                    );
                    let many = SegmentPlan::uniform(segments_by_t_count(&gates, 3), w, defer);
                    assert_eq!(
                        without_markers(&transpile_plan(5, &gates, &many)),
                        without_markers(&transpile_full(5, &gates, w, defer)),
                        "seed {} w {} defer {}", seed, w, defer
                    );
                }
            }
        }
    }

    #[test]
    fn carried_plans_match_per_gate_weights() {
        // The plan path behind --selector random equals per-gate weights with no forced flush.
        let gates = random_circuit(5, 200, 9);
        let segs = segments_by_t_count(&gates, 4);
        let weights: Vec<i32> = (0..segs.len()).map(|k| [1, 0, 0][k % 3]).collect();
        let plan_items = transpile_with_segment_weights(5, &gates, &segs, &weights);
        let weight_at = |i: usize| weights[segs.partition_point(|r| r.start <= i).saturating_sub(1)];
        let direct = transpile_segmented(5, &gates, &weight_at, true);
        assert_eq!(
            plan_items.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
            direct.iter().map(|i| i.to_string()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn flushing_a_clean_state_does_nothing() {
        let mut st = TranspileState::new(3, false);
        let mut ops = Vec::new();
        st.flush(&mut ops);
        assert!(ops.is_empty());
        assert_eq!(st.layers.max_depth(), 0);
        assert_eq!(st.n_flushes, 0);
    }

    #[test]
    #[should_panic(expected = "last window must not flush")]
    fn the_last_window_may_not_flush() {
        let gates = random_circuit(3, 30, 1);
        let mut plan = SegmentPlan::uniform(vec![0..gates.len()], 1, false);
        plan.flush_after[0] = true;
        transpile_plan(3, &gates, &plan);
    }

    /// Every plan over `windows`: each window at each weight, each inner boundary carried
    /// or flushed.
    fn all_plans(windows: &[Range<usize>], defer: bool) -> Vec<SegmentPlan> {
        let n = windows.len();
        let mut plans = Vec::new();
        for wbits in 0..(1u32 << n) {
            for fbits in 0..(1u32 << (n - 1)) {
                plans.push(SegmentPlan {
                    windows: windows.to_vec(),
                    weights: (0..n).map(|k| CANDIDATE_WEIGHTS[((wbits >> k) & 1) as usize]).collect(),
                    flush_after: (0..n).map(|k| k + 1 < n && (fbits >> k) & 1 == 1).collect(),
                    defer_trailing: defer,
                });
            }
        }
        plans
    }

    #[test]
    fn dp_with_a_wide_beam_matches_brute_force() {
        for seed in 0..8 {
            let gates = random_circuit(5, 140, seed);
            let n_ts = gates.iter().filter(|g| is_t(g)).count();
            let windows = segments_by_t_count(&gates, n_ts.div_ceil(4));
            assert!(windows.len() <= 4);
            for defer in [false, true] {
                let brute = all_plans(&windows, defer)
                    .iter()
                    .map(|p| predicted_depth(&transpile_plan(5, &gates, p), 5))
                    .min()
                    .unwrap();
                let (plan, depth) =
                    dp_search(5, &gates, &windows, &dp_cfg(1 << 12, defer), &no_samples()).remove(0);
                let depth = depth.0;
                assert_eq!(depth, brute, "seed {} defer {}", seed, defer);
                assert_eq!(predicted_depth(&transpile_plan(5, &gates, &plan), 5), depth);
            }
        }
    }

    #[test]
    fn dp_is_never_deeper_than_a_global_weight_and_keeps_every_product() {
        for seed in 0..6 {
            let gates = random_circuit(6, 300, seed);
            for windows in [WindowMode::Uniform, WindowMode::Adaptive, WindowMode::Union] {
                let cfg = DpConfig { window_ts: 5, windows, ..dp_cfg(4, false) };
                let (items, _, plan) = transpile_dp(6, &gates, &cfg);
                let depth = predicted_depth(&items, 6);
                for w in CANDIDATE_WEIGHTS {
                    let global = transpile_full(6, &gates, w, false);
                    assert!(depth <= predicted_depth(&global, 6), "seed {} {:?} w {}", seed, windows, w);
                    assert_eq!(counts(&items), counts(&global));
                }
                assert!(!plan.flush_after[plan.flush_after.len() - 1]);
                let replay = transpile_plan(6, &gates, &plan);
                assert_eq!(
                    items.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
                    replay.iter().map(|i| i.to_string()).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn adaptive_windows_partition_the_gates_at_natural_flushes() {
        for seed in 0..4 {
            let gates = random_circuit(6, 400, seed);
            let uniform = dp_windows(6, &gates, 6, WindowMode::Uniform, false);
            let adaptive = dp_windows(6, &gates, 6, WindowMode::Adaptive, false);
            let union = dp_windows(6, &gates, 6, WindowMode::Union, false);
            let points = natural_flush_points(6, &gates, false);
            for ws in [&uniform, &adaptive, &union] {
                assert_eq!(ws[0].start, 0);
                assert_eq!(ws.last().unwrap().end, gates.len());
                assert!(ws.windows(2).all(|p| p[0].end == p[1].start && p[0].start < p[0].end));
            }
            // Every adaptive boundary is a natural flush point or a uniform boundary.
            for r in &adaptive[1..] {
                assert!(points.contains(&r.start) || uniform.iter().any(|u| u.start == r.start));
            }
            // The union holds both grids' boundaries.
            for r in uniform.iter().chain(&adaptive) {
                assert!(union.iter().any(|u| u.start == r.start));
            }
        }
    }

    #[test]
    fn natural_flush_points_are_where_weight_one_flushes() {
        // CX then T on the target: the T conjugates to weight 2, so weight 1 flushes there.
        let gates = vec![
            QasmGate::T { qubit: 0 },
            QasmGate::Clifford2Q { gate: Gate2Q::CX, control: 0, target: 1 },
            QasmGate::T { qubit: 1 },
        ];
        assert_eq!(natural_flush_points(2, &gates, false), vec![2]);
    }

    #[test]
    fn plan_segments_join_carried_windows_of_one_weight() {
        let plan = SegmentPlan {
            windows: vec![0..2, 2..4, 4..6, 6..8],
            weights: vec![0, 0, 1, 1],
            flush_after: vec![false, false, true, false],
            defer_trailing: false,
        };
        assert_eq!(
            plan.segments(),
            vec![(0..4, 0, "carry"), (4..6, 1, "flush"), (6..8, 1, "end")]
        );
    }

    fn no_samples() -> FailureSamples {
        FailureSamples { fail: Vec::new(), cultivation: Vec::new(), n_patches: 0 }
    }

    #[test]
    fn samples_that_never_fail_reproduce_the_failure_free_dp() {
        // With every T gate succeeding, each sample's frame stays empty and its depths are
        // the failure-free layering, so the DP keeps the same states and picks the same plan.
        for seed in 0..6 {
            let gates = random_circuit(5, 220, seed);
            let n_ts = gates.iter().filter(|g| is_t(g)).count();
            let windows = segments_by_t_count(&gates, 3);
            for defer in [false, true] {
                for beam in [1, 3, 8] {
                    let cfg = dp_cfg(beam, defer);
                    let plain = dp_search(5, &gates, &windows, &cfg, &no_samples());
                    let never = FailureSamples { fail: vec![vec![false; n_ts]; 3], cultivation: Vec::new(), n_patches: 0 };
                    let with = dp_search(5, &gates, &windows, &cfg, &never);
                    assert_eq!(plain[0].0, with[0].0, "seed {} defer {} beam {}", seed, defer, beam);
                    assert_eq!(3 * plain[0].1.0, with[0].1.0);
                }
            }
        }
    }

    #[test]
    fn the_dp_scores_plans_as_failure_aware_depth_does() {
        // Sample m is predicted_depth_with_failures with seed plan_seed + m, markers and all.
        let gates = random_circuit(6, 300, 5);
        let n_ts = gates.iter().filter(|g| is_t(g)).count();
        let segs = segments_by_t_count(&gates, 4);
        let plan = SegmentPlan {
            windows: segs.clone(),
            weights: (0..segs.len()).map(|k| [0, 1][k % 2]).collect(),
            flush_after: (0..segs.len()).map(|k| k % 3 == 1 && k + 1 < segs.len()).collect(),
            defer_trailing: false,
        };
        let samples = FailureSamples::draw(4, n_ts, 17);
        let (items, node) = score_plan(6, &gates, &plan, &samples);
        let steps = frame_steps(&items, first_weight(&items).unwrap());
        for (m, sim) in node.sims.iter().enumerate() {
            let reference = frame::predicted_depth_with_failures(
                steps.iter().map(|(k, o, l)| (*k, &o[..], *l)),
                6,
                P_T_FAIL,
                17 + m as u64,
            );
            assert_eq!(sim.max_depth(), reference, "sample {}", m);
        }
    }

    #[test]
    fn planning_is_deterministic_for_a_seed() {
        let gates = random_circuit(6, 400, 3);
        let cfg = DpConfig { window_ts: 4, fail_samples: 4, ..dp_cfg(6, false) };
        let a = transpile_dp(6, &gates, &cfg).2;
        let b = transpile_dp(6, &gates, &cfg).2;
        assert_eq!(a, b);
    }

    #[test]
    fn the_failure_aware_dp_is_never_worse_than_a_global_weight_on_its_samples() {
        for seed in 0..5 {
            let gates = random_circuit(6, 300, seed);
            let n_ts = gates.iter().filter(|g| is_t(g)).count();
            for defer in [false, true] {
                let cfg = DpConfig {
                    window_ts: 4,
                    windows: WindowMode::Adaptive,
                    fail_samples: 4,
                    ..dp_cfg(4, defer)
                };
                let samples = FailureSamples::draw(4, n_ts, cfg.plan_seed);
                let (_, _, plan) = transpile_dp(6, &gates, &cfg);
                let chosen = score_plan(6, &gates, &plan, &samples).1.key();
                for w in CANDIDATE_WEIGHTS {
                    let global = SegmentPlan::uniform(plan.windows.clone(), w, defer);
                    assert!(chosen <= score_plan(6, &gates, &global, &samples).1.key());
                }
            }
        }
    }
}
