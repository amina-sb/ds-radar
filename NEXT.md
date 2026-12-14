# Next project

`ds-radar` 0.1.0 completes its MVP and `backtest-audit` is in its post-MVP
stage (compiled core). Three candidates for the next project. Status: **awaiting a decision**; the chosen one will
be recorded here as `Approved: <repo name>` once its repository exists.

## 1. `lob-engine` - C++20 limit order book and matching engine

**Pitch.** A single-instrument limit order book with price-time priority
matching (limit, market, IOC, cancel, modify), driven by a compact binary
message format and replayable from recorded order flow. Python bindings
(nanobind) let a researcher replay a day of messages, query depth and queue
position at any event, and test execution logic against a realistic book
instead of bar data. Users: anyone doing market-microstructure research or
building an execution simulator who wants exact queue dynamics without a
vendor engine.

**Why it fits.** Core quant-developer and trading-systems material: data
structure choices for the book (intrusive lists per level, flat price arrays
vs. maps), cache behaviour, latency measured as percentiles, and correctness
tested against a simple reference implementation. Pairs naturally with
`backtest-audit` (realistic fills for the cost stage).

**MVP.** Book + matching engine with invariants checked in debug builds;
GoogleTest suite incl. randomised differential tests against a naive
reference book; message parser and replayer; nanobind module with a NumPy
event log; throughput and p50/p99 latency benchmarks (Google Benchmark) on
synthetic order flow, measured and reported as such; CMake presets with
ASan/UBSan, clang-format, CI.

## 2. `bluff` - Rust CFR solver that learns when to bluff

**Pitch.** Counterfactual regret minimisation (CFR, CFR+, external-sampling
MCCFR) for small poker games - Kuhn and Leduc hold'em - with an exact
best-response calculator to measure exploitability. It shows *how* a
strategy learns to bluff: Kuhn poker's equilibrium has a closed-form
family (bet a Jack with probability alpha in [0, 1/3], a King with 3*alpha),
so the solver can be checked against theory, and the bluffing frequencies
can be plotted as they converge. Python bindings (PyO3 + maturin) for
analysis. Users: students and researchers learning game-theoretic RL, and
anyone wanting a small, verified CFR reference.

**Why it fits.** AI/ML meets quant: regret minimisation, Nash equilibria and
exploitability are the language of trading-firm game-theory interviews, and
Rust shows systems skill (game trees as arenas, parallel MCCFR with rayon).

**MVP.** Game trait + Kuhn and Leduc implementations; vanilla CFR, CFR+ and
MCCFR; exact best response and exploitability; tests against Kuhn's
closed-form game value (-1/18 for the first player) and equilibrium
constraints; convergence benchmarks; clippy/rustfmt, CI; Python wheel with a
notebook-free example script.

## 3. `agent-replay` - TypeScript record/replay and diffing for LLM agents

**Pitch.** LLM agents are hard to test because every run calls a model and
real tools. `agent-replay` wraps any OpenAI-compatible HTTP client and the
agent's tool functions, records a run as a versioned trace file (messages,
tool calls, arguments, results, tokens, latency), replays it
deterministically in unit tests with no network, and diffs two traces: which
tool calls appeared, disappeared or changed arguments after a prompt or
model change, and what it did to cost and step count. Users: engineers
shipping agent features who want CI that catches behavioural regressions.

**Why it fits.** LLM/AI engineering with real SWE substance: a typed trace
schema with migrations, deterministic replay with request matching, a
structural diff algorithm for tool-call sequences, and a CLI usable in CI.

**MVP.** Trace schema (zod) and recorder middleware; replay mode with strict
and fuzzy request matching; sequence diff of tool calls (LCS-based) with a
Markdown/HTML report; CLI (`agent-replay diff a.json b.json --fail-on ...`);
Vitest suite with recorded fixture traces; TypeScript strict, eslint, CI.
