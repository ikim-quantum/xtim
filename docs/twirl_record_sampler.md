# The twirl record sampler (engine contract)

`xtim.compile_twirl_sampler(text, p_factor=1.0, selfcheck=2000)` compiles a circuit into xtim's
sampling engine (`_xtim.TwirlSampler`, C++ `qeccore::TwirlRecordSampler`); `Circuit.compile_detector_sampler()`
wraps the same engine behind Stim's interface. Per shot, the sparse noise draw is composed exactly into one Clifford
residual, reduced to a content-keyed plan, and every DETECTOR / OBSERVABLE / DECISION record is a row of that
plan's record table. User-level API: [usage.md](usage.md).

## Contract

1. **One joint record law.** Every record (deterministic, gauge or anticommuting) is sampled from the exact joint
   law after the shot's residual. Gauge detectors are exact Born records; nondeterministic records are reported in
   `record_report()`; no observable is refused.
2. **Reference-relative bits**, Stim's `reference_sample` convention, including `INPUT_QUBITS` / `ideal_state`
   port columns.
3. **No fallback.** Every shot is served by the law. What the engine cannot serve is refused by name at compile
   with `xtim.XtimTwirlRefusal` (`twirl_class`: `OUTSIDE_T_DEPTH_1`, `NONCOMMUTING_MAGIC`,
   `LAW_LIMITATION_PROPAGATION`, `LAW_LIMITATION_CARRIED_AXIS`); `sample(return_expectations=True)` and
   `sample(return_measurements=True)` are refused as `EXPECTATIONS_NOT_SERVED` / `RAW_RECORDS_NOT_SERVED`.
   Engine invariant failures raise `RuntimeError`; parse errors raise before any engine runs.
4. **Non-Clifford scope rule (static fixed-axis merge).** Push every non-Clifford term and every fault site with
   p > 0 to the end of the circuit. Same-axis terms merge only when nothing between them can anticommute with
   their axis; a merged pair that sums to an S-type Clifford folds into the Clifford frame; iterate to a fixpoint.
   The circuit is accepted iff the surviving axes commute pairwise for every fault configuration.
5. **Noise-blind plan cache.** Plans are keyed on noise content, not probabilities. The cache is in memory and
   owned by its sampler; nothing is persisted to disk. One header per distinct residual key, and one record table +
   emission block + Born trie per CLASS of keys with the same record law (`record_report()["plan_memory"]` reports
   `classes`, `class_builds`, `class_kernel_dim` and `class_cap`; the CZ-pair kernel `K2'` was removed with the
   rotation shot loop at xtim-engine-16, so `class_kernel_dim` is 0). Every reader of a plan's table reads its class's.
   Payloads are flat blobs in a slab arena owned by the cache (`arena_chunk_bytes`, `arena_free_bytes`); the FIFO
   eviction under the payload budget gives a class served since the last pass one more lap (`second_chances`).

## Sampling

- `sample(shots, seed=None)` returns `(detectors, observables)` as Stim b8 `uint8[shots, ceil(n / 8)]` (bit `i` at
  byte `i >> 3`, bit `i & 7`), plus decisions when the circuit declares `DECISION`s.
- Every draw of shot `i` is a pure function of `(seed, i, stream, draw)`: the same seed gives the same bytes,
  independent of the plan-cache state, of the route, of the thread count and of how shots are split across calls
  (same binary and CPU feature set). The gate noise (since xtim-engine-17) is drawn per aligned block of 4096 shots of the
  cumulative shot index and per group of equal-probability fault mechanisms, by one geometric-skip chain over
  (mechanisms × shots); a block's noise is a pure function of `(seed, block, table)`. Each (block, group) chain reads
  its own counter range of the keyed generator, so no two chains share a draw; a seed whose cumulative shots would need
  more than 2^64 noise counters (about 2 · mechanisms · shots) is refused by name. `sample()` draws the PRUNED
  mechanism table (faults that no record column sees are dropped; faults of one channel with the same record effect
  are one outcome: the record law is unchanged), a recording run (`sample_barrier`, which keeps each shot's `P_rec`)
  the FULL channel table: its detectors / observables / decisions have `sample()`'s law but, for the same seed, not
  its bytes. The pruned table is a function of the compiled record columns, so `sample()`'s bytes for a seed also
  depend on the compile options that change them (e.g. `decisions=False` vs the default: a fault that flips only a
  decision is dropped without decisions); the law of every column served by both compiles is the same.
- The first `selfcheck` fired shots of a sampler's first run are re-checked by in-engine oracles (stream-neutral,
  announced once per process by an INFO record on the `xtim.twirl` logger; a trip raises `RuntimeError`).
  `selfcheck=0` turns it off.
- Feedback `CX/CY/CZ rec[-k] q` is rewritten into coherent gates before deferral; when needed it is moved to its
  source measurement (the theorem and its per-instruction rules are in `cpp/src/coherentize_feedback.cpp`).
- `sample_barrier(shots, seed)` also retains each shot's state (plan, branch, frame Pauli, outcomes) for
  `xtim.RecordFidelity`. One call at a time per sampler: a concurrent call is refused (`XT_SAMPLER_BUSY`).
- `threads=` (`sample`, `sample_barrier`; an int or `"auto"`) runs one call's shots on up to that many threads with
  byte-identical output for every count (each shot keeps its global index and row). The lanes share the sampler's
  construction state; during a super-block they read the plan cache and build what it lacks into their own overlays,
  which the calling thread adopts at the barrier; the term route's shots (CH / PPR faults, input frames, carried
  branches) run on the calling thread in shot order. The selfcheck window and `oracle_all_shots` run serially, and the
  lane count is capped to the state budget: `record_report()["threads"]` = `{requested, effective, limit,
  deferred_shots}`. The next super-block's noise is generated while the lanes run the current one (one task per
  noise block; the same blocks a serial call draws). `RecordFidelity.evaluate(threads=)` builds the contents new to the evaluator in parallel
  (installed in first-row order) and splits a content of many rows into chunks on several lanes; it runs without the
  GIL at every thread count.

## Noiseless prefix consistency

`xtim.NOISELESS_PREFIX_CONTRACT == 1` (the engine's stamp, next to `ENGINE_VERSION`) records the contract below, which a
caller may rely on to sample the branches of a classically controlled circuit as separate noiseless programs that
share a prefix (one resolved program per branch pattern, every program sampled on the same seed and the same global
shot indices: the shared prefix gives the same bits in every program). Tests: `tests/test_noiseless_prefix_contract.py`.

**Scope.** A circuit with no noise lines (no fault channel, no `M(p)`), sampled by `sample()` on a `TwirlSampler`
(`compile_twirl_sampler`) without `postselect=` — for the IF-partitioned wrapper see X3. Out of scope: `postselect=`
(the returned rows are the accepted shots compacted, so row `r` is not shot `r`; a rejected shot's index stays spent),
`sample_barrier` (same law, its own bytes), `input_branch` (carried branches), `Circuit.compile_detector_sampler()`
(call `k ≥ 1` runs on a seed derived from the construction seed), and the xdem / GPU samplers (other objects, other
streams). In such a circuit every shot's plan is the identity plan (a Clifford circuit:
`record_rows_`; a circuit with rotations: the `s = 0` rotation plan, `rot_shot_`), and the NOISE / RF chains draw
nothing (the mechanism table is empty). What a shot reads is exactly:

- its own keyed words — fair coin `k` = bit `k mod 64` of COIN word `k / 64`, Born direction `j` = BORN word `j`, each
  `draw(seed, i, tag, ctr) = mix(key(seed, tag) + (i·2^20 + ctr + 1)·γ)` with `i` the CUMULATIVE shot index
  (`cpp/include/qeccore/keyed_rng.hpp`; `cpp/src/twirl_sampler_runw.inc.hpp`: `shot_ = done_shots_++; coins_.at(shot_)`,
  `born_at_shot_()`; the lanes position the same index, `cpp/src/twirl_sampler_threads.cpp`). The draws are addressed,
  so the shot count, the thread count, the call split and the other shots of a call cannot change which word a shot
  reads (the determinism contract above);
- through the plan's record table in the RECORD-ORDERED CANONICAL BASIS (`cpp/src/record_table.cpp`,
  `canonicalize_impl_`, Lemma 4): the record columns are scanned in **global record order — detectors by index, then
  observables by index, then decisions by index** (`rec_order_(kind, index) = kind·2^24 + index`,
  `cpp/src/twirl_sampler_impl.inc.hpp`). The `k`-th column whose coin content is independent of every earlier column is
  pivot `k` and reads COIN bit `k` (XOR a compile-time sign constant of the column: the record's own sign fold); the
  `j`-th column whose residual direction content is new introduces direction `j` and reads BORN word `j` (bit =
  `[u_j ≥ p0_j]`, `p0_j` the Born probability of its direction given the earlier directions' outcomes); every other
  column is the XOR of earlier pivots' coins and directions' outcomes and a constant. `record_report()["classes"]`
  (available after compile) gives every column's content kind: `deterministic`, `coin` (a function of coins) or `born`.
  A column's slot is therefore fixed by the columns BEFORE it in record order and by nothing after.

**X1.** Take two noiseless circuits A and B and a record column `c` declared in both over the same measurements (the
same prefix text up to the measurements `c` reads). Shot `i`'s bit for `c` is the same in A and B whenever (a) the
columns before `c` in record order have the same pivot / introducer structure in A and B, and (b) `c` has the same
class in A and B. (a) holds when every detector and observable is deterministic in both (they take no slot; a random
one before `c` is fine only when the text up to its measurements is identical in A and B, so that it is the same
column), the decisions before `c` are the same columns over the same prefix, **and every decision before `c` has the
same class in A and B** — `record_report()["classes"]` is the check for this last part (boundary 2 applied to the
earlier columns: a suffix that turns an earlier coin decision into a Born one removes a coin slot and inserts a
direction ahead of `c`, so `c`'s coin or BORN word moves although `c`'s own class is unchanged; the pinned example:
prefix `H 0; M 0; DECISION(0); H 1; M 1; DECISION(1)`, suffix `M 2` leaves decision 1 at COIN bit 1, suffix
`T 0; H 0; M 0` makes decision 0 Born and decision 1 reads COIN bit 0). Classes are NOT the check for the detector /
observable part: a column of class `coin` may be a pivot (a slot) or a copy of earlier columns (no slot), and
`record_report()["classes"]` does not tell them apart (the pinned example: suffix `H 1; M 1; DETECTOR` makes the
detector a new pivot ahead of decision 0, suffix `CX 0 1; M 1; DETECTOR` makes it a copy of decision 0 — same classes,
decision 0 reads COIN bit 1 in the first and COIN bit 0 in the second). A column whose content is a copy of earlier
coins PLUS a new direction is reported `born`, so among decisions a class match does certify the slot structure. Under
(a) and (b), `c`'s bit does not depend on the suffix (the text after `c`'s
measurements), on the shot count or the threads, on the other shots of the call, on a non-Clifford gate in the prefix
(a `T` turns the records it reaches into Born columns, which read the shot's BORN words through the same rule), or on
classical feedback `CX/CY/CZ rec[-k] q` in the prefix (coherentized before deferral, it draws nothing). The pinned
example: `DECISION(0)` on `M 0` after `H 0` is COIN bit 0 of shot `i`, `DECISION(1)` on `M 1` after `H 1; T 1; H 1` is
`[BORN word 0 ≥ (1 + cos π/4)/2]`, and a fair-coin `DECISION(2)` in any suffix is COIN bit 1 — on every suffix tested
and at every shot count.

Where X1 stops (each pinned by a test; none of them is a bug — they are what the construction above says):

1. **Record order is declaration order by kind (detectors, observables, decisions), each by index — not measurement
   order.** A detector or observable anywhere in the circuit, the suffix included, that is a new pivot or introducer
   (independent random content) is scanned before every `DECISION` and takes a slot ahead of them: every random
   decision's bits move. A deterministic detector / observable takes no slot and moves nothing; a random one that is a
   copy of earlier columns takes none either. For a prefix-consistent set of programs: declare the per-step outcomes
   as `DECISION`s in prefix order and keep every detector and observable deterministic in every program (the rule
   that needs no further check); otherwise the text up to every random detector / observable must be identical
   across the programs.
2. **A prefix column's class is a property of the whole circuit.** A rotation in the suffix on a qubit that the prefix
   measured and did not reset since — or on a qubit entangled with that collapsed state — removes every stabilizer the
   coin column anticommutes with: the column becomes a Born direction (same law, P = 1/2; another stream, so other
   bytes) — and every LATER column's slot shifts with it (a coin pivot removed, a direction introduced: later coin
   decisions move down one COIN bit, later Born decisions move up one BORN word, their own classes unchanged). A reset
   between the measurement and the reuse keeps the class, the slots and the bytes. The check is the classes of EVERY
   prefix column in A and B, not only `c`'s ((a) and (b) above).
3. **Born columns are exact up to the rounding of `p0_j`**, a double computed on the whole circuit's free register.
   Mathematically it is the prefix's probability, but a suffix that changes the free register (another rotation)
   can round it differently in the last bits, and a shot whose `u_j` falls in that gap flips: a per-column,
   per-shot probability of order 2^-52, never observed, but not a byte guarantee by construction. For the same reason
   a Born column's bytes are per binary and CPU feature set, as the determinism contract above says (`p0_j` is a
   double; `keyed_rng.hpp` D13): not a cross-platform byte guarantee. Coin columns and deterministic columns are pure
   uint64 arithmetic: exact, and identical on every platform.

**X2.** A per-shot `input_pauli` frame on an `INPUT_QUBITS` port (rows: X part, then Z part, over the port's qubits) is
caller data. A framed shot takes the term route at the same cumulative index and reads the same keyed words
(`fam_term_shot_`; `fam_record_rows_branch_` / `coins_.next()`, `born_at_shot_()`). A frame the Clifford part carries
to the records relabels exactly the columns it anticommutes with (the XOR `t(P)`); a frame that anticommutes with a
rotation's axis dresses the shot (the dressed plan's law for the columns it reaches) and leaves every other column's
bits. A zero frame row is the frame-free shot.

**X3.** The IF-partitioned sampler (`PartitionedTwirlSampler`, `xtim/twirl.py`) is **not** prefix-consistent across
driving patterns and is documented as such: a call with mixed per-shot `decision_bits` groups the shots by pattern,
samples group `p` (first-seen order) with `len(group)` shots at seed `seed + p·0x9E3779B97F4A7C15`, and scatters the
rows back — shot `i`'s bits are the pattern's resolved sampler's row at `i`'s GROUP-LOCAL index. A call whose shots
all share one pattern is byte-identical to that pattern's resolved sampler. To sample a pattern on global shot indices
use `sampler_for_pattern(bits).sample(shots, seed)` (the object of X1).

**X4 (not provided).** There is no row-subset API: the rows `k .. k+n-1` of seed `s` are `sample(k, s)` followed by
`sample(n)` (the continuation contract; it costs the `k` leading shots), and an arbitrary subset costs the full call.
A `rows=` API would have to feed the cumulative index of `run_w` (`shot_ = done_shots_++`), the lanes' positional rows
(`lane_shot_begin_`, `twirl_sampler_threads.cpp`) and the super-block noise preparation from an index array.

**X5.** `xtim.NOISELESS_PREFIX_CONTRACT` (from `_xtim`, `cpp/include/qeccore/engine_version.hpp`
`kNoiselessPrefixContract`) is 1 for this statement; the tests above are part of the pytest suite (`pytest tests/`;
the repository has no pytest CI — the suite is the gate, see RELEASING.md).

## `record_report()`

A dict: `classes` (per record: `deterministic`, `coin` or `born`), `nondeterministic_detectors` /
`_observables`, `route_counts`, `term_route`, plan / memory / trie / branch counters, `semantic_oracle_shots`,
`feedback_hoisted`, `threads` (the last call's), and `patterns` (IF-partitioned samplers only).
Thread-count-dependent (diagnostics, not output): the route split (`route_counts`), plan
misses / builds, Born-trie node evaluations and root-memo hits, plan ids and record content handle numbering; and
RecordFidelity's `projection_skips` and `rn_words` (its value, shot, miss, memo-hit, byte and sector counters are
invariant).

Tests: `tests/test_twirl.py`, `tests/test_ja_*`, `tests/test_jb1_*`.
