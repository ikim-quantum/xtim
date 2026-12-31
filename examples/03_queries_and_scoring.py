"""FactoredXdem round-trip, sparse/short fault queries, and reusable Scorer."""
from pathlib import Path

import xtim

circuit_path = Path(__file__).parent / "ccz_toy_obs.stim"
model = xtim.Circuit.from_file(circuit_path).compile_xdem()

# 1. Canonical text (.xdem3) and compact binary (.xdem3b) round-trip.
text = model.to_text()
raw = model.to_bytes()
m_txt = xtim.FactoredXdem.from_text(text)
m_bin = xtim.FactoredXdem.from_bytes(raw)
assert m_txt.num_lines == m_bin.num_lines == model.num_lines
print(f"round-trip: text={len(text)} B, binary={len(raw)} B, lines={model.num_lines}")

# 2. Sparse fault composition, 3-rotation CCZ short form, and outcome law.
cm = model.causal_model()
q = model.query()
lines, _ = cm.sample_noise(45)
flips_s, eta_s = q.compose_sparse(lines)
flips_sh, eta_sh = q.compose_short(lines)
legs = q.short_legs(lines)
law = q.law_sparse(lines)
assert flips_s == flips_sh
print(f"query (lines={lines}, short_gates={q.short_gates}):")
print(f"  compose_sparse -> flips={flips_s}, nnz(eta)={len(eta_s)}")
print(f"  compose_short  -> flips={flips_sh}, nnz(eta)={len(eta_sh)}, short_legs={legs}")
print(f"  law_sparse     -> rank={law['rank']}, offset={law['offset']}, coins={law['coins']}")

# 3. Reusable Scorer across shots / hypotheses.
shot = cm.shot(lines, seed=1)
shot.advance(cm.num_detectors)
dets = [shot.bit(j) for j in range(cm.num_detectors)]
scorer = model.scorer()
genie = scorer.score(lines, lines, dets, correction="r2b")
empty_r2b = scorer.score(lines, [], dets, correction="r2b")
empty_opt = scorer.score(lines, [], dets, correction="optimal")
print(f"scorer (dets={dets}): genie={genie['score']}, empty(r2b)={empty_r2b['score']}, empty(optimal)={empty_opt['score']}")
