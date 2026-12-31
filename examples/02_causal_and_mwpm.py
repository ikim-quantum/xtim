"""Causal step-by-step sampling with feedback handles and SparseMwpm decoding."""
import numpy as np
import xtim

CIRCUIT = """
RX 0 1 2
CX 1 0
T 0
DEPOLARIZE1(0.08) 0
T_DAG 0
CX 1 0
MX 1
DETECTOR rec[-1]
Z_ERROR(0.25) 0
CX 2 0
DEPOLARIZE1(0.02) 0
CX 2 0
MX 2
DETECTOR rec[-1]
MX 0
OBSERVABLE_INCLUDE(0) rec[-1]
"""

# 1. Step-by-step causal simulation with a mid-circuit feedback handle (p=0.25).
cm = xtim.Circuit(CIRCUIT).compile_causal_model(handles=True)
lines, _ = cm.sample_noise(44)
shot = cm.shot(lines, seed=44)
shot.advance(1)
if shot.bit(0):
    shot.fire([0])
shot.advance(cm.num_detectors)
probs = shot.observables_target_probabilities([[False], [True]])
print(f"causal: handles={cm.num_handles}, fired={lines}, dets={[shot.bit(0), shot.bit(1)]}, P(L0=0,1)={probs}")

# 2. Exact Sparse Blossom MWPM: batch decoding + per-shot weight overrides.
graph = xtim.SparseMwpm.from_edges(
    4,
    [(0, None, 10), (0, 1, 10), (1, 2, 10), (2, 3, 10), (3, None, 10)],
)
packed = np.array([[0b0101], [0b1001], [0b0000]], dtype=np.uint8)
batch_edges, batch_weights = graph.decode_batch(packed)
edges_base, w_base = graph.decode_edges([0, 3])
edges_ov, w_ov = graph.decode_edges([0, 3], overrides=[(1, 2), (2, 2), (3, 2)])
print(f"mwpm batch: weights={batch_weights}, edges={batch_edges}")
print(f"mwpm overrides: base=(w={w_base}, edges={edges_base}) -> override=(w={w_ov}, edges={edges_ov})")
