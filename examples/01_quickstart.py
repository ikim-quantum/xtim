"""Quick start: compile a cultivation circuit to xdem 3, sample, and post-select."""
from pathlib import Path

import numpy as np
import xtim

circuit_path = Path(__file__).parent / "cultivation_d3_faithful.stim"
circuit = xtim.Circuit.from_file(circuit_path)
model = circuit.compile_xdem()
sampler = model.sampler()

shots = 200_000
dets, obs = sampler.sample(shots, seed=1)
raw_ler = float(np.unpackbits(obs, axis=1, bitorder="little")[:, 0].mean())

ps = sampler.sample(shots, seed=1, postselect="all")
ps_dets, ps_obs = ps
ps_ler = float(np.unpackbits(ps_obs, axis=1, bitorder="little")[:, 0].mean()) if ps.passed else 0.0

print(f"model:       {model}")
print(f"backend:     {sampler.backend} (law={sampler.law_backend})")
print(f"raw LER:     {raw_ler:.4e} ({shots:,} shots)")
print(
    f"post-select: {ps.passed:,}/{ps.attempts:,} accepted "
    f"({ps.acceptance_rate:.2%}, {ps.early:,} early-rejected), "
    f"post-selected LER={ps_ler:.4e}"
)
