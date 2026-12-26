# References

Previous: [Conclusions](09-conclusions.md) · [Contents](README.md)

## The work reproduced

- F. T. B. Pérez, P. Bermejo and M. Cerezo, *Classical Simulation of Quantum Annealing via Coherent Cores*, [arXiv:2612.39709](https://arxiv.org/abs/2612.39709) (2026). OC-CCS and MPS-CCS, Tables 3 and 4, Figures 1, 2 and 5 (shown by link on pages [1](01-background.md), [2](02-method.md) and [4](04-mps-ccs-results.md)). Its reproducibility archive wasn't available to us, and all code here is our own.

## The experiment and its data

- A. D. King *et al.*, *Beyond-classical computation in quantum simulation*, *Science* **388**, 199 (2025), [doi:10.1126/science.ado6285](https://doi.org/10.1126/science.ado6285). The D-Wave quench experiment and the MPS reference simulations.
- A. D. King, *Beyond-classical computation in quantum simulation* (data and code), Zenodo, [doi:10.5281/zenodo.14063693](https://doi.org/10.5281/zenodo.14063693) (2024). Instances, MPS reference and QPU correlations, the ADV1 schedule, and D-Wave's instance generators (`quenchlib`). A mirror is on Dryad, [doi:10.5061/dryad.7d7wm388g](https://doi.org/10.5061/dryad.7d7wm388g). We don't redistribute any of it; `scripts/download_data.py` fetches it.

## Counterdiabatic driving

- D. Sels and A. Polkovnikov, *Minimizing irreversible losses in quantum systems by local counterdiabatic driving*, *PNAS* **114**, E3909 (2017), [doi:10.1073/pnas.1619826114](https://doi.org/10.1073/pnas.1619826114). The variational action for the gauge potential.
- P. W. Claeys, M. Pandey, D. Sels and A. Polkovnikov, *Floquet-engineering counterdiabatic protocols in quantum many-body systems*, *Phys. Rev. Lett.* **123**, 090602 (2019), [doi:10.1103/PhysRevLett.123.090602](https://doi.org/10.1103/PhysRevLett.123.090602). The nested-commutator expansion.
- J. R. Finžgar, S. Notarnicola, M. Cain, M. D. Lukin and D. Sels, *Counterdiabatic driving with performance guarantees*, *Phys. Rev. Lett.* **135**, 180602 (2025), [doi:10.1103/pqhl-nbtk](https://doi.org/10.1103/pqhl-nbtk), [arXiv:2503.01958](https://arxiv.org/abs/2503.01958). The Chebyshev coefficients.
- A. Grabarits, F. Balducci and A. del Campo, *Fighting exponentially small gaps by counterdiabatic driving*, *PRX Quantum* **7**, 010322 (2026), [doi:10.1103/tgzt-dy3h](https://doi.org/10.1103/tgzt-dy3h), [arXiv:2410.02520](https://arxiv.org/abs/2410.02520). Local CD for spin glasses, and the limits of CD at small gaps.
- F. Petiziol, F. Mintert and S. Wimberger, *Quantum control by effective counterdiabatic driving*, *EPL* **145**, 15001 (2024), [doi:10.1209/0295-5075/ad19e3](https://doi.org/10.1209/0295-5075/ad19e3), [arXiv:2402.04936](https://arxiv.org/abs/2402.04936). Effective CD from fast modulation of the available controls.

## Tools

- [uv](https://docs.astral.sh/uv/) for Python environments, [PyTorch](https://pytorch.org/) for the GPU MPS and CD engines, NumPy and SciPy for everything else.
- [SkyPilot](https://docs.skypilot.co/) on [Lambda](https://lambda.ai/) for the rented GPUs (H100, A6000 and RTX 6000).

---

Previous: [Conclusions](09-conclusions.md) · [Contents](README.md)
