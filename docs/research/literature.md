# Literature map for the follow-up work

Working notes, collected on 2026-12-25 to judge how new the two follow-up directions are. Each entry was checked against its arXiv abstract page; figures marked *(to verify)* came from a quick read of the full text and should be checked before citing.

## Classical simulations of the King et al. (2025) experiment

| Work | Method | What it reached | Error sources it studies |
|---|---|---|---|
| Tindall, Mello, Fishman, Stoudenmire, Sels, arXiv:2503.05693, *Science* **392**, 868 (2026) | belief-propagation tensor networks | below the QPU error on cylinder (7, 20 ns) and diamond, comparable on dimerized cubic | bond dimension, loop order, gate truncation; time step mentioned only briefly *(to verify)* |
| King, Nocera, Rams, Dziarmaga et al., arXiv:2504.06283 (2025) | comment on Tindall et al. | argues the hardest geometries, longest times and largest systems stay uncovered | |
| Nocera, Raymond, Bernoudy, Amin, King, arXiv:2508.15759 (2025) | QPU used as the reference for BP tensor networks | | error scaling of the classical method |
| Mauron, Carleo, arXiv:2503.08247 (2025) | t-VMC, Jastrow-Feenberg ansatz | up to 128 spins, correlation errors below 7% | TDVP residuals |
| Krinitsin, Alert, Rizzi, Schmitt, arXiv:2607.08811 (2026) | comment, neural quantum states | | Monte Carlo sampling noise |
| Wiersema, arXiv:2609.01719 (2026) | t-VMC | cylinder, dimer, diamond, biclique at 7 and 20 ns, $\epsilon_C$ below 5% | sampling and solver ablations; mixed precision destabilised the solver *(to verify)* |
| Pérez, Bermejo, Cerezo, arXiv:2612.39709 (2026), v2 24 Dec 2026 | coherent cores (this reproduction) | Table 3 | reference sensitivity ($\chi_\text{ref}$ 724 vs 1024); single-precision MPS amplitudes; 7 ns diamond reference withdrawn as unconverged *(to verify in v2)* |

Related: Vovrosh et al., arXiv:2511.19340, *Phys. Rev. Research* **8**, 023311 (2026), a cross-method benchmark of 2D transverse-field Ising annealing (closest to an error budget, other instances). Kshetrimayum, Jahromi, Singh, Orús, arXiv:2603.18825 (2026), a review of tensor-network responses to advantage claims. Companion coherent-core papers: arXiv:2612.17309 (framework) and arXiv:2612.17283 (OTOCs).

**Precision studies.** None dedicated to annealing. Rausch et al., arXiv:2606.04771 (2026), check float32 against float64 TDVP for Fermi-Hubbard quenches as a side result and find differences below $10^{-3}$.

**Gap for direction 2.** No controlled, factor-by-factor error budget (precision, time grid, bond dimension, partition and ordering, reference error, QPU and shot noise) exists for these benchmarks, and no precision study either.

## Counterdiabatic protocols and classical simulability

- Romero, Visuri, Gomez Cadavid, Simen, Solano, Hegade, arXiv:2409.04477, *Commun. Phys.* (2025): BF-DCQO on 156-qubit IBM hardware; their own 433-qubit noiseless MPS simulations show the entanglement entropy staying bounded.
- arXiv:2505.08663 (2025): runtime-advantage claim for BF-DCQO on IBM Heron *(authors to verify)*.
- Tuziemski, Pawłowski, Tarasiuk, Pawela, Gardas, arXiv:2510.06337, *Phys. Rev. Applied* **25**, 044084 (2026): rebuts it on timing and baselines, without simulating the circuits.
- Visuri et al., arXiv:2502.15100, *npj Quantum Inf.* **12**, 47 (2026): digitized CD lowers Kibble-Zurek defect density on up to 156 qubits.
- Mc Keever and Lubasch, arXiv:2311.05544, *PRX Quantum* **5**, 020362 (2024): MPO gauge potentials; the CD term *raises* peak ground-state-path entanglement on a 23-qubit chain.
- Tang, Chen, Wei, arXiv:2603.25625 (2026): weighted nested commutators up to $N = 1000$.

**Gap for direction 1.** No classical simulation of the BF-DCQO hardware circuits themselves, and no systematic study of entanglement or bond-dimension growth along CD-driven versus plain anneals on spin-glass instances. The existing evidence on whether CD raises or lowers entanglement is small-scale and mixed; ours (12-spin slices) says it lowers the peak.

## Pure counterdiabatic driving: chemistry origins and digitized CD

Collected for direction 1, restricted to pure CD (no variational feedback loop). Bibliographic data checked against Crossref or arXiv; items marked *(to verify)* were only partly confirmed.

**Origins in chemistry.**
- M. Demirplak, S. A. Rice, "Adiabatic population transfer with control fields", *J. Phys. Chem. A* **107**, 9937 (2003), doi:10.1021/jp030708a. The founding counterdiabatic paper, six years before Berry.
- M. Demirplak, S. A. Rice, "Assisted adiabatic passage revisited", *J. Phys. Chem. B* **109**, 6838 (2005), doi:10.1021/jp040647w *(to verify)*.
- M. Demirplak, S. A. Rice, "On the consistency, extremal, and global properties of counterdiabatic fields", *J. Chem. Phys.* **129**, 154111 (2008), doi:10.1063/1.2992152.
- M. Demirplak, S. A. Rice, "Adiabatic transfer of population in a dense fluid: the role of dephasing statistics", *J. Chem. Phys.* **125**, 194517 (2006), doi:10.1063/1.2372498.
- M. V. Berry, "Transitionless quantum driving", *J. Phys. A* **42**, 365303 (2009), doi:10.1088/1751-8113/42/36/365303.
- S. Masuda, S. A. Rice, "Selective vibrational population transfer using combined STIRAP and counter-diabatic fields", *J. Phys. Chem. C* **119**, 14513 (2015), doi:10.1021/jp507923s; and "Fast-forward assisted STIRAP", *J. Phys. Chem. A* **119**, 3479 (2015), doi:10.1021/acs.jpca.5b00525.
- S. Duncan, A. del Campo, "Shortcuts to adiabaticity assisted by counterdiabatic Born-Oppenheimer dynamics", *New J. Phys.* **20**, 085003 (2018), doi:10.1088/1367-2630/aad437.

**Reviews.**
- D. Guéry-Odelin et al., "Shortcuts to adiabaticity: Concepts, methods, and applications", *Rev. Mod. Phys.* **91**, 045001 (2019), doi:10.1103/RevModPhys.91.045001.
- E. Torrontegui et al., "Shortcuts to adiabaticity", *Adv. At. Mol. Opt. Phys.* **62**, 117 (2013), doi:10.1016/B978-0-12-408090-4.00002-5 *(author list to verify)*.
- M. Kolodrubetz, D. Sels, P. Mehta, A. Polkovnikov, "Geometry and non-adiabatic response in quantum and classical systems", *Phys. Rep.* **697**, 1 (2017), doi:10.1016/j.physrep.2017.07.001.
- S. Masuda, S. A. Rice, "Controlling quantum dynamics with assisted adiabatic processes", *Adv. Chem. Phys.* **159**, 51 (2016), doi:10.1002/9781119096276.ch3 *(volume to verify)*. The one review in a chemistry venue.
- T. Hatomura, "Shortcuts to adiabaticity: theoretical framework, relations between different methods, and versatile approximations", *J. Phys. B* **57**, 102001 (2024), doi:10.1088/1361-6455/ad38f1.

**Approximate and local CD.**
- Sels and Polkovnikov, *PNAS* **114**, E3909 (2017), doi:10.1073/pnas.1619826114 (variational gauge potential).
- Claeys, Pandey, Sels, Polkovnikov, *PRL* **123**, 090602 (2019), doi:10.1103/PhysRevLett.123.090602 (nested commutators, Floquet CD).
- A. del Campo, *PRL* **111**, 100502 (2013), doi:10.1103/PhysRevLett.111.100502 (many-body CD across a critical point).
- Masuda and Nakamura, *PRA* **78**, 062108 (2008) and *Proc. R. Soc. A* **466**, 1135 (2010) (fast-forward).
- Petiziol, Dive, Mintert, Wimberger, *PRA* **98**, 043436 (2018), doi:10.1103/PhysRevA.98.043436.
- T. Hatomura, *J. Phys. Soc. Jpn.* **86**, 094002 (2017), doi:10.7566/JPSJ.86.094002 (mean-field CD for infinite-range Ising).
- Takahashi and del Campo, *PRX* **14**, 011032 (2024), doi:10.1103/PhysRevX.14.011032 (Krylov); Bhattacharjee, arXiv:2302.07228 (Lanczos).
- Finžgar, Notarnicola, Cain, Lukin, Sels, *PRL* **135**, 180602 (2025), doi:10.1103/pqhl-nbtk.

**Pure digitized CD.**
- Hegade et al., "Shortcuts to adiabaticity in digitized adiabatic quantum computing", *Phys. Rev. Applied* **15**, 024038 (2021), doi:10.1103/PhysRevApplied.15.024038.
- Hegade, Chen, Solano, "Digitized counterdiabatic quantum optimization", *Phys. Rev. Research* **4**, L042030 (2022), doi:10.1103/PhysRevResearch.4.L042030. First-order nested-commutator CD on Ising spin glasses, no optimiser.
- Cadavid, Dalal, Simen, Solano, Hegade, *Phys. Rev. Applied* **22**, 054037 (2024), doi:10.1103/PhysRevApplied.22.054037 (impulse regime).
- Hegade et al., *PRA* **104**, L050403 (2021), doi:10.1103/PhysRevA.104.L050403 (factorization); Chandarana et al., *Phys. Rev. Applied* **20**, 014024 (2023), doi:10.1103/PhysRevApplied.20.014024 (protein folding).
- Visuri et al., *npj Quantum Inf.* **12**, 47 (2026), doi:10.1038/s41534-026-01208-z (Kibble-Zurek with digitized CD on hardware).
- T. Hatomura, "Scaling of errors in digitized counterdiabatic driving", *New J. Phys.* **25**, 103025 (2023), doi:10.1088/1367-2630/acfd51.
- Passarelli et al., *PRR* **2**, 013283 (2020); Prielinger et al., *PRR* **3**, 013227 (2021) (CD in annealing of p-spin and spin-glass models).

**Molecular ground states with CD.** Ferreiro-Vélez, Iriarte-Zendoia, Ban, Chen, *PRA* **114**, 042619 (2026), doi:10.1103/rpnt-v9mr, arXiv:2407.20957 (nested-commutator CD for LiH and BeH2). Variational and therefore only a contrast: Tancara, Díaz-Moraga, Goyeneche, arXiv:2601.05973 (CD ADAPT-VQE); DC-QAOA (Chandarana et al., *PRR* **4**, 013141 (2022)); BF-DCQO.

**Core set for a short communication on classical simulation of pure CD annealing:** Demirplak and Rice (2003), Berry (2009), one review (Kolodrubetz et al. 2017 or Guéry-Odelin et al. 2019), Sels and Polkovnikov (2017), Claeys et al. (2019), Hegade, Chen, Solano (2022), Visuri et al. (2026), Pérez, Bermejo, Cerezo (2026) with King et al. (2025), and Finžgar et al. (2025) as the higher-order construction.
