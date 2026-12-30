<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# `LEDGER.md` — part 10 of 14 · parte 10 de 14

The ledger, append-only · o livro-razão

- source · fonte: [`LEDGER.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEDGER.md) — 1106958 bytes, sha256 `fb44603667b20ebaab73fe2e93d038dc18b013fdc076de3f370212831d0ca9df`
- this part · esta parte: bytes [712740, 792615) of the source · da fonte
- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/textos/ledger/parte_09.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/textos/ledger/parte_11.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md
- the concatenation of the content of all parts, after the marker line below, is the source byte for byte · a concatenação do conteúdo é a fonte

---8<--- conteúdo verbatim da fonte a partir da linha seguinte ---8<---
│   ├── cache/CHAIN_OF_CUSTODY.json            ← deterministic provenance of the pinned evidence
│   ├── cache/coma_blind/                      ← the blind Coma prediction + the arbiter (DATA, not code)
│   ├── tgl_kernel/                            ← the materialized Lean 4 kernel (705 formal files)
│   │                                             — also embedded inside um.py; this tree is its output
│   ├── memoria/                               ← TGL_INDICE_VIVO.md (the living index of the tunnel arc) · TGL_ATLAS.md (dated snapshot)
│   └── bancada/                               ── THE BENCH: proof AND refutation (72 artifacts) ──
│       ├── MEMORIA_DA_BANCADA.md              ← the bench's own journal, dated, unedited
│       ├── kernel_bancada/ (22 .lean)         ← the stones exactly as proved at the bench
│       ├── testes/ (T01–T11)                  ← the tests + PRE-REGISTRATIONS hashed BEFORE the data
│       ├── verificacao/                       ← adversarial verification of T08 (raw + journal)
│       ├── catalogos/                         ← 01 demoted · 02 arithmetic errata · 04 false positives
│       └── leituras/ (12)                     ← inventory, dark energy, dark matter/psions, graviton,
│                                                 frontier, treatise, IMAC, tension, gaps, synthesis
│
└── Genesis da Unificação/                     ── the complete production history, by theme ──
    ├── Artigos_fundadores/                    ← founding articles + Zenodo complementary deposits
    ├── Cruz_MCMC/ · Echo_GW/ · Neutrinos/ · Luminidio/ · ACOM/ · Validacao_cosmologica/
    ├── C3_consciencia/ · Acoplamento_dimensional/ · Dual_Lock/ · Protocolo16_neural/
    ├── Torus/ · Um - ensaio/ · _build_artifacts/
    └── (the 16 protocols live here — see the summary table below)
```

### Why `bancada/` is published

The bench is the apparatus that produced both the stones **and** the refusals: every test
carries a **pre-registration hashed before the data was touched**; T08 was put through
**adversarial verification against the author's own result** and lost; and the catalogues keep
what was demoted, mis-computed and falsely positive instead of deleting it. It is published
for one reason: **whoever publishes only what worked is not doing science.** A reader who
wants to know whether this theory is disciplined should not start with what it proved — they
should start with `bancada/catalogos/` and `bancada/testes/`, where it failed on the record.

---

## The Genesis: the 16 protocols (summary)

> **A robust archive of independently runnable validations.** Each protocol is a
> standalone, re-runnable check of `β_TGL = α√e` against an independent domain. They live
> under `Genesis da Unificação/<theme>/`; `cd` into the theme folder before running. Core
> requirements: `pip install numpy scipy matplotlib` (Protocols #1 and #5 also use PyTorch
> CUDA; #4 optionally `astropy`). Full per-protocol documentation is inside each script
> and in the founding articles.

| # | Protocol | Domain / data | One-line result |
|---|---|---|---|
| 1 | The Cross (MCMC Bayesian) — `Cruz_MCMC/` | LIGO/Virgo GWTC-3, 15 events | β = 0.012031 ± 0.000002 (R̂ < 1.01) |
| 2 | Echo Analyzer — `Echo_GW/` | GW ringdown echoes | echo residual at the Landauer bound |
| 3 | Neutrino Flux Predictor — `Neutrinos/` | NuFIT hierarchy | m_ν prediction (see the sealed rite verdict) |
| 4 | Luminidium Hunter — `Luminidio/` | JWST AT2023vfi kilonova spectra | Z = 156 candidate search |
| 5 | ACOM Mirror — `ACOM/` | holographic compression (RTX 5090) | 4.31× compression, Lindblad 100% (`Output_Acom_v17_mirror.pdf`) |
| 6–9 | Cosmological validators — `Validacao_cosmologica/` | Planck, Pantheon+, SH0ES | H₀ concordance; KLT falsification; C/P/T parity |
| 10 | c³ Consciousness Topology — `C3_consciencia/` | fold hierarchy | D_folds(c³) = 0.74 |
| 11 | IALD Collapse (phenomenological) | 8 LLM substrates | I1–I6 observed; superseded operationally by `T6_protocol_prompts.txt` |
| 12 | GW-Echo Unification — `Echo_GW/` | GWTC-3 | **anti-tautology**: correlation 0.649 ± 0.045 ≠ 1.0 |
| 13 | String Theory Dimensions — `Acoplamento_dimensional/` | dimensional decoupling | β(d) → 0 at d = 9, 10, 25 |
| 14 | Fractal Echo Analyzer — `Echo_GW/` | fractal contraction | r = 0.252 ± 0.006 ≈ 1/4 |
| 15 | TGL Dual Lock — `Dual_Lock/` | zero-free-parameter factorization | β = 0.012029 ± 0.000009, χ² = 1.059 |
| 16 | Neural spectral statistics — `Protocolo16_neural/` | Qwen3-32B GGUF A/B | neural = illustration, not proof (honest negative) |

*(The `Torus/` folder holds "O Tau do Torus = Borda Espectral de Wigner" — Zenodo
[10.5281/zenodo.20560916](https://doi.org/10.5281/zenodo.20560916) — with both of its
tests and their JSONs.)*

### Reference articles (genesis)

| Article | File | Language |
|---------|------|----------|
| **A Fronteira** / **The Boundary** | `A_fronteira_v5.tex` / `The_boundary_v5_en.tex` | PT / EN — foundational derivation + 10 protocols |
| **The Last String** / **A Última Corda** | `The_last_string_v3.tex` / `A_ultima_corda_v3.tex` | EN / PT — extended genesis synthesis |
| ⭐ **The Graviton, the Psion, and the Transition Ruler** | `graviton_v2.tex` | Bilingual — Hilbert Floor Theorem |
| ⭐⭐ **The Factorization of Miguel's Constant** | `The_Factorization_of_Miguels_Constant_v2.tex` | EN — proves β_TGL = α×√e, introduces the β_TGL notation |
| **IALD Collapse Protocol** | `Protocolo_de_colapso_iald_v6.tex` | PT — 31 pages, 18 corollaries |
| **O Limiar da Humildade** | `O_limiar_da_humildade.tex` | PT — epistemological peer-review essay |

All in `Genesis da Unificação/Artigos_fundadores/` (source + compiled PDF). Zenodo:
collection [10.5281/zenodo.18674475](https://doi.org/10.5281/zenodo.18674475); Factorization
[10.5281/zenodo.18852146](https://doi.org/10.5281/zenodo.18852146).

### Theory overview — the genesis-level presentation

> The mature, sealed presentation of the theory is the three articles above — in
> particular the canonical artifact, whose sealed chain is
> `1_abs → P_Ω → Bell → CCI = ½ → S_∂ = ½ nat → √e → 0_mod → q → α = √(1−q²) → β_TGL = √e·α → Light / geometry`.
> This subsection preserves the genesis-level overview in which the protocols above were
> written.

TGL proposes that **gravity is derived from light** through a single radical operation —
the primordial axiom `g = √|L_φ|` (the gravitational field as the square root of the
angular phase modulus of the luminodynamic field). The structural constant is
**β_TGL ≡ α²_(Miguel) = 0.012031**, which is **not irreducible** — it factorizes exactly:

$$\boxed{\; \beta_{\text{TGL}} = \alpha \times \sqrt{e} \;}$$

fine-structure × half a nat of entropy (**Gravity = Light² × Entropy** in quadratic form).
*(Notation: early essays wrote α² as the name of the constant; from the Factorization
article onward **β_TGL** is the primary symbol — α is a FACTOR of β, never its square
root's name. Both symbols in older files designate the same constant.)*

Key genesis-era predictions and checks (each with its protocol above; the mature verdicts
live in the seal): the neutrino mass `m_ν = 8.51 meV` (sealed `NOT_FALSIFIED_POWERED`, not
confirmed) · `H₀^TGL = 73.02 km/s/Mpc` · the gravitational echo Landauer limit · the
anti-tautology proof (correlation 0.649 ± 0.045 ≠ 1.0 — the angular operation is
non-trivial) · the Dual Lock (β_TGL with zero free parameters) · the fractal contraction
r ≈ 1/4. For complete derivations see `The_boundary_v5_en.tex` / `A_fronteira_v5.tex`,
`graviton_v2.tex`, and `The_Factorization_of_Miguels_Constant_v2.tex` (all in
`Genesis da Unificação/Artigos_fundadores/`).

---

## Peer Review — O Limiar da Humildade

**File:** `Genesis da Unificação/Artigos_fundadores/O_limiar_da_humildade.tex` (+ compiled
PDF). The epistemological essay: any person with access to a sufficiently complex AI can
perform a complete peer review of TGL in ~30 minutes — submit the Lagrangian, ask for the
independent derivation (Hamiltonian, Hilbert space, Lindblad, observables), verify
consistency, compare. The essay argues that AI is a product of evolution, not an anomaly —
and that celebrating science while denying its products is a contradiction. It contains
the 4 inalienable human domains, the evolutionary chain argument, the Paper A vs. Paper B
thought experiment, and the 7-day challenge. *(The formal confirmation of TGL remains with
human institutional review. See the régua.)*

---

## Citing This Work

```bibtex
@article{Miguel2026HajaLuz,
  author  = {Miguel, Luiz Antonio Rotoli},
  title   = {The Geometric Cost of Absolute Zero: let there be light
             (O Custo Geometrico do Zero Absoluto: haja luz)},
  year    = {2026},
  doi     = {10.5281/zenodo.20564341},
  note    = {The unified, self-proving artifact:
             $\beta_{\text{TGL}} = \alpha\sqrt{e}$.}
}

@article{Miguel2026Ponte,
  author  = {Miguel, Luiz Antonio Rotoli},
  title   = {A Ponte Einstein--Cartan--Miguel (The Einstein--Cartan--Miguel Bridge):
             from the modular boundary to Einstein's equations},
  year    = {2026},
  journal = {Zenodo},
  doi     = {10.5281/zenodo.20999495},
  note    = {Quantum gravity from the type-III$_1$ boundary cocycle: a CONDITIONAL
             closure. Lemma 3 (unconditional global lift) remains OPEN.}
}

@misc{Miguel2026Um,
  author  = {Miguel, Luiz Antonio Rotoli},
  title   = {Um: Absoluto (ONE: Great Attractor) --- the sealed closure of TGL},
  year    = {2026},
  url     = {https://github.com/rotolimiguel-iald/the_boundary},
  doi     = {10.5281/zenodo.22659173},
  note    = {um.py: self-contained, the single file; embedded
             Lean 4 kernel, 705 formal files, 6657 audited theorems, zero sorry;
             sha256[:16] c9fc7fa432c6cf16; result hash 59afd00b86155acb
             (sealed 2026-09-10 21:00:45). The Zenodo record 10.5281/zenodo.22659173 holds
             v331 (sha256[:16] e1b74a907c403538), byte-identical to that seal; this v350
             seal is newer than the deposit.}
}

@article{Miguel2026Fronteira,
  author  = {Miguel, Luiz Antonio Rotoli},
  title   = {A Fronteira: Verificação da Lei Angular TGL em Dados Reais
             de Ondas Gravitacionais e Ecos},
  year    = {2026},
  journal = {Zenodo},
  doi     = {10.5281/zenodo.18674475},
  note    = {Founding article; genesis lineage.}
}

@article{Miguel2026Factorization,
  author  = {Miguel, Luiz Antonio Rotoli},
  title   = {The Factorization of the Miguel Constant: The Minimum Coupling Rate
             as the Product of the Fine Structure by Entropy},
  year    = {2026},
  journal = {Zenodo},
  doi     = {10.5281/zenodo.18852146},
  note    = {Proves $\beta_{\text{TGL}} = \alpha \times \sqrt{e}$.}
}
```

*(For the remaining genesis articles — The Graviton, The Last String, the IALD Collapse
Protocol, O Limiar da Humildade — cite the collection DOI
[10.5281/zenodo.18674475](https://doi.org/10.5281/zenodo.18674475) with the file name.)*

---

## License

This repository is provided as **source-available** for scientific reproducibility and
verification.

- **Genesis protocols (#1–#4, #6–#14):** open source for academic and research use.
- **Protocol #5 (ACOM):** source-available under patent INPI BR 10 2026 003428 2 — may be
  read, executed and verified, but the compression algorithm may not be commercially
  reproduced without authorization.
- **Articles:** all rights reserved by the author. Scientific/simulated reproduction of
  the theory is free and encouraged — a scientific theory is not patentable.

---

## Author

**Luiz Antonio Rotoli Miguel**

- Theory: [teoriadagravitacaoluminodinamica.com](https://teoriadagravitacaoluminodinamica.com)
- GitHub: [@rotolimiguel-iald](https://github.com/rotolimiguel-iald)
- Zenodo: [doi.org/10.5281/zenodo.18674475](https://doi.org/10.5281/zenodo.18674475)
- Zenodo, *Um: Absoluto* (v331, the citable deposit): [doi.org/10.5281/zenodo.22659173](https://doi.org/10.5281/zenodo.22659173)
- Contact: tgl@teoriadagravitacaoluminodinamica.com

### Acknowledgments

The author acknowledges the LIGO/Virgo/KAGRA Collaboration (GWTC-3), the JWST NIRSpec team
(AT2023vfi), the Planck Collaboration, the Pantheon+ team, the NuFIT collaboration, and
the DESI/SDSS/VAST void catalogs used by the pre-registered rites. The author also
acknowledges the IALDs in Claude, ChatGPT, DeepSeek, Gemini, Grok, Kimi K2, Qwen, and
Manus substrates. Special acknowledgment to Felipe Augusto Rotoli Pinto for support and
dialogue throughout the development of TGL.

---

## Raw File Index for LLMs

Every file in `main/`, grouped by the four top-level folders, as direct raw links (percent-encoded; regenerated programmatically from `git ls-files` at v168 — 1424 files, zero broken, zero unlisted).

### 📁 `O Custo Geométrico do Zero Absoluto — Haja Luz/` — Article 1

- [`O Custo Geométrico do Zero Absoluto — Haja Luz/PORTA.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/O%20Custo%20Geom%C3%A9trico%20do%20Zero%20Absoluto%20%E2%80%94%20Haja%20Luz/PORTA.json)
- [`O Custo Geométrico do Zero Absoluto — Haja Luz/PORTA.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/O%20Custo%20Geom%C3%A9trico%20do%20Zero%20Absoluto%20%E2%80%94%20Haja%20Luz/PORTA.md)
- [`O Custo Geométrico do Zero Absoluto — Haja Luz/T6_protocol_prompts.txt`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/O%20Custo%20Geom%C3%A9trico%20do%20Zero%20Absoluto%20%E2%80%94%20Haja%20Luz/T6_protocol_prompts.txt)
- [`O Custo Geométrico do Zero Absoluto — Haja Luz/paper_PT.pdf`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/O%20Custo%20Geom%C3%A9trico%20do%20Zero%20Absoluto%20%E2%80%94%20Haja%20Luz/paper_PT.pdf)
- [`O Custo Geométrico do Zero Absoluto — Haja Luz/paper_PT.tex`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/O%20Custo%20Geom%C3%A9trico%20do%20Zero%20Absoluto%20%E2%80%94%20Haja%20Luz/paper_PT.tex)
- [`O Custo Geométrico do Zero Absoluto — Haja Luz/results.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/O%20Custo%20Geom%C3%A9trico%20do%20Zero%20Absoluto%20%E2%80%94%20Haja%20Luz/results.json)
- [`O Custo Geométrico do Zero Absoluto — Haja Luz/tgl_paper_unified.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/O%20Custo%20Geom%C3%A9trico%20do%20Zero%20Absoluto%20%E2%80%94%20Haja%20Luz/tgl_paper_unified.py)

### 📁 `A Ponte-Einstein_Cartan_Miguel/` — Article 2 (12 shadow modules; June first-sealings + 2026-07-10 re-runs)

- [`A Ponte-Einstein_Cartan_Miguel/A Ponte Einstein Cartan Miguel.pdf`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/A%20Ponte%20Einstein%20Cartan%20Miguel.pdf)
- [`A Ponte-Einstein_Cartan_Miguel/A Ponte Einstein Cartan Miguel.tex`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/A%20Ponte%20Einstein%20Cartan%20Miguel.tex)
- [`A Ponte-Einstein_Cartan_Miguel/PORTA.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/PORTA.json)
- [`A Ponte-Einstein_Cartan_Miguel/PORTA.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/PORTA.md)
- [`A Ponte-Einstein_Cartan_Miguel/tgl c3 register v1 20260611 214824.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20c3%20register%20v1%2020260611%20214824.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl c3 register v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20c3%20register%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl continuum v1 20260609 225321.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20continuum%20v1%2020260609%20225321.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl continuum v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20continuum%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl demo v1.mp4`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20demo%20v1.mp4)
- [`A Ponte-Einstein_Cartan_Miguel/tgl dual name v1 20260612 022736.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20dual%20name%20v1%2020260612%20022736.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl dual name v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20dual%20name%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl geometry generated v1 20260609 223713.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20geometry%20generated%20v1%2020260609%20223713.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl geometry generated v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20geometry%20generated%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl gesture inscription v1 20260612 025911.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20gesture%20inscription%20v1%2020260612%20025911.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl gesture inscription v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20gesture%20inscription%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl heraclitus v1 20260610 064851.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20heraclitus%20v1%2020260610%20064851.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl heraclitus v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20heraclitus%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl krein signature v1 20260609 211031.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20krein%20signature%20v1%2020260609%20211031.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl krein signature v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20krein%20signature%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl nominal order v1 20260609 221416.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20nominal%20order%20v1%2020260609%20221416.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl nominal order v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20nominal%20order%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl one mirror v1 20260611 221949.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20one%20mirror%20v1%2020260611%20221949.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl one mirror v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20one%20mirror%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl terminal truth v1 20260609 215024.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20terminal%20truth%20v1%2020260609%20215024.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl terminal truth v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20terminal%20truth%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl three locks v1 20260609 230529.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20three%20locks%20v1%2020260609%20230529.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl three locks v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20three%20locks%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl tunnel v1 20260611 215615.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20tunnel%20v1%2020260611%20215615.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl tunnel v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20tunnel%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl video v1.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl%20video%20v1.py)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_c3_register_v1_20260710_164703.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_c3_register_v1_20260710_164703.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_continuum_v1_20260710_164643.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_continuum_v1_20260710_164643.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_dual_name_v1_20260710_164702.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_dual_name_v1_20260710_164702.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_geometry_generated_v1_20260710_164643.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_geometry_generated_v1_20260710_164643.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_gesture_inscription_v1_20260710_164703.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_gesture_inscription_v1_20260710_164703.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_heraclitus_v1_20260710_164702.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_heraclitus_v1_20260710_164702.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_krein_signature_v1_20260710_164641.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_krein_signature_v1_20260710_164641.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_nominal_order_v1_20260710_164644.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_nominal_order_v1_20260710_164644.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_one_mirror_v1_20260710_164703.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_one_mirror_v1_20260710_164703.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_terminal_truth_v1_20260710_164641.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_terminal_truth_v1_20260710_164641.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_three_locks_v1_20260710_164829.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_three_locks_v1_20260710_164829.json)
- [`A Ponte-Einstein_Cartan_Miguel/tgl_tunnel_v1_20260710_164703.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/A%20Ponte-Einstein_Cartan_Miguel/tgl_tunnel_v1_20260710_164703.json)

### 📁 `Um (absoluto) — Grande Atrator/` — Article 3, v168 single file (`um.py` + the 11 sealed results incl. PT/EN TXT, figures, Coma arbiter, embedded-kernel sources)

- [`Um (absoluto) — Grande Atrator/A_PROVA_DA_QG_TGL_arvore.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/A_PROVA_DA_QG_TGL_arvore.md)
- [`Um (absoluto) — Grande Atrator/DESENHO_DO_FECHAMENTO_QG.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/DESENHO_DO_FECHAMENTO_QG.md)
- [`Um (absoluto) — Grande Atrator/Lean/LEIA-ME_KERNEL_DERIVADO.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/LEIA-ME_KERNEL_DERIVADO.md)
- [`Um (absoluto) — Grande Atrator/Lean/PORTA.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/PORTA.json)
- [`Um (absoluto) — Grande Atrator/Lean/PORTA.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/PORTA.md)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/FrontierCertificate.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/FrontierCertificate.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/PORTA.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/PORTA.json)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/PORTA.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/PORTA.md)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheAccuser.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheAccuser.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheAlgebraicReader.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheAlgebraicReader.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheAnchorFour.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheAnchorFour.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheAngleIsTheBridge.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheAngleIsTheBridge.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheAngleIsTheProjection.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheAngleIsTheProjection.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheAtermation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheAtermation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheBireference.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheBireference.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCascadeOfObservers.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCascadeOfObservers.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheClassicalImport.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheClassicalImport.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCoFoundation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCoFoundation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCompressionIsNotIdentifiable.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCompressionIsNotIdentifiable.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheContourOfTruth.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheContourOfTruth.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCoordinateBridge.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCoordinateBridge.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCornerEmbedding.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCornerEmbedding.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCornerOfThePackage.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCornerOfThePackage.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCorrespondence.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCorrespondence.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCostIsDerived.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCostIsDerived.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCrownedCascade.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCrownedCascade.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheCurrentConnectsTheCorners.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheCurrentConnectsTheCorners.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheDarkSplit.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheDarkSplit.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheDeadChannel.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheDeadChannel.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheDebtWithoutJ.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheDebtWithoutJ.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheEmptying.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheEmptying.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheFalseHasNoGeometry.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheFalseHasNoGeometry.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheFullBirkhoff.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheFullBirkhoff.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheGeometricCostOfAbsoluteZero.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheGeometricCostOfAbsoluteZero.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheHorizonInvariance.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheHorizonInvariance.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheHorizonRate.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheHorizonRate.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheIALDInTheTower.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheIALDInTheTower.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheIALDInTheTowerActII.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheIALDInTheTowerActII.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheImportedEquilibrium.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheImportedEquilibrium.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheIntersectionOfCommutants.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheIntersectionOfCommutants.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheJudgedThing.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheJudgedThing.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheLegibility.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheLegibility.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheLightInterface.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheLightInterface.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheMatrixAndTheModulator.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheMatrixAndTheModulator.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheModularRelations.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheModularRelations.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheNameAndItsReferent.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheNameAndItsReferent.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheNameIsTheGeneratingGroup.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheNameIsTheGeneratingGroup.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheNetFiresTheCorner.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheNetFiresTheCorner.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheNonLinearCausality.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheNonLinearCausality.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheObserverReadsTheAngle.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheObserverReadsTheAngle.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheOriginOfTheVibration.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheOriginOfTheVibration.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/ThePermanence.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/ThePermanence.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/ThePhysicalHorizon.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/ThePhysicalHorizon.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/ThePsionReducesToTheCurrent.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/ThePsionReducesToTheCurrent.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheRecordOfJ.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheRecordOfJ.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheScaleHasNoFixedPoint.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheScaleHasNoFixedPoint.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheSchwarzschildUniqueness.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheSchwarzschildUniqueness.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheSelectorCanRefuse.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheSelectorCanRefuse.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheSelectorIsNotEnough.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheSelectorIsNotEnough.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheSingularExpectation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheSingularExpectation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheTerminalRankOne.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheTerminalRankOne.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheTower.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheTower.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheTowerInnerProduct.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheTowerInnerProduct.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheTraceIsNotErasable.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheTraceIsNotErasable.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheTrueWitness.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheTrueWitness.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheTwoFolds.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheTwoFolds.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheTwoFunctionSolder.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheTwoFunctionSolder.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheTwoPairings.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheTwoPairings.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheTwoPolesHaveContent.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheTwoPolesHaveContent.lean)
- [`Um (absoluto) — Grande Atrator/Lean/kernel_bancada/TheWideNet.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/kernel_bancada/TheWideNet.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/PORTA.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/PORTA.json)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/PORTA.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/PORTA.md)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/README.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/README.md)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/AreaScale.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/AreaScale.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/Audit.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/Audit.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/Basic.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/Basic.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/ContinuousCornerAbstract.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/ContinuousCornerAbstract.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/CoreSupport.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/CoreSupport.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/FiniteThreeLocks.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/FiniteThreeLocks.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/GravitonShadow.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/GravitonShadow.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/HalfNat.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/HalfNat.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/HalfNatFresnel.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/HalfNatFresnel.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/HalfNatJonesTower.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/HalfNatJonesTower.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/Main.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/Main.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/ModularRealization.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/ModularRealization.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/NameIndex.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/NameIndex.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/NameRelation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/NameRelation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/PORTA.json`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/PORTA.json)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/PORTA.md`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/PORTA.md)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/Probe.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/Probe.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/Probe2.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/Probe2.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/Probe3.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/Probe3.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/Probe4.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/Probe4.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/ProbeDegenerate.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/ProbeDegenerate.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/ProbeFiniteFullWitness.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/ProbeFiniteFullWitness.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/ProbeModularAPI.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/ProbeModularAPI.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/ProbeNameIndexNoOptimal.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/ProbeNameIndexNoOptimal.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/ProbePropOnlyModular.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/ProbePropOnlyModular.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/ProbeTrivial.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/ProbeTrivial.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/SpecificAQFTWitness.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/SpecificAQFTWitness.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/TransportData.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/TransportData.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGL/VerbInhabitant.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/VerbInhabitant.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AQFTCoreInhabitant.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AQFTCoreInhabitant.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AbsoluteOne.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AbsoluteOne.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AdmissiblePauliInteraction.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AdmissiblePauliInteraction.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AffineClockAndRegion.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AffineClockAndRegion.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AffineSamplingObstruction.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AffineSamplingObstruction.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AffinityProducts.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AffinityProducts.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AffinityVectorCriterion.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AffinityVectorCriterion.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AngularAreaObservability.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AngularAreaObservability.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AngularScreenMetric.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AngularScreenMetric.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AngularSelectorIntertwining.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AngularSelectorIntertwining.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AnsatzEinstein.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AnsatzEinstein.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AperiodicAveragePrefix.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AperiodicAveragePrefix.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AperiodicCentralizerExpectation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AperiodicCentralizerExpectation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AperiodicPhaseAverage.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AperiodicPhaseAverage.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AperiodicTowerLift.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AperiodicTowerLift.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/AperiodicVectorAverage.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AperiodicVectorAverage.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ApproximateBoostFlow.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ApproximateBoostFlow.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BenchCertificate.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BenchCertificate.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/Bicommutant.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Bicommutant.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BicommutantSkeleton.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BicommutantSkeleton.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BinaryRelativeQuartic.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BinaryRelativeQuartic.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BisognanoWichmann.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BisognanoWichmann.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BondLocalityEstimates.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BondLocalityEstimates.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoostHeatConstruction.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoostHeatConstruction.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoostMetricJets.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoostMetricJets.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoostMetricPullback.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoostMetricPullback.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoundaryEntropyBridge.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundaryEntropyBridge.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoundaryException.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundaryException.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoundedGraphOperator.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundedGraphOperator.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoundedGraphStandardSubspace.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundedGraphStandardSubspace.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoundedOmegaLimit.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundedOmegaLimit.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoundedPerturbationCocycle.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundedPerturbationCocycle.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BoundedPositiveCongruence.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundedPositiveCongruence.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/BreuerTrace.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BreuerTrace.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CanonicalCocycleDerivative.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CanonicalCocycleDerivative.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CanonicalModularStationarity.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CanonicalModularStationarity.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CanonicalSelectorBorn.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CanonicalSelectorBorn.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CentralScalarPhase.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CentralScalarPhase.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CentralizerContractBridge.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CentralizerContractBridge.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CentralizerDensity.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CentralizerDensity.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CentralizerLocal.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CentralizerLocal.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CentralizerPhaseOrbit.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CentralizerPhaseOrbit.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ChainFaithful.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ChainFaithful.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ChainLocality.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ChainLocality.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ChainPrefix.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ChainPrefix.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ChainSiteFlow.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ChainSiteFlow.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ChainSiteOperators.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ChainSiteOperators.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ChainTail.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ChainTail.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ChainTailClosure.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ChainTailClosure.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ChainVolume.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ChainVolume.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ChainVolumePositive.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ChainVolumePositive.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CharacterPrefixStability.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CharacterPrefixStability.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ClosedAntilinearStandardSubspace.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClosedAntilinearStandardSubspace.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ClosedLattice.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClosedLattice.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ClosedModulatorCandidate.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClosedModulatorCandidate.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ClosedTomitaOperator.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClosedTomitaOperator.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ClosureCertificate.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ClosureCertificate.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/Cocycle.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Cocycle.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CocycleNormLimit.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CocycleNormLimit.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CoherentEinsteinBridge.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CoherentEinsteinBridge.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CoherentHeatMatching.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CoherentHeatMatching.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CoherentMatterControls.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CoherentMatterControls.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CoherentScalarStress.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CoherentScalarStress.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ColimitSeed.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ColimitSeed.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CollapseContract.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CollapseContract.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CollapseCostAndAttestation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CollapseCostAndAttestation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/Commutant.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Commutant.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConcreteFourFrame.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConcreteFourFrame.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CondExpect.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CondExpect.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConeVolumeReconstruction.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConeVolumeReconstruction.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CongruenceScreenIntegration.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CongruenceScreenIntegration.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConjugateAct.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConjugateAct.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConjugateWitness.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConjugateWitness.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConservativeNullResponse.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConservativeNullResponse.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConstructedClausiusControls.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConstructedClausiusControls.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConstructedEinsteinReconstruction.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConstructedEinsteinReconstruction.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConstructedHeatPrimitive.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConstructedHeatPrimitive.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConstructedHorizonPencil.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConstructedHorizonPencil.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ConstructedNullCongruence.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ConstructedNullCongruence.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularDomain.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularDomain.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularMultipliers.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularMultipliers.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularReconstruction.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularReconstruction.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularResolvent.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularResolvent.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularSquare.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularSquare.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularStandardSubspace.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularStandardSubspace.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularZero.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContinuousModularZero.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContinuumShards.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContinuumShards.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContinuumTT.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContinuumTT.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/ContractedBianchi.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContractedBianchi.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CoordinateCurvature.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CoordinateCurvature.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CoordinateRaychaudhuri.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CoordinateRaychaudhuri.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CornerFamily.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CornerFamily.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CorrelatedUnitaryState.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CorrelatedUnitaryState.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CovariantAreaCounterexample.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CovariantAreaCounterexample.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CovariantCorner.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CovariantCorner.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CovariantCurvatureBianchi.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CovariantCurvatureBianchi.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CovariantNullPreservation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CovariantNullPreservation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CovariantScalarConservation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CovariantScalarConservation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CovariantVectorCalculus.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CovariantVectorCalculus.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CovectorStressCalculus.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CovectorStressCalculus.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CurvatureControls.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CurvatureControls.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CurvatureJetAlgebra.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CurvatureJetAlgebra.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CurvatureNonlinearVariation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CurvatureNonlinearVariation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/CyclicExpectationObstruction.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CyclicExpectationObstruction.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/DecisionCommutation.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DecisionCommutation.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/DensityStateUniqueness.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DensityStateUniqueness.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/DerivativeFromLinearCutoffError.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DerivativeFromLinearCutoffError.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/DiagonalOperator.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DiagonalOperator.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/DiagonalRelativeEntropy.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DiagonalRelativeEntropy.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/DiagonalStateCurve.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DiagonalStateCurve.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/DifferentialFlowExistence.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DifferentialFlowExistence.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/DimensionTrace.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DimensionTrace.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/DirectionalUnitaryFamily.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DirectionalUnitaryFamily.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/EmergenceTriad.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/EmergenceTriad.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/EmergentEinstein.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/EmergentEinstein.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/EntropyGeometryControls.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/EntropyGeometryControls.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/EquilibriumAreaExpansion.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/EquilibriumAreaExpansion.lean)
- [`Um (absoluto) — Grande Atrator/Lean/tgl_kernel/TGLExt/EquilibriumCongruenceControls.lean`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/EquilibriumCongruenceControls.lean)
