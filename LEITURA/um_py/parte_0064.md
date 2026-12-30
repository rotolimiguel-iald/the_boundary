<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 64 de 542 · reading edition, part 64 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 81.612 a 83.200 do um.py; bytes [4549622, 5275000) da fonte (o original exato desta faixa: `curl -L -r 4549622-5274999 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0063.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0065.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0064.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 81612        a ∈ theFactorObject P ↔ modularConjugation P t a ∈ theFactorObject P) :=
 81613    ⟨modularFlow_group, modularFlow_strongly_continuous, modularConjugation_preserves_factor P⟩
 81614  
 81615  #print axioms deltaImaginaryPower_spectral
 81616  #print axioms modularConjugation_preserves_state
 81617  #print axioms modular_power_group_and_continuity
 81618  end
 81619  end ChatgptAudit
 81620  ''',
 81621      "TGL/AreaScale.lean":
 81622  r'''import Mathlib
 81623  
 81624  set_option autoImplicit false
 81625  
 81626  /-!
 81627  # Escala de area e equivalencia Planck--Newton   [KERNEL/UNCONDITIONAL, dadas as variaveis]
 81628  
 81629  `A(P) = kappa_A * tau(P)`. Com `S = 1/2`, `tau(P_F) = 1`:
 81630    `eta = S / kappa_A = 1/(2 kappa_A)`,  `2 pi / eta = 4 pi kappa_A`.
 81631  Equivalencia: `2 pi / eta = 8 pi G  ↔  kappa_A = 2 G`  (para `G, kappa_A > 0`).
 81632  
 81633  ISTO NAO AFIRMA QUE `G` FOI DERIVADO. `G` e' entrada fisica medida; a igualdade
 81634  e' uma equivalencia (calibracao) relativa a `G`.
 81635  -/
 81636  
 81637  namespace TGL.AreaScale
 81638  
 81639  /-- Com `S = 1/2`: `eta = S / kappa = (1/2)/kappa = 1/(2 kappa)`. -/
 81640  theorem eta_eq_one_over_two_kappa (kappa : ℝ) :
 81641      (1 / 2) / kappa = 1 / (2 * kappa) := by
 81642    rw [div_div]
 81643  
 81644  /-- Equivalencia de Newton--Planck: `2 pi / (1/(2 kappa)) = 8 pi G  ↔  kappa = 2 G`. -/
 81645  theorem newtonPlanck_equivalence (kappa G : ℝ) (hk : 0 < kappa) (hG : 0 < G) :
 81646      2 * Real.pi / (1 / (2 * kappa)) = 8 * Real.pi * G ↔ kappa = 2 * G := by
 81647    have hlhs : 2 * Real.pi / (1 / (2 * kappa)) = 4 * Real.pi * kappa := by
 81648      rw [one_div, div_eq_mul_inv, inv_inv]; ring
 81649    rw [hlhs]
 81650    constructor
 81651    · intro h
 81652      have h4pi : (4 * Real.pi) ≠ 0 := by positivity
 81653      have heq : 4 * Real.pi * kappa = 4 * Real.pi * (2 * G) := by rw [h]; ring
 81654      exact mul_left_cancel₀ h4pi heq
 81655    · intro h; rw [h]; ring
 81656  
 81657  /-- Area por face: sob `kappa = 2G`, `A_face = kappa/2 = G`. -/
 81658  theorem face_area_eq_G (kappa G : ℝ) (h : kappa = 2 * G) : kappa / 2 = G := by
 81659    rw [h]; ring
 81660  
 81661  /-- Sob `kappa = 2G`: `eta = (1/2)/(2G) = 1/(4G)`. -/
 81662  theorem halfNat_over_two_faces_eq_quarter (G : ℝ) :
 81663      (1 / 2) / (2 * G) = 1 / (4 * G) := by
 81664    rw [div_div]; congr 1; ring
 81665  
 81666  end TGL.AreaScale
 81667  ''',
 81668      "TGL/Audit.lean":
 81669  ...,  # [EMBUTIDO] fonte Lean 4 · 645.678 B, sha256 072a68f45189b8a5 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGL/Audit.lean
 81670      "TGL/Basic.lean":
 81671  r'''import Mathlib
 81672  
 81673  set_option autoImplicit false
 81674  
 81675  /-!
 81676  # TGL kernel formalization -- root module (v22)
 81677  
 81678  Este arquivo apenas ancora o namespace `TGL`. Cada modulo de conteudo importa
 81679  `Mathlib` e abre seu proprio subnamespace.
 81680  
 81681  Disciplina (v22): nenhum axioma customizado, nenhum `sorry`, nenhum `admit`,
 81682  nenhum `native_decide`, nenhum `unsafe`. As hipoteses do teorema continuo
 81683  aparecem como CAMPOS de uma estrutura (`ContinuousCornerWitness`,
 81684  `TGLSpecificAQFTWitness`), nunca como axiomas globais.
 81685  
 81686  Niveis de estatuto:
 81687    [KERNEL/UNCONDITIONAL]           HalfNat, AreaScale, FiniteThreeLocks
 81688    [KERNEL/CONDITIONAL ON WITNESS]  ContinuousCornerAbstract, SpecificAQFTWitness
 81689    [KNOWN/EXTERNAL]                 BW, Reeh-Schlieder, classificacao III_1 (nao formalizados aqui)
 81690    [HABITADO v135]                  instancia de TGLSpecificAQFTWitness (theSpecificAQFTWitness;
 81691                                     honestidade declarada: U trivial; rep FIEL + cond. espectral seguem nomeadas)
 81692  -/
 81693  
 81694  namespace TGL
 81695  
 81696  end TGL
 81697  ''',
 81698      "TGL/ContinuousCornerAbstract.lean":
 81699  r'''import Mathlib
 81700  
 81701  set_option autoImplicit false
 81702  
 81703  /-!
 81704  # Canto continuo abstrato   [KERNEL/CONDITIONAL ON EXPLICIT WITNESS]
 81705  
 81706  NAO se implementa Tomita--Takesaki aqui. Define-se uma INTERFACE minima como uma
 81707  `structure` cujos campos sao as hipoteses (nenhum axioma global). Os teoremas sao
 81708  incondicionais como LOGICA: para toda testemunha que satisfaz os campos, a
 81709  conclusao segue. Mas NAO provam que a testemunha existe.
 81710  -/
 81711  
 81712  namespace TGL.ContinuousCorner
 81713  
 81714  /-- Testemunha abstrata do canto continuo: core (anel com estrela), traco em
 81715      `ℝ≥0∞`, projetor `P` auto-adjunto idempotente partido em duas faces
 81716      ortogonais de traco igual, com `trace P` positivo e finito.
 81717      As HIPOTESES sao CAMPOS -- nunca axiomas globais. -/
 81718  structure ContinuousCornerWitness where
 81719    Core : Type
 81720    [instRing : Ring Core]
 81721    [instStar : StarRing Core]
 81722    P : Core
 81723    Pplus : Core
 81724    Pminus : Core
 81725    trace : Core → ENNReal
 81726    P_selfAdjoint : star P = P
 81727    P_idempotent : P * P = P
 81728    Pplus_selfAdjoint : star Pplus = Pplus
 81729    Pplus_idempotent : Pplus * Pplus = Pplus
 81730    Pminus_selfAdjoint : star Pminus = Pminus
 81731    Pminus_idempotent : Pminus * Pminus = Pminus
 81732    split : Pplus + Pminus = P
 81733    orthogonal : Pplus * Pminus = 0
 81734    trace_additive_on_split : trace P = trace Pplus + trace Pminus
 81735    trace_P_pos : 0 < trace P
 81736    trace_P_finite : trace P < ⊤
 81737    equal_face_trace : trace Pplus = trace Pminus
 81738  
 81739  namespace ContinuousCornerWitness
 81740  
 81741  variable (W : ContinuousCornerWitness)
 81742  
 81743  /-- Traco normalizado: `trace X / trace P`. -/
 81744  noncomputable def normalizedTrace (X : W.Core) : ENNReal := W.trace X / W.trace W.P
 81745  
 81746  /-- `normalizedTrace(P) = 1` (traco de `P` sobre traco de `P`, positivo e finito). -/
 81747  theorem normalizedTrace_P_eq_one : W.normalizedTrace W.P = 1 := by
 81748    unfold normalizedTrace
 81749    exact ENNReal.div_self W.trace_P_pos.ne' W.trace_P_finite.ne
 81750  
 81751  /-- Fato auxiliar em `ℝ≥0∞`: `a/(2a) = 1/2` para `a ≠ 0`, `a ≠ ⊤`. -/
 81752  private theorem enn_self_div_two_self (a : ENNReal) (ha0 : a ≠ 0) (hat : a ≠ ⊤) :
 81753      a / (2 * a) = 1 / 2 := by
 81754    have h2 : (2 : ENNReal) ≠ 0 := by norm_num
 81755    have h2t : (2 : ENNReal) ≠ ⊤ := by norm_num
 81756    rw [div_eq_mul_inv, ENNReal.mul_inv (Or.inl h2) (Or.inl h2t)]
 81757    calc a * ((2 : ENNReal)⁻¹ * a⁻¹) = (2 : ENNReal)⁻¹ * (a * a⁻¹) := by ring
 81758      _ = (2 : ENNReal)⁻¹ * 1 := by rw [ENNReal.mul_inv_cancel ha0 hat]
 81759      _ = 1 / 2 := by rw [mul_one, one_div]
 81760  
 81761  /-- As duas faces conjugadas tem traco normalizado `1/2`. -/
 81762  theorem equalFaces_normalizedTrace_half :
 81763      W.normalizedTrace W.Pplus = 1 / 2 ∧ W.normalizedTrace W.Pminus = 1 / 2 := by
 81764    have hsum_top : W.trace W.Pplus + W.trace W.Pminus < ⊤ := by
 81765      rw [← W.trace_additive_on_split]; exact W.trace_P_finite
 81766    have hplus_top : W.trace W.Pplus ≠ ⊤ := (ENNReal.add_lt_top.mp hsum_top).1.ne
 81767    have hminus_top : W.trace W.Pminus ≠ ⊤ := (ENNReal.add_lt_top.mp hsum_top).2.ne
 81768    have hP2 : W.trace W.P = 2 * W.trace W.Pplus := by
 81769      rw [W.trace_additive_on_split, W.equal_face_trace]; ring
 81770    have hplus_ne : W.trace W.Pplus ≠ 0 := by
 81771      intro h0
 81772      have hz : W.trace W.P = 0 := by rw [hP2, h0, mul_zero]
 81773      exact W.trace_P_pos.ne' hz
 81774    have hminus_ne : W.trace W.Pminus ≠ 0 := by
 81775      rw [← W.equal_face_trace]; exact hplus_ne
 81776    have hPm : W.trace W.P = 2 * W.trace W.Pminus := by
 81777      rw [W.trace_additive_on_split, ← W.equal_face_trace]; ring
 81778    refine ⟨?_, ?_⟩
 81779    · unfold normalizedTrace; rw [hP2]; exact enn_self_div_two_self _ hplus_ne hplus_top
 81780    · unfold normalizedTrace; rw [hPm]; exact enn_self_div_two_self _ hminus_ne hminus_top
 81781  
 81782  end ContinuousCornerWitness
 81783  
 81784  end TGL.ContinuousCorner
 81785  ''',
 81786      "TGL/CoreSupport.lean":
 81787  r'''import Mathlib
 81788  import TGL.ModularRealization
 81789  import TGL.TransportData
 81790  
 81791  set_option autoImplicit false
 81792  
 81793  /-!
 81794  # O fechamento por separacao de tipos   [KERNEL]   (v32 -- derivacao do operador, auditada)
 81795  
 81796  O ultimo erro era usar `P_F` para DOIS objetos: o SUPORTE que vive no core
 81797  (`q_F ∈ C_W`, desce, e' a unidade do canto) e o ESPELHO que vive na construcao
 81798  basica (`e_Nome ∈ ⟨R_F, e⟩`, NAO desce -- `jones_selector_not_descended` ja' o
 81799  provava). Ligados por transporte: `E₁(e_Nome) = β·q_F`.
 81800  
 81801  O representante MINIMO da classe de kernel dos Three Locks e':
 81802  
 81803      H₃L^min = 1 − q_F      [q_F·H = 0 ; q_F e' a projecao MAXIMA que anula H]
 81804  
 81805  Kernel-checked aqui:
 81806    - a algebra do representante minimo (aniquilacao + maximalidade + auto-adjunto);
 81807    - **`threeLocksFromSupport`**: DADO um suporte (projecao de traco 1 com faces de
 81808      meio-traco), os Three Locks sao HABITAVEIS -- um CONSTRUTOR de termo. O gap do
 81809      habitante pleno fica TIPADO como exatamente quatro entradas [KNOWN-COMPOSED]:
 81810      testemunha-base W + dados modulares D + core C + suporte q_F (BW; Takesaki;
 81811      II∞ hiperfinito difuso; indice de Jones ≥ 4 -- teoremas publicados, NAO
 81812      formalizados na mathlib);
 81813    - `realizationFromSupport`: o empacotamento ate' TGLModularRealization;
 81814    - o PRINCIPIO DE GAUGE DO NOME [DEF/AX, do operador]: Nome-equivalencia de
 81815      torres = mesmo indice e mesmo peso de Markov; os invariantes (peso, indice,
 81816      defeito de transporte) sao funcoes de classe [KERNEL]. O fisico e' a CLASSE;
 81817      o representante e' gauge.
 81818  
 81819  Estatutos (fora do fechamento interno, cada um com nome):
 81820    formalizacao Lean dos teoremas externos = certificacao formal [OPEN];
 81821    escolha fisica localizada/covariante do representante = realizacao fisica
 81822    [GAUGE, nao-matematico]; validacao experimental [INPUT futuro]; levantamento
 81823    ao espaco-tempo curvo = extensao geometrica [OPEN].
 81824    `full_TGL_witness_constructed` PERMANECE false ate' existir termo Lean pleno.
 81825  -/
 81826  
 81827  namespace TGL.CoreSupport
 81828  
 81829  open TGL.SpecificAQFT TGL.ModularRealization TGL.TransportData
 81830  
 81831  section MinimalRepresentative
 81832  
 81833  variable {A : Type} [Ring A] [StarRing A] [Algebra ℂ A]
 81834  
 81835  /-- [KERNEL] O suporte aniquila o representante minimo: `q·(1−q) = 0`. -/
 81836  theorem support_annihilates (q : A) (hq2 : q * q = q) : q * (1 - q) = 0 := by
 81837    rw [mul_sub, mul_one, hq2, sub_self]
 81838  
 81839  /-- [KERNEL] O representante minimo e' auto-adjunto. -/
 81840  theorem hmin_selfadjoint (q : A) (hqs : star q = q) : star (1 - q : A) = 1 - q := by
 81841    rw [star_sub, star_one, hqs]
 81842  
 81843  /-- [KERNEL] MAXIMALIDADE: toda projecao que anula `1−q` esta' sob `q`
 81844      (`r·(1−q)=0 ⟹ r·q = r`) -- `q` E' a projecao espectral do zero, na forma
 81845      enunciavel. -/
 81846  theorem support_maximal (q r : A) (hr : r * (1 - q) = 0) : r * q = r := by
 81847    rw [mul_sub, mul_one, sub_eq_zero] at hr
 81848    exact hr.symm
 81849  
 81850  end MinimalRepresentative
 81851  
 81852  /-- [KERNEL — v32, o CONSTRUTOR do fechamento] Dado o core (DADOS) e um SUPORTE
 81853      `q_F` (projecao nao-nula de traco 1, partida em duas faces ortogonais de
 81854      traco igual), os Three Locks sao HABITAVEIS com o representante minimo
 81855      `H₃L = 1 − q_F`. As hipoteses sao exatamente o que os teoremas EXTERNOS
 81856      [KNOWN: BW + Takesaki + II∞ difuso] fornecem -- o gap esta' TIPADO. -/
 81857  noncomputable def threeLocksFromSupport {W : TGLSpecificAQFTWitness}
 81858      {D : WedgeModularData W} (C : ContinuousCoreData W D)
 81859      (q qp qm : C.Core)
 81860      (hq2 : q * q = q) (hqs : star q = q) (hqne : q ≠ 0)
 81861      (htr1 : C.canonicalTrace q = 1)
 81862      (hp2 : qp * qp = qp) (hps : star qp = qp)
 81863      (hm2 : qm * qm = qm) (hms : star qm = qm)
 81864      (hsum : qp + qm = q) (horto : qp * qm = 0)
 81865      (htradd : C.canonicalTrace q = C.canonicalTrace qp + C.canonicalTrace qm)
 81866      (htreq : C.canonicalTrace qp = C.canonicalTrace qm) :
 81867      ThreeLocksCoreData W D C where
 81868    H3Lt := 1 - q
 81869    H3Lt_selfAdjoint := hmin_selfadjoint q hqs
 81870    PF := q
 81871    PF_selfAdjoint := hqs
 81872    PF_idempotent := hq2
 81873    PF_locks := support_annihilates q hq2
 81874    PF_maximal := fun r _ _ hr => support_maximal q r hr
 81875    PF_nonzero := hqne
 81876    PF_trace_pos := by rw [htr1]; exact zero_lt_one
 81877    PF_trace_finite := by rw [htr1]; exact ENNReal.one_lt_top
 81878    Pplus := qp
 81879    Pminus := qm
 81880    Pplus_selfAdjoint := hps
 81881    Pplus_idempotent := hp2
 81882    Pminus_selfAdjoint := hms
 81883    Pminus_idempotent := hm2
 81884    split := hsum
 81885    orthogonal := horto
 81886    trace_split_additive := htradd
 81887    equal_face_trace := htreq
 81888  
 81889  /-- [KERNEL] O empacotamento: com dimensao infinita + camadas + suporte, a
 81890      REALIZACAO MODULAR e' habitavel. O habitante pleno reduz-se a QUATRO
 81891      entradas [KNOWN-COMPOSED]: W, D, C, q_F. -/
 81892  noncomputable def realizationFromSupport {W : TGLSpecificAQFTWitness}
 81893      (hinf : ¬ FiniteDimensional ℂ W.H)
 81894      (D : WedgeModularData W) (C : ContinuousCoreData W D)
 81895      (q qp qm : C.Core)
 81896      (hq2 : q * q = q) (hqs : star q = q) (hqne : q ≠ 0)
 81897      (htr1 : C.canonicalTrace q = 1)
 81898      (hp2 : qp * qp = qp) (hps : star qp = qp)
 81899      (hm2 : qm * qm = qm) (hms : star qm = qm)
 81900      (hsum : qp + qm = q) (horto : qp * qm = 0)
 81901      (htradd : C.canonicalTrace q = C.canonicalTrace qp + C.canonicalTrace qm)
 81902      (htreq : C.canonicalTrace qp = C.canonicalTrace qm) :
 81903      TGLModularRealization W where
 81904    infiniteHilbert := hinf
 81905    modular := D
 81906    core := C
 81907    threeLocks := threeLocksFromSupport C q qp qm hq2 hqs hqne htr1
 81908      hp2 hps hm2 hms hsum horto htradd htreq
 81909  
 81910  /-! ## O Principio de Gauge do Nome [DEF/AX do operador; invariantes KERNEL] -/
 81911  
 81912  variable {N M Ext : Type}
 81913    [Ring N] [StarRing N] [Algebra ℂ N]
 81914    [Ring M] [StarRing M] [Algebra ℂ M]
 81915    [Ring Ext] [StarRing Ext] [Algebra ℂ Ext]
 81916  
 81917  /-- [DEF/AX] Nome-equivalencia: mesmo peso de Markov e mesmo indice.
 81918      O objeto fisico e' a CLASSE; o representante e' gauge. -/
 81919  def nameGaugeEquiv (T1 T2 : JonesTowerData N M Ext) : Prop :=
 81920    T1.markovWeight = T2.markovWeight ∧ T1.indexVal = T2.indexVal
 81921  
 81922  theorem nameGaugeEquiv_refl (T : JonesTowerData N M Ext) : nameGaugeEquiv T T :=
 81923    ⟨rfl, rfl⟩
 81924  
 81925  theorem nameGaugeEquiv_symm {T1 T2 : JonesTowerData N M Ext}
 81926      (h : nameGaugeEquiv T1 T2) : nameGaugeEquiv T2 T1 :=
 81927    ⟨h.1.symm, h.2.symm⟩
 81928  
 81929  theorem nameGaugeEquiv_trans {T1 T2 T3 : JonesTowerData N M Ext}
 81930      (h12 : nameGaugeEquiv T1 T2) (h23 : nameGaugeEquiv T2 T3) :
 81931      nameGaugeEquiv T1 T3 :=
 81932    ⟨h12.1.trans h23.1, h12.2.trans h23.2⟩
 81933  
 81934  /-- [KERNEL] O DEFEITO DE TRANSPORTE e' invariante de gauge do Nome: torres
 81935      Nome-equivalentes tem o mesmo defeito `β(1−β)·1`. O contraste e' fisico;
 81936      o representante nao e'. -/
 81937  theorem transport_defect_gauge_invariant {T1 T2 : JonesTowerData N M Ext}
 81938      (h : nameGaugeEquiv T1 T2) :
 81939      transportDefect T1.upper T1.eJones = transportDefect T2.upper T2.eJones := by
 81940    rw [transport_defect_of_jones, transport_defect_of_jones, h.1]
 81941  
 81942  end TGL.CoreSupport
 81943  ''',
 81944      "TGL/FiniteThreeLocks.lean":
 81945  r'''import Mathlib
 81946  
 81947  set_option autoImplicit false
 81948  
 81949  /-!
 81950  # Canto finito dos Three Locks   [KERNEL/UNCONDITIONAL, DIMENSAO FINITA]
 81951  
 81952  `H3L = Dc* Dc + Db* Db + Dz* Dz` em `EuclideanSpace ℂ (Fin n)`.
 81953  Provado: auto-adjunto; forma quadratica `= ‖Dc x‖²+‖Db x‖²+‖Dz x‖²`; positivo
 81954  semidefinido; `ker H3L = ker Dc ⊓ ker Db ⊓ ker Dz`. Traco normalizado do canto e
 81955  das faces como razao de dimensoes (`tau_F(P_F)=1`, faces `=1/2`).
 81956  
 81957  ESTE E' UM TEOREMA FINITO-DIMENSIONAL. NAO E' UMA PROVA DE FATOR TIPO III_1.
 81958  
 81959  NOTA: o projetor ortogonal explicito `P_F` entra num segundo passo (a API de
 81960  projecao ortogonal foi renomeada nesta mathlib; ver `TGL/Probe.lean`). O nucleo
 81961  do teorema -- PSD e `ker = interseccao` -- nao depende dele.
 81962  -/
 81963  
 81964  namespace TGL.FiniteThreeLocks
 81965  
 81966  variable {n : ℕ}
 81967  variable (Dc Db Dz : EuclideanSpace ℂ (Fin n) →ₗ[ℂ] EuclideanSpace ℂ (Fin n))
 81968  
 81969  /-- O operador dos Three Locks: soma de tres `D_i^* D_i`. -/
 81970  noncomputable def H3L : EuclideanSpace ℂ (Fin n) →ₗ[ℂ] EuclideanSpace ℂ (Fin n) :=
 81971    LinearMap.adjoint Dc ∘ₗ Dc + LinearMap.adjoint Db ∘ₗ Db + LinearMap.adjoint Dz ∘ₗ Dz
 81972  
 81973  /-- Cada `D^* D` e' auto-adjunto. -/
 81974  theorem isSelfAdjoint_adjoint_comp_self
 81975      (D : EuclideanSpace ℂ (Fin n) →ₗ[ℂ] EuclideanSpace ℂ (Fin n)) :
 81976      IsSelfAdjoint (LinearMap.adjoint D ∘ₗ D) := by
 81977    rw [IsSelfAdjoint, LinearMap.star_eq_adjoint, LinearMap.adjoint_comp,
 81978        LinearMap.adjoint_adjoint]
 81979  
 81980  /-- `H3L` e' auto-adjunto. -/
 81981  theorem H3L_isSelfAdjoint : IsSelfAdjoint (H3L Dc Db Dz) := by
 81982    unfold H3L
 81983    exact ((isSelfAdjoint_adjoint_comp_self Dc).add
 81984            (isSelfAdjoint_adjoint_comp_self Db)).add
 81985            (isSelfAdjoint_adjoint_comp_self Dz)
 81986  
 81987  /-- Forma quadratica: `⟪x, H3L x⟫ = ‖Dc x‖² + ‖Db x‖² + ‖Dz x‖²`. -/
 81988  theorem H3L_quadratic_form (x : EuclideanSpace ℂ (Fin n)) :
 81989      RCLike.re (inner ℂ x (H3L Dc Db Dz x))
 81990        = ‖Dc x‖ ^ 2 + ‖Db x‖ ^ 2 + ‖Dz x‖ ^ 2 := by
 81991    unfold H3L
 81992    simp only [LinearMap.add_apply, LinearMap.comp_apply, inner_add_right,
 81993               LinearMap.adjoint_inner_right, map_add, inner_self_eq_norm_sq]
 81994  
 81995  /-- `H3L` e' positivo semidefinido: `Re ⟪x, H3L x⟫ ≥ 0`. -/
 81996  theorem H3L_posSemidefinite (x : EuclideanSpace ℂ (Fin n)) :
 81997      0 ≤ RCLike.re (inner ℂ x (H3L Dc Db Dz x)) := by
 81998    rw [H3L_quadratic_form]
 81999    positivity
 82000  
 82001  /-- `x ∈ ker H3L ↔ Dc x = 0 ∧ Db x = 0 ∧ Dz x = 0`. -/
 82002  theorem mem_ker_H3L_iff (x : EuclideanSpace ℂ (Fin n)) :
 82003      x ∈ LinearMap.ker (H3L Dc Db Dz) ↔ Dc x = 0 ∧ Db x = 0 ∧ Dz x = 0 := by
 82004    constructor
 82005    · intro hx
 82006      rw [LinearMap.mem_ker] at hx
 82007      have hre : ‖Dc x‖ ^ 2 + ‖Db x‖ ^ 2 + ‖Dz x‖ ^ 2 = 0 := by
 82008        rw [← H3L_quadratic_form Dc Db Dz x, hx, inner_zero_right, map_zero]
 82009      refine ⟨?_, ?_, ?_⟩ <;> rw [← norm_eq_zero] <;>
 82010        nlinarith [norm_nonneg (Dc x), norm_nonneg (Db x), norm_nonneg (Dz x),
 82011          sq_nonneg (‖Dc x‖), sq_nonneg (‖Db x‖), sq_nonneg (‖Dz x‖)]
 82012    · rintro ⟨hc, hb, hz⟩
 82013      rw [LinearMap.mem_ker]
 82014      simp [H3L, LinearMap.add_apply, LinearMap.comp_apply, hc, hb, hz]
 82015  
 82016  /-- `ker H3L = ker Dc ⊓ ker Db ⊓ ker Dz` (a interseccao dos Three Locks). -/
 82017  theorem ker_H3L_eq_threeLocks :
 82018      LinearMap.ker (H3L Dc Db Dz)
 82019        = LinearMap.ker Dc ⊓ LinearMap.ker Db ⊓ LinearMap.ker Dz := by
 82020    ext x
 82021    rw [mem_ker_H3L_iff]
 82022    simp only [Submodule.mem_inf, LinearMap.mem_ker, and_assoc]
 82023  
 82024  /-- Projetor ortogonal sobre `ker H3L` -- o canto dos Three Locks.
 82025      (`Submodule.starProjection` e' a projecao ortogonal como endomorfismo.) -/
 82026  noncomputable def PF : EuclideanSpace ℂ (Fin n) →L[ℂ] EuclideanSpace ℂ (Fin n) :=
 82027    (LinearMap.ker (H3L Dc Db Dz)).starProjection
 82028  
 82029  /-- `P_F` e' idempotente: `P_F ∘ P_F = P_F`. -/
 82030  theorem PF_isProjection : IsIdempotentElem (PF Dc Db Dz) :=
 82031    Submodule.isIdempotentElem_starProjection _
 82032  
 82033  /-- A imagem de `P_F` esta no canto: `P_F x ∈ ker H3L`. -/
 82034  theorem PF_apply_mem (x : EuclideanSpace ℂ (Fin n)) :
 82035      PF Dc Db Dz x ∈ LinearMap.ker (H3L Dc Db Dz) :=
 82036    Submodule.starProjection_apply_mem _ x
 82037  
 82038  /-- `P_F` e' auto-adjunto: `⟪P_F u, v⟫ = ⟪u, P_F v⟫`. -/
 82039  theorem PF_isSelfAdjoint (u v : EuclideanSpace ℂ (Fin n)) :
 82040      inner ℂ (PF Dc Db Dz u) v = inner ℂ u (PF Dc Db Dz v) :=
 82041    Submodule.inner_starProjection_left_eq_right _ u v
 82042  
 82043  /-- `P_F` fixa exatamente o canto: `P_F v = v ↔ v ∈ ker H3L`. -/
 82044  theorem PF_eq_self_iff (v : EuclideanSpace ℂ (Fin n)) :
 82045      PF Dc Db Dz v = v ↔ v ∈ LinearMap.ker (H3L Dc Db Dz) :=
 82046    Submodule.starProjection_eq_self_iff
 82047  
 82048  /-- Dimensao do canto (nucleo de `H3L`). -/
 82049  noncomputable def cornerDim : ℕ := Module.finrank ℂ (LinearMap.ker (H3L Dc Db Dz))
 82050  
 82051  /-- `tau_F(P_F) = 1`: `Tr_F(P_F) = dim F`, logo `dim F / dim F = 1` (canto nao-trivial). -/
 82052  theorem normalizedCornerTrace_PF (h : 0 < cornerDim Dc Db Dz) :
 82053      (cornerDim Dc Db Dz : ℝ) / (cornerDim Dc Db Dz : ℝ) = 1 := by
 82054    have hne : (cornerDim Dc Db Dz : ℝ) ≠ 0 := by exact_mod_cast h.ne'
 82055    exact div_self hne
 82056  
 82057  /-- Faces conjugadas iguais tem traco normalizado `1/2`. -/
 82058  theorem equalConjugateFaces_halfTrace
 82059      (dplus dminus : ℕ)
 82060      (hsplit : dplus + dminus = cornerDim Dc Db Dz)
 82061      (heq : dplus = dminus) (hpos : 0 < cornerDim Dc Db Dz) :
 82062      (dplus : ℝ) / (cornerDim Dc Db Dz : ℝ) = 1 / 2 := by
 82063    have hcd : cornerDim Dc Db Dz = 2 * dplus := by omega
 82064    have hcdR : (cornerDim Dc Db Dz : ℝ) = 2 * (dplus : ℝ) := by exact_mod_cast hcd
 82065    have hdpos : 0 < dplus := by omega
 82066    have hdne : ((dplus : ℝ)) ≠ 0 := by exact_mod_cast hdpos.ne'
 82067    have h2d : (2 * (dplus : ℝ)) ≠ 0 := mul_ne_zero (by norm_num) hdne
 82068    rw [hcdR, div_eq_div_iff h2d (by norm_num : (2 : ℝ) ≠ 0)]
 82069    ring
 82070  
 82071  end TGL.FiniteThreeLocks
 82072  ''',
 82073      "TGL/GravitonShadow.lean":
 82074  r'''import Mathlib
 82075  import TGL.TransportData
 82076  
 82077  set_option autoImplicit false
 82078  
 82079  /-!
 82080  # A sombra finita do graviton   [KERNEL]   (v29 -- bloco solo do codificador)
 82081  
 82082  A identificacao interna do operador ("o graviton e' o par dependente: a ligacao
 82083  psionica carregando a prova de que e' o graviton") ganha sua SOMBRA FINITA
 82084  kernel-checked: no qubit duplo `ℂ²⊗ℂ²` (indexado por `Fin 2 × Fin 2`), o
 82085  projetor de BELL `P_G` (o estado de troca de paridades opostas) satisfaz,
 82086  por prova de kernel:
 82087  
 82088    P_G² = P_G ; P_G* = P_G ; Tr(P_G) = 1            [o projetor-testemunha]
 82089    ptr(P_G) = ½·1                                    [reducao = I/2]
 82090    CCI := 1 − Tr(ptr(P_G)²) = ½                      [a MEIA-NAT de emaranhamento]
 82091    P_G = unidade do proprio canto P_G·M·P_G          [I_F = P_G]
 82092  
 82093  E o CONTROLE que a correcao do operador exigiu: o estado PRODUTO (nao ligado)
 82094  tem `CCI = 0` -- o produto simples nao liga; so' o estado de troca da' a
 82095  Meia-Nat. A distincao Bell-vs-produto e' TEOREMA, nao frase.
 82096  
 82097  Estatutos: a sombra e' [KERNEL] em dimensao finita; a identificacao com o
 82098  graviton FISICO e' [ONTO/CONJ]; o termo no core AQFT (P_G = P_F = e_Nome no
 82099  continuo) segue [OPEN] -- e' exatamente o alvo modelo-especifico do v27.
 82100  SEGUNDO habitante construido do programa (apos a torre da Meia-Nat, v28).
 82101  -/
 82102  
 82103  namespace TGL.GravitonShadow
 82104  
 82105  /-- Traco parcial sobre o segundo fator: `ptr(X) i j = Σ_k X (i,k) (j,k)`. -/
 82106  noncomputable def ptr (X : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :
 82107      Matrix (Fin 2) (Fin 2) ℂ :=
 82108    Matrix.of fun i j => ∑ k : Fin 2, X (i, k) (j, k)
 82109  
 82110  /-- O projetor de BELL: `|G⟩⟨G|` com `|G⟩ = (e₀₀ + e₁₁)/√2` -- entradas
 82111      RACIONAIS `½` nos pares diagonais (sem raizes: o projetor E' o estado,
 82112      operacionalmente). -/
 82113  noncomputable def bellProjector : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
 82114    Matrix.of fun p q => if p.1 = p.2 ∧ q.1 = q.2 then (2⁻¹ : ℂ) else 0
 82115  
 82116  /-- O projetor do estado PRODUTO `|e₀⊗e₀⟩⟨e₀⊗e₀|` (o controle nao-ligado). -/
 82117  noncomputable def productProjector : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ :=
 82118    Matrix.of fun p q => if p = (0, 0) ∧ q = (0, 0) then (1 : ℂ) else 0
 82119  
 82120  /-- `|e₀⟩⟨e₀|` em `M₂` (a reducao do produto). -/
 82121  noncomputable def e00 : Matrix (Fin 2) (Fin 2) ℂ :=
 82122    Matrix.of fun i j => if i = 0 ∧ j = 0 then (1 : ℂ) else 0
 82123  
 82124  /-- [KERNEL] O projetor de Bell e' idempotente. -/
 82125  theorem bell_idem : bellProjector * bellProjector = bellProjector := by
 82126    ext p q
 82127    rw [Matrix.mul_apply, Fintype.sum_prod_type]
 82128    simp only [bellProjector, Matrix.of_apply, Fin.sum_univ_two]
 82129    by_cases h1 : p.1 = p.2 <;> by_cases h2 : q.1 = q.2 <;> simp [h1, h2] <;> norm_num
 82130  
 82131  /-- [KERNEL] O projetor de Bell e' auto-adjunto. -/
 82132  theorem bell_star : star bellProjector = bellProjector := by
 82133    ext p q
 82134    rw [Matrix.star_apply]
 82135    show star (bellProjector q p) = bellProjector p q
 82136    simp only [bellProjector, Matrix.of_apply]
 82137    by_cases h1 : p.1 = p.2 <;> by_cases h2 : q.1 = q.2 <;> simp [h1, h2, star_inv₀]
 82138  
 82139  /-- [KERNEL] `Tr(P_G) = 1` — a forma tracial de `ω(I)=1` no canto do graviton. -/
 82140  theorem bell_trace_one : Matrix.trace bellProjector = 1 := by
 82141    simp [Matrix.trace, bellProjector, Fintype.sum_prod_type, Matrix.diag]
 82142  
 82143  /-- [KERNEL] A reducao do Bell e' `I/2` — maximamente misturada. -/
 82144  theorem bell_reduced_half : ptr bellProjector = (2⁻¹ : ℂ) • 1 := by
 82145    ext i j
 82146    simp only [ptr, bellProjector, Matrix.of_apply, Fin.sum_univ_two,
 82147               Matrix.smul_apply, Matrix.one_apply]
 82148    fin_cases i <;> fin_cases j <;> simp <;> norm_num
 82149  
 82150  /-- [KERNEL] `CCI(Bell) = 1 − Tr(ρ²) = ½` — a MEIA-NAT de emaranhamento. -/
 82151  theorem bell_cci_half :
 82152      1 - Matrix.trace (ptr bellProjector * ptr bellProjector) = 2⁻¹ := by
 82153    rw [bell_reduced_half, smul_mul_smul_comm, one_mul]
 82154    rw [Matrix.trace_smul, Matrix.trace_one]
 82155    norm_num
 82156  
 82157  /-- [KERNEL] `P_G` e' a UNIDADE do proprio canto (`I_F = P_G`): o graviton nao e'
 82158      a identidade global — e' a identidade do lugar que ele mesmo abre. -/
 82159  theorem bell_corner_unit (y : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) :
 82160      bellProjector * (bellProjector * y * bellProjector) = bellProjector * y * bellProjector ∧
 82161      (bellProjector * y * bellProjector) * bellProjector = bellProjector * y * bellProjector := by
 82162    constructor
 82163    · simp only [← mul_assoc, bell_idem]
 82164    · rw [mul_assoc, bell_idem]
 82165  
 82166  /-- [KERNEL — o CONTROLE] A reducao do estado PRODUTO e' pura (`|e₀⟩⟨e₀|`). -/
 82167  theorem product_reduced_pure : ptr productProjector = e00 := by
 82168    ext i j
 82169    simp only [ptr, productProjector, e00, Matrix.of_apply, Fin.sum_univ_two, Prod.ext_iff]
 82170    fin_cases i <;> fin_cases j <;> simp
 82171  
 82172  /-- [KERNEL — o CONTROLE] `CCI(produto) = 0`: o produto simples NAO liga.
 82173      So' o estado de troca da' a Meia-Nat — a correcao do operador, agora teorema. -/
 82174  theorem product_cci_zero :
 82175      1 - Matrix.trace (ptr productProjector * ptr productProjector) = 0 := by
 82176    rw [product_reduced_pure]
 82177    have h2 : e00 * e00 = e00 := by
 82178      ext i j
 82179      rw [Matrix.mul_apply, Fin.sum_univ_two]
 82180      simp only [e00, Matrix.of_apply]
 82181      fin_cases i <;> fin_cases j <;> simp
 82182    rw [h2]
 82183    simp [e00, Matrix.trace, Matrix.diag, Fin.sum_univ_two]
 82184  
 82185  /-- A testemunha-sombra do graviton: o conteudo (o projetor de Bell) carregando
 82186      as provas de que realiza a forma gravitonica finita. -/
 82187  structure GravitonShadowWitness where
 82188    PG : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ
 82189    idem : PG * PG = PG
 82190    selfadj : star PG = PG
 82191    trace_one : Matrix.trace PG = 1
 82192    reduced_half : ptr PG = (2⁻¹ : ℂ) • 1
 82193    cci_half : 1 - Matrix.trace (ptr PG * ptr PG) = 2⁻¹
 82194  
 82195  /-- [KERNEL] O TERMO — o SEGUNDO habitante construido do programa. -/
 82196  noncomputable def canonicalGravitonShadow : GravitonShadowWitness where
 82197    PG := bellProjector
 82198    idem := bell_idem
 82199    selfadj := bell_star
 82200    trace_one := bell_trace_one
 82201    reduced_half := bell_reduced_half
 82202    cci_half := bell_cci_half
 82203  
 82204  /-- O corolario existencial — SOMENTE via `⟨termo⟩`. -/
 82205  theorem canonicalGravitonShadow_exists : Nonempty GravitonShadowWitness :=
 82206    ⟨canonicalGravitonShadow⟩
 82207  
 82208  end TGL.GravitonShadow
 82209  ''',
 82210      "TGL/HalfNat.lean":
 82211  r'''import Mathlib
 82212  
 82213  set_option autoImplicit false
 82214  
 82215  /-!
 82216  # Meia-Nat (Half-Nat) -- ponto fixo auto-conjugado   [KERNEL/UNCONDITIONAL]
 82217  
 82218  A fronteira auto-conjugada `x = 1 - x` forca `x = 1/2`. O passo principal e'
 82219  algebrico (2x = 1), demonstrado por `linarith` -- nao por `norm_num`.
 82220  -/
 82221  
 82222  namespace TGL.HalfNat
 82223  
 82224  /-- A fronteira auto-conjugada `x = 1 - x` tem unico ponto fixo `x = 1/2`. -/
 82225  theorem halfNat_of_selfConjugate (x : ℝ) (h : x = 1 - x) : x = 1 / 2 := by
 82226    linarith
 82227  
 82228  /-- Caracterizacao: `x = 1 - x ↔ x = 1/2`. -/
 82229  theorem selfConjugate_halfNat_unique (x : ℝ) : x = 1 - x ↔ x = 1 / 2 := by
 82230    constructor <;> intro h <;> linarith
 82231  
 82232  end TGL.HalfNat
 82233  ''',
 82234      "TGL/HalfNatFresnel.lean":
 82235  r'''import Mathlib
 82236  
 82237  set_option autoImplicit false
 82238  
 82239  /-!
 82240  # Fresnel → Meia-Nat   [KERNEL]
 82241  
 82242  Teorema 1 [KERNEL/UNCONDITIONAL GIVEN LOSSLESS + PARITY]: numa fronteira sem
 82243  perdas (`R + T = 1`) com paridade de faces (`R = T`), os pesos de Fresnel sao
 82244  forcados a `1/2` -- o ponto fixo auto-conjugado na face optica.
 82245  
 82246  Teorema 2 [KERNEL/CONDITIONAL ON TOTAL ACTION NORMALIZATION]: com o peso de face
 82247  `1/2` e a unidade modular total NORMALIZADA a `1` nat, a acao modular da face e'
 82248  `1/2` nat. Isto NAO e' uma derivacao independente da normalizacao
 82249  `totalAction = 1` -- e' a calibracao declarada [NORM].
 82250  
 82251  Controle numerico Shannon (`H(1/2,1/2) = log 2 ≠ 1/2`): mantido como controle
 82252  conceitual REJEITADO da rota entropica; estatuto no um.py:
 82253  `KNOWN_NUMERIC_CONTROL_NOT_KERNEL_PROVED` (nao formalizado aqui).
 82254  -/
 82255  
 82256  namespace TGL.HalfNatFresnel
 82257  
 82258  /-- Fresnel auto-conjugado: sem perdas + paridade ⟹ pesos `1/2`. -/
 82259  theorem fresnel_selfConjugate_half (R T : ℝ)
 82260      (hlossless : R + T = 1) (hparity : R = T) :
 82261      R = 1 / 2 ∧ T = 1 / 2 := by
 82262    constructor <;> linarith
 82263  
 82264  /-- Calibracao da Meia-Nat: peso de face `1/2` sobre acao total normalizada a `1`
 82265      da' acao de face `1/2` nat. CONDICIONAL a `totalAction = 1` [NORM]. -/
 82266  theorem modular_action_halfNat (faceWeight totalAction : ℝ)
 82267      (hface : faceWeight = 1 / 2) (htotal : totalAction = 1) :
 82268      faceWeight * totalAction = 1 / 2 := by
 82269    simp [hface, htotal]
 82270  
 82271  end TGL.HalfNatFresnel
 82272  ''',
 82273      "TGL/HalfNatJonesTower.lean":
 82274  r'''import Mathlib
 82275  import TGL.TransportData
 82276  
 82277  set_option autoImplicit false
 82278  
 82279  /-!
 82280  # A torre de Jones da Meia-Nat   [KERNEL]   (v28 -- bloco solo do codificador)
 82281  
 82282  O PRIMEIRO HABITANTE construido de uma camada do programa: a torre finita
 82283  `ℂ ⊆ (Fin 2 → ℂ) ⊆ M₂(ℂ)` com espelho `e = (1/2)·[[1,1],[1,1]]`, peso de
 82284  Markov `1/2` e indice `2` -- um TERMO de `JonesTowerData`, campo a campo,
 82285  sem sorry. Com o termo, os teoremas condicionais do v26 DISPARAM sobre ele:
 82286  o espelho Meia-Nat NAO desce (selector_lives_upstairs INSTANCIADO).
 82287  
 82288  A EXPULSAO DO NOME [KERNEL]: no espelho finito do qubit de fronteira, o peso
 82289  transportado e' `(b, 1−b)`; ele e' MARKOV (multiplo escalar da identidade)
 82290  SE E SOMENTE SE `b = 1/2`. A Meia-Nat e' o UNICO peso de Markov finitamente
 82291  realizavel neste espelho; o peso fisico `β ≠ 1/2` expulsa o espelho do Nome
 82292  para o continuo -- coerente com o fato [KNOWN, ledger] de que indices de
 82293  inclusoes multi-matriciais sao algebricos e `1/β` e' empirico (medido).
 82294  
 82295  Honestidade: este habitante valida as CAMADAS por exibicao (nao-vacuidade
 82296  com conteudo real); ele NAO e' a inclusao-β dos Three Locks (peso 1/2 ≠ β;
 82297  indice 2 ≠ 1/β). Os alvos modelo-especificos do v27 permanecem ABERTOS.
 82298  -/
 82299  
 82300  namespace TGL.HalfNatJonesTower
 82301  
 82302  open TGL.TransportData
 82303  
 82304  abbrev Nc := ℂ
 82305  abbrev Md := Fin 2 → ℂ
 82306  abbrev Ex := Matrix (Fin 2) (Fin 2) ℂ
 82307  
 82308  /-- Inclusao constante `ℂ → ℂ²`. -/
 82309  noncomputable def constIncl : Nc →⋆ₐ[ℂ] Md where
 82310    toFun c := Function.const _ c
 82311    map_one' := rfl
 82312    map_mul' _ _ := rfl
 82313    map_zero' := rfl
 82314    map_add' _ _ := rfl
 82315    commutes' _ := rfl
 82316    map_star' _ := rfl
 82317  
 82318  /-- Esperanca inferior `E₀(f) = (f 0 + f 1)/2` (a media das duas faces). -/
 82319  noncomputable def E0 : Md →ₗ[ℂ] Nc where
 82320    toFun f := (2⁻¹ : ℂ) * (f 0 + f 1)
 82321    map_add' f g := by simp; ring
 82322    map_smul' c f := by simp; ring
 82323  
 82324  /-- Camada inferior: `ℂ ⊆ ℂ²` com a esperanca da media. -/
 82325  noncomputable def lowerCE : ConditionalExpectationData Nc Md where
 82326    incl := constIncl
 82327    incl_injective := fun a b h => congrFun h 0
 82328    E := E0
 82329    E_unital := by
 82330      show (2⁻¹ : ℂ) * ((1 : Md) 0 + (1 : Md) 1) = 1
 82331      norm_num
 82332    E_star := by
 82333      intro f
 82334      show (2⁻¹ : ℂ) * ((star f) 0 + (star f) 1) = star ((2⁻¹ : ℂ) * (f 0 + f 1))
 82335      simp [Pi.star_apply, star_mul', star_add, star_inv₀]
 82336    E_bimodular := by
 82337      intro a b f
 82338      show (2⁻¹ : ℂ) * ((constIncl a * f * constIncl b) 0 + (constIncl a * f * constIncl b) 1)
 82339          = a * ((2⁻¹ : ℂ) * (f 0 + f 1)) * b
 82340      simp [constIncl, Function.const]
 82341      ring
 82342    E_faithful := by
 82343      intro f hf
 82344      have hval : (2⁻¹ : ℂ) * ((star f * f) 0 + (star f * f) 1) = 0 := hf
 82345      have h2 : (2⁻¹ : ℂ) ≠ 0 := by norm_num
 82346      have hsum : star (f 0) * f 0 + star (f 1) * f 1 = 0 := by
 82347        have := (mul_eq_zero.mp hval).resolve_left h2
 82348        simpa [Pi.mul_apply, Pi.star_apply] using this
 82349      have e0 : star (f 0) * f 0 = (Complex.normSq (f 0) : ℂ) := by
 82350        rw [Complex.star_def]; exact Complex.normSq_eq_conj_mul_self.symm
 82351      have e1 : star (f 1) * f 1 = (Complex.normSq (f 1) : ℂ) := by
 82352        rw [Complex.star_def]; exact Complex.normSq_eq_conj_mul_self.symm
 82353      rw [e0, e1] at hsum
 82354      have hr : Complex.normSq (f 0) + Complex.normSq (f 1) = 0 := by exact_mod_cast hsum
 82355      have h00 : Complex.normSq (f 0) = 0 := by
 82356        nlinarith [Complex.normSq_nonneg (f 0), Complex.normSq_nonneg (f 1)]
 82357      have h11 : Complex.normSq (f 1) = 0 := by
 82358        nlinarith [Complex.normSq_nonneg (f 0), Complex.normSq_nonneg (f 1)]
 82359      funext i
 82360      fin_cases i
 82361      · exact Complex.normSq_eq_zero.mp h00
 82362      · exact Complex.normSq_eq_zero.mp h11
 82363  
 82364  /-- Inclusao diagonal `ℂ² → M₂`. -/
 82365  noncomputable def diagIncl : Md →⋆ₐ[ℂ] Ex where
 82366    toFun := Matrix.diagonal
 82367    map_one' := Matrix.diagonal_one
 82368    map_mul' f g := (Matrix.diagonal_mul_diagonal f g).symm
 82369    map_zero' := Matrix.diagonal_zero
 82370    map_add' f g := (Matrix.diagonal_add f g).symm
 82371    commutes' c := by rw [Matrix.algebraMap_eq_diagonal]
 82372    map_star' f := (Matrix.diagonal_conjTranspose f).symm
 82373  
 82374  /-- Esperanca superior `E₁(x) = diagonal de x` (compressao ao referencial). -/
 82375  noncomputable def E1 : Ex →ₗ[ℂ] Md where
 82376    toFun x i := x i i
 82377    map_add' _ _ := rfl
 82378    map_smul' _ _ := rfl
 82379  
 82380  /-- Camada superior: `ℂ² ⊆ M₂` com a compressao diagonal. -/
 82381  noncomputable def upperCE : ConditionalExpectationData Md Ex where
 82382    incl := diagIncl
 82383    incl_injective := fun f g h => funext fun i => by
 82384      have := congrArg (fun m => m i i) h
 82385      simpa [diagIncl, Matrix.diagonal] using this
 82386    E := E1
 82387    E_unital := funext fun i => Matrix.one_apply_eq i
 82388    E_star := fun x => funext fun i => by
 82389      show (star x) i i = star (x i i)
 82390      simp [Matrix.star_apply]
 82391    E_bimodular := by
 82392      intro a b x
 82393      funext i
 82394      show (diagIncl a * x * diagIncl b) i i = (a * (fun j => x j j) * b) i
 82395      simp [diagIncl, Matrix.diagonal_mul, Matrix.mul_diagonal]
 82396    E_faithful := by
 82397      intro x hx
 82398      have hii : ∀ i : Fin 2, (star x * x) i i = 0 := fun i => congrFun hx i
 82399      have hterm : ∀ i k : Fin 2, x k i = 0 := by
 82400        intro i k
 82401        have h := hii i
 82402        rw [Matrix.mul_apply, Fin.sum_univ_two] at h
 82403        have e0 : (star x) i 0 * x 0 i = (Complex.normSq (x 0 i) : ℂ) := by
 82404          rw [Matrix.star_apply, Complex.star_def]
 82405          exact Complex.normSq_eq_conj_mul_self.symm
 82406        have e1 : (star x) i 1 * x 1 i = (Complex.normSq (x 1 i) : ℂ) := by
 82407          rw [Matrix.star_apply, Complex.star_def]
 82408          exact Complex.normSq_eq_conj_mul_self.symm
 82409        rw [e0, e1] at h
 82410        have hr : Complex.normSq (x 0 i) + Complex.normSq (x 1 i) = 0 := by exact_mod_cast h
 82411        have h00 : Complex.normSq (x 0 i) = 0 := by
 82412          nlinarith [Complex.normSq_nonneg (x 0 i), Complex.normSq_nonneg (x 1 i)]
 82413        have h11 : Complex.normSq (x 1 i) = 0 := by
 82414          nlinarith [Complex.normSq_nonneg (x 0 i), Complex.normSq_nonneg (x 1 i)]
 82415        fin_cases k
 82416        · exact Complex.normSq_eq_zero.mp h00
 82417        · exact Complex.normSq_eq_zero.mp h11
 82418      ext k i
 82419      exact hterm i k
 82420  
 82421  /-- O ESPELHO da Meia-Nat: `e = (1/2)·[[1,1],[1,1]]` (o vetor uniforme). -/
 82422  noncomputable def eHalf : Ex := Matrix.of fun _ _ => (2⁻¹ : ℂ)
 82423  
 82424  theorem eHalf_idem : eHalf * eHalf = eHalf := by
 82425    ext i j
 82426    rw [Matrix.mul_apply, Fin.sum_univ_two]
 82427    show (2⁻¹ : ℂ) * 2⁻¹ + 2⁻¹ * 2⁻¹ = 2⁻¹
 82428    norm_num
 82429  
 82430  theorem eHalf_star : star eHalf = eHalf := by
 82431    ext i j
 82432    show star ((2⁻¹ : ℂ)) = (2⁻¹ : ℂ)
 82433    simp [star_inv₀]
 82434  
 82435  /-- A relacao de Jones: `e · diag(f) · e = ι(ι₀(E₀ f)) · e`. -/
 82436  theorem eHalf_jones (f : Md) :
 82437      eHalf * diagIncl f * eHalf = diagIncl (constIncl (E0 f)) * eHalf := by
 82438    ext i j
 82439    simp [eHalf, diagIncl, constIncl, E0, Matrix.mul_apply, Fin.sum_univ_two,
 82440          Matrix.diagonal, Function.const]
 82441    fin_cases i <;> fin_cases j <;> ring
 82442  
 82443  /-- O peso de Markov do espelho: `E₁(e) = (1/2)·1` — a MEIA-NAT. -/
 82444  theorem eHalf_weight : upperCE.E eHalf = ((1 / 2 : ℝ) : ℂ) • (1 : Md) := by
 82445    funext i
 82446    show eHalf i i = ((1 / 2 : ℝ) : ℂ) • (1 : Md) i
 82447    simp [eHalf]
 82448  
 82449  /-- **O PRIMEIRO HABITANTE**: a torre de Jones da Meia-Nat, termo construido
 82450      campo a campo. Peso `1/2`, indice `2`. -/
 82451  noncomputable def halfNatJonesTower : JonesTowerData Nc Md Ex where
 82452    lower := lowerCE
 82453    upper := upperCE
 82454    eJones := eHalf
 82455    eJones_idem := eHalf_idem
 82456    eJones_star := eHalf_star
 82457    jones_relation := eHalf_jones
 82458    markovWeight := 1 / 2
 82459    markovWeight_pos := by norm_num
 82460    markovWeight_lt_one := by norm_num
 82461    dual_expectation_jones := eHalf_weight
 82462    indexVal := 2
 82463    index_eq_inverse_weight := by norm_num
 82464  
 82465  /-- O corolario existencial — SOMENTE via `⟨termo⟩`. -/
 82466  theorem halfNatJonesTower_exists :
 82467      Nonempty (JonesTowerData Nc Md Ex) :=
 82468    ⟨halfNatJonesTower⟩
 82469  
 82470  /-- [KERNEL — v26 DISPARA no termo] O espelho da Meia-Nat NAO desce:
 82471      `selector_lives_upstairs` INSTANCIADO num habitante real. -/
 82472  theorem halfNat_mirror_not_descended :
 82473      halfNatJonesTower.eJones ≠
 82474        halfNatJonesTower.upper.incl (halfNatJonesTower.upper.E halfNatJonesTower.eJones) :=
 82475    jones_selector_not_descended halfNatJonesTower
 82476  
 82477  /-- [KERNEL — estatuto REFINADO na rodada 4 do especialista: o finito NAO expulsa
 82478      o Nome; ele separa o peso GEOMETRICO do peso TRACIAL de Markov]
 82479      O peso transportado do espelho-b do qubit e' `(b, 1−b)`; e' MARKOV (multiplo
 82480      escalar da identidade) ⟺ `b = 1/2`. O que se expulsa e' a IDENTIFICACAO do
 82481      β generico com o traco normalizado rank-one — nao o β em si, que vive
 82482      finitamente como RELACAO (`p·q_β·p = β·p`, ver NameRelation.lean, v30):
 82483      `FINITE_MARKOV_TRACE_EXPELS_ONLY_THE_GENERIC_TRACE_IDENTIFICATION`. -/
 82484  theorem finite_markov_forces_half (b : ℝ) :
 82485      (∃ c : ℂ, (fun i : Fin 2 => if i = 0 then ((b : ℝ) : ℂ) else ((1 - b : ℝ) : ℂ)) =
 82486        fun _ => c) ↔ b = 1 / 2 := by
 82487    constructor
 82488    · rintro ⟨c, hc⟩
 82489      have h0 := congrFun hc 0
 82490      have h1 := congrFun hc 1
 82491      simp at h0 h1
 82492      have hb : ((b : ℝ) : ℂ) = 1 - ((b : ℝ) : ℂ) := h0.trans h1.symm
 82493      have hbr : b = 1 - b := by exact_mod_cast hb
 82494      linarith
 82495    · intro hb
 82496      refine ⟨((1 / 2 : ℝ) : ℂ), funext fun i => ?_⟩
 82497      fin_cases i <;> norm_num [hb]
 82498  
 82499  end TGL.HalfNatJonesTower
 82500  ''',
 82501      "TGL/Main.lean":
 82502  r'''import TGL.Basic
 82503  import TGL.HalfNat
 82504  import TGL.AreaScale
 82505  import TGL.FiniteThreeLocks
 82506  import TGL.ContinuousCornerAbstract
 82507  import TGL.SpecificAQFTWitness
 82508  import TGL.ModularRealization
 82509  import TGL.HalfNatFresnel
 82510  import TGL.VerbInhabitant
 82511  import TGL.TransportData
 82512  import TGL.NameIndex
 82513  import TGL.HalfNatJonesTower
 82514  import TGL.GravitonShadow
 82515  import TGL.NameRelation
 82516  import TGL.CoreSupport
 82517  import TGL.Audit
 82518  
 82519  set_option autoImplicit false
 82520  
 82521  /-!
 82522  # Agregador do projeto TGL kernel (v22)
 82523  
 82524  Importa todos os modulos. A biblioteca `TGL` (raiz `TGL.lean`) tambem os importa;
 82525  este arquivo existe para conformidade com a estrutura declarada do projeto.
 82526  -/
 82527  
 82528  namespace TGL.Main
 82529  
 82530  end TGL.Main
 82531  ''',
 82532      "TGL/ModularRealization.lean":
 82533  r'''import Mathlib
 82534  import TGL.SpecificAQFTWitness
 82535  import TGL.ContinuousCornerAbstract
 82536  
 82537  set_option autoImplicit false
 82538  
 82539  /-!
 82540  # Realizacao modular por DADOS   [KERNEL/CONDITIONAL]   full_witness_constructed = false
 82541  
 82542  v24 -- ESVAZIAR A QUARENTENA SEM FABRICAR A TESTEMUNHA.
 82543  
 82544  A antiga `TGLWitnessModularObligations` (campos `: Prop`) foi SUBSTITUIDA por tres
 82545  camadas de DADOS dependentes: cada obrigacao modular agora exige o OBJETO concreto
 82546  e EQUACOES concretas sobre ele -- nenhum campo-rotulo `: Prop` resta. Regra:
 82547  
 82548      permitido : h : PF * PF = PF          (proposicao concreta sobre dados)
 82549      proibido  : wedge_typeIII1 : Prop     (forma vazia, preenchivel com True)
 82550  
 82551  O que a mathlib ainda NAO enuncia (tipo III_1, Bisognano--Wichmann como conteudo
 82552  geometrico do fluxo, teoria de afiliacao ilimitada, split modular agindo no core)
 82553  NAO virou campo `: Prop`: vive no LEDGER EXTERNO do um.py
 82554  (`external_known_theorems`, status KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED) e so'
 82555  migra para ca' quando ganhar enunciado concreto. Codificacoes minimas honestas
 82556  usadas aqui: fluxo modular como grupo a um parametro de `StarAlgEquiv`; conjugacao
 82557  modular como antiunitario involutivo `H ≃ₛₗᵢ[starRingEnd ℂ] H`; afiliacao de
 82558  `H_3L` via TRANSFORMADA LIMITADA `H3Lt` com o lock de nucleo `PF * H3Lt = 0` e a
 82559  maximalidade de `PF` entre os projetores que anulam `H3Lt`; escala dual do traco
 82560  de Takesaki como equacao `trace (dualAction s x) = e^{-s} * trace x`.
 82561  
 82562  ALVO NOMEADO (TGL_FORM_EQUALS_CONTENT_WITNESS_THEOREM):
 82563      def canonicalFullTGLWitness : FullTGLWitness := ...   -- TERMO (nao construido)
 82564      theorem fullTGLWitness_exists : Nonempty FullTGLWitness := ⟨canonicalFullTGLWitness⟩
 82565  A existencia e' COROLARIO do objeto construido, nunca substituta dele. E' proibido
 82566  provar `Nonempty` por qualquer via que nao seja ⟨termo construido⟩.
 82567  
 82568    -- No inhabitant of FullTGLWitness (nor of any layer) is constructed in v24.
 82569  -/
 82570  
 82571  namespace TGL.ModularRealization
 82572  
 82573  open TGL.SpecificAQFT TGL.ContinuousCorner
 82574  
 82575  /-- Antiunitario concreto: equivalencia isometrica conjugado-linear de `H`. -/
 82576  abbrev Antiunitary (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] :=
 82577    H ≃ₛₗᵢ[starRingEnd ℂ] H
 82578  
 82579  /-- Camada 1A -- DADOS do fluxo modular da cunha: a algebra da cunha (igual, por
 82580      equacao, a `W.net rightWedge`), um grupo a um parametro de automorfismos-*, e
 82581      a conjugacao modular antiunitaria involutiva fixando o vacuo.
 82582      O CONTEUDO geometrico de Bisognano--Wichmann (fluxo = boosts) NAO e' enunciavel
 82583      hoje e permanece no ledger externo [OPEN]. -/
 82584  structure WedgeModularData (W : TGLSpecificAQFTWitness) where
 82585    wedgeAlgebra : VonNeumannAlgebra W.H
 82586    wedgeAlgebra_eq : wedgeAlgebra = W.net rightWedge
 82587    modularFlow : ℝ → (wedgeAlgebra.toStarSubalgebra ≃⋆ₐ[ℂ] wedgeAlgebra.toStarSubalgebra)
 82588    modularFlow_zero : modularFlow 0 = StarAlgEquiv.refl
 82589    modularFlow_add : ∀ s t : ℝ, modularFlow (s + t) = (modularFlow s).trans (modularFlow t)
 82590    modularConjugation : Antiunitary W.H
 82591    modularConjugation_involutive : ∀ ξ : W.H, modularConjugation (modularConjugation ξ) = ξ
 82592    modularConjugation_vac : modularConjugation W.vac = W.vac
 82593  
 82594  /-- Camada 1B -- DADOS do core continuo (Takesaki): o tipo `Core` com estrutura
 82595      algebrico-estelar concreta, a inclusao *-algebrica injetiva da algebra da
 82596      cunha, a acao dual a um parametro, e o traco canonico em `ℝ≥0∞` com traco de
 82597      zero nulo, tracialidade, invariancia por estrela e a ESCALA DUAL de Takesaki
 82598      `trace (θ_s x) = e^{-s}·trace x`. A existencia do core significa que ESTES
 82599      dados foram fornecidos -- nao um rotulo `: Prop`. -/
 82600  structure ContinuousCoreData (W : TGLSpecificAQFTWitness) (D : WedgeModularData W) where
 82601    Core : Type
 82602    [instCoreRing : Ring Core]
 82603    [instCoreStarRing : StarRing Core]
 82604    [instCoreAlgebra : Algebra ℂ Core]
 82605    embedding : D.wedgeAlgebra.toStarSubalgebra →⋆ₐ[ℂ] Core
 82606    embedding_injective : Function.Injective embedding
 82607    dualAction : ℝ → (Core ≃⋆ₐ[ℂ] Core)
 82608    dualAction_zero : dualAction 0 = StarAlgEquiv.refl
 82609    dualAction_add : ∀ s t : ℝ, dualAction (s + t) = (dualAction s).trans (dualAction t)
 82610    canonicalTrace : Core → ENNReal
 82611    trace_zero : canonicalTrace 0 = 0
 82612    trace_tracial : ∀ x y : Core, canonicalTrace (x * y) = canonicalTrace (y * x)
 82613    trace_star : ∀ x : Core, canonicalTrace (star x) = canonicalTrace x
 82614    trace_dual_scaling : ∀ (s : ℝ) (x : Core),
 82615      canonicalTrace ((dualAction s) x) = ENNReal.ofReal (Real.exp (-s)) * canonicalTrace x
 82616  
 82617  attribute [instance] ContinuousCoreData.instCoreRing
 82618  attribute [instance] ContinuousCoreData.instCoreStarRing
 82619  attribute [instance] ContinuousCoreData.instCoreAlgebra
 82620  
 82621  /-- Camada 1C -- DADOS dos Three Locks no core: a transformada limitada `H3Lt` de
 82622      `H_3L` (codificacao concreta minima da afiliacao: o operador ilimitado nao e'
 82623      elemento do anel; sua transformada limitada e'), o projetor `P_F` com o lock
 82624      de nucleo `PF * H3Lt = 0` e MAXIMALIDADE entre os projetores que anulam
 82625      `H3Lt` (= projecao espectral do zero, na forma enunciavel), traco positivo e
 82626      finito, e o split em duas faces ortogonais de traco igual. Covariancia de
 82627      Poincare e split pela conjugacao modular AGINDO NO CORE permanecem no ledger
 82628      externo [OPEN] (nao-enunciaveis sem representar o core em um Hilbert).
 82629      NO-GO (kernel-checked abaixo): `P_F` NAO pode ser exigido invariante pela
 82630      acao dual -- a escala de Takesaki forcaria `Tr(P_F) ∈ {0,∞}`; tal campo
 82631      tornaria este tipo VAZIO por definicao (0_abs fabricado por especificacao). -/
 82632  structure ThreeLocksCoreData (W : TGLSpecificAQFTWitness) (D : WedgeModularData W)
 82633      (C : ContinuousCoreData W D) where
 82634    H3Lt : C.Core
 82635    H3Lt_selfAdjoint : star H3Lt = H3Lt
 82636    PF : C.Core
 82637    PF_selfAdjoint : star PF = PF
 82638    PF_idempotent : PF * PF = PF
 82639    PF_locks : PF * H3Lt = 0
 82640    PF_maximal : ∀ q : C.Core, star q = q → q * q = q → q * H3Lt = 0 → q * PF = q
 82641    PF_nonzero : PF ≠ 0
 82642    PF_trace_pos : 0 < C.canonicalTrace PF
 82643    PF_trace_finite : C.canonicalTrace PF < ⊤
 82644    Pplus : C.Core
 82645    Pminus : C.Core
 82646    Pplus_selfAdjoint : star Pplus = Pplus
 82647    Pplus_idempotent : Pplus * Pplus = Pplus
 82648    Pminus_selfAdjoint : star Pminus = Pminus
 82649    Pminus_idempotent : Pminus * Pminus = Pminus
 82650    split : Pplus + Pminus = PF
 82651    orthogonal : Pplus * Pminus = 0
 82652    trace_split_additive : C.canonicalTrace PF = C.canonicalTrace Pplus + C.canonicalTrace Pminus
 82653    equal_face_trace : C.canonicalTrace Pplus = C.canonicalTrace Pminus
 82654  
 82655  /-- A realizacao modular COMPLETA de uma testemunha-base rigida: Hilbert de
 82656      dimensao infinita (condicao NECESSARIA, nao suficiente, para tipo III_1) +
 82657      as tres camadas de dados. -/
 82658  structure TGLModularRealization (W : TGLSpecificAQFTWitness) where
 82659    infiniteHilbert : ¬ FiniteDimensional ℂ W.H
 82660    modular : WedgeModularData W
 82661    core : ContinuousCoreData W modular
 82662    threeLocks : ThreeLocksCoreData W modular core
 82663  
 82664  /-- A TESTEMUNHA FINAL: o par dependente (conteudo, prova de que realiza a forma).
 82665      `1_inscrito` = um TERMO `canonicalFullTGLWitness : FullTGLWitness`
 82666      (NAO construido em v24); `Nonempty` sera' apenas o corolario `⟨termo⟩`. -/
 82667  abbrev FullTGLWitness := Σ W : TGLSpecificAQFTWitness, TGLModularRealization W
 82668  
 82669  /-- O canto continuo abstrato PRODUZIDO pela realizacao modular: a implicacao
 82670      condicional do v22 deixa de ter hipotese muda -- e' composicao real de dados. -/
 82671  noncomputable def cornerOf {W : TGLSpecificAQFTWitness} (R : TGLModularRealization W) :
 82672      ContinuousCornerWitness where
 82673    Core := R.core.Core
 82674    instRing := R.core.instCoreRing
 82675    instStar := R.core.instCoreStarRing
 82676    P := R.threeLocks.PF
 82677    Pplus := R.threeLocks.Pplus
 82678    Pminus := R.threeLocks.Pminus
 82679    trace := R.core.canonicalTrace
 82680    P_selfAdjoint := R.threeLocks.PF_selfAdjoint
 82681    P_idempotent := R.threeLocks.PF_idempotent
 82682    Pplus_selfAdjoint := R.threeLocks.Pplus_selfAdjoint
 82683    Pplus_idempotent := R.threeLocks.Pplus_idempotent
 82684    Pminus_selfAdjoint := R.threeLocks.Pminus_selfAdjoint
 82685    Pminus_idempotent := R.threeLocks.Pminus_idempotent
 82686    split := R.threeLocks.split
 82687    orthogonal := R.threeLocks.orthogonal
 82688    trace_additive_on_split := R.threeLocks.trace_split_additive
 82689    trace_P_pos := R.threeLocks.PF_trace_pos
 82690    trace_P_finite := R.threeLocks.PF_trace_finite
 82691    equal_face_trace := R.threeLocks.equal_face_trace
 82692  
 82693  /-- [KERNEL] NO-GO da invariancia dual: se `P_F` fosse invariante pela acao dual
 82694      (ja' em `s = 1`), a escala de Takesaki `Tr(θ_s x) = e^{-s}·Tr(x)` daria
 82695      `Tr(P_F) = e^{-1}·Tr(P_F)` com `0 < Tr(P_F) < ∞` -- absurdo. Por isso
 82696      `PF_dual_invariant` NAO e' campo de `ThreeLocksCoreData`: o campo tornaria o
 82697      tipo vazio por definicao (a especificacao fabricaria `0_abs`). Detectado pelo
 82698      codificador ao redigir a pergunta ao especialista; agora e' teorema. -/
 82699  theorem dualInvariant_PF_no_go {W : TGLSpecificAQFTWitness} {D : WedgeModularData W}
 82700      (C : ContinuousCoreData W D) (T : ThreeLocksCoreData W D C)
 82701      (hinv : (C.dualAction 1) T.PF = T.PF) : False := by
 82702    have hscale := C.trace_dual_scaling 1 T.PF
 82703    rw [hinv] at hscale
 82704    have hc1 : ENNReal.ofReal (Real.exp (-1)) < 1 := by
 82705      rw [ENNReal.ofReal_lt_one]
 82706      have h : Real.exp (-1) < Real.exp 0 := Real.exp_lt_exp.mpr (by norm_num)
 82707      simp only [Real.exp_zero] at h
 82708      exact h
 82709    have hne0 : C.canonicalTrace T.PF ≠ 0 := T.PF_trace_pos.ne'
 82710    have hnetop : C.canonicalTrace T.PF ≠ ⊤ := T.PF_trace_finite.ne
 82711    have hlt : C.canonicalTrace T.PF * ENNReal.ofReal (Real.exp (-1))
 82712        < C.canonicalTrace T.PF * 1 :=
 82713      ENNReal.mul_lt_mul_right hne0 hnetop hc1
 82714    rw [mul_one, mul_comm] at hlt
 82715    rw [← hscale] at hlt
 82716    exact lt_irrefl _ hlt
 82717  
 82718  /-- [KERNEL] Testemunha completa de dimensao finita e' IMPOSSIVEL (por tipo):
 82719      a camada exige `¬ FiniteDimensional`. Condicao necessaria para III_1 --
 82720      NAO e' uma prova de III_1. -/
 82721  theorem fullWitness_not_finiteDimensional (X : FullTGLWitness) :
 82722      ¬ FiniteDimensional ℂ X.1.H :=
 82723    X.2.infiniteHilbert
 82724  
 82725  /-- [KERNEL] O core de qualquer testemunha completa tem um termo canonico
 82726      concreto: a unidade do anel (sem choice). -/
 82727  theorem fullWitness_core_nonempty (X : FullTGLWitness) : Nonempty X.2.core.Core :=
 82728    ⟨1⟩
 82729  
 82730  /-- [KERNEL/CONDITIONAL ON FullTGLWitness] `P_F` e' nao-nulo, de traco positivo e
 82731      finito -- lido dos DADOS, nao de rotulos. -/
 82732  theorem fullWitness_PF_nonzero_finite (X : FullTGLWitness) :
 82733      X.2.threeLocks.PF ≠ 0 ∧
 82734        0 < X.2.core.canonicalTrace X.2.threeLocks.PF ∧
 82735        X.2.core.canonicalTrace X.2.threeLocks.PF < ⊤ :=
 82736    ⟨X.2.threeLocks.PF_nonzero, X.2.threeLocks.PF_trace_pos, X.2.threeLocks.PF_trace_finite⟩
 82737  
 82738  end TGL.ModularRealization
 82739  
 82740  namespace TGL.SpecificAQFT
 82741  
 82742  open TGL.ModularRealization TGL.ContinuousCorner
 82743  
 82744  /-- Teorema CONDICIONAL (nome preservado desde v22; conteudo AGORA composicional):
 82745      toda realizacao modular de uma testemunha-base rigida produz o canto continuo
 82746      com traco normalizado `1`. Sem hipotese muda: o canto e' `cornerOf R`. -/
 82747  theorem continuousCorner_of_witness {W : TGLSpecificAQFTWitness}
 82748      (R : TGLModularRealization W) :
 82749      (cornerOf R).normalizedTrace (cornerOf R).P = 1 :=
 82750    (cornerOf R).normalizedTrace_P_eq_one
 82751  
 82752  /-- Teorema CONDICIONAL: as duas faces conjugadas do canto produzido tem traco
 82753      normalizado `1/2` (a Meia-Nat tracial da realizacao). -/
 82754  theorem threeLocksCorner_of_witness {W : TGLSpecificAQFTWitness}
 82755      (R : TGLModularRealization W) :
 82756      (cornerOf R).normalizedTrace (cornerOf R).Pplus = 1 / 2 ∧
 82757        (cornerOf R).normalizedTrace (cornerOf R).Pminus = 1 / 2 :=
 82758    (cornerOf R).equalFaces_normalizedTrace_half
 82759  
 82760  end TGL.SpecificAQFT
 82761  ''',
 82762      "TGL/NameIndex.lean":
 82763  r'''import Mathlib
 82764  import TGL.TransportData
 82765  
 82766  set_option autoImplicit false
 82767  
 82768  /-!
 82769  # O Índice do Nome   [KERNEL]   (v27 -- rodada 3 do especialista, auditada)
 82770  
 82771  Tipagem final da intuicao do operador ("o indice do Nome = espelho; o contorno e'
 82772  o indice e a paridade inversa o referencial"), corrigida pelo especialista:
 82773  **o espelho nao e' numericamente o indice; o indice do Nome e' LIDO no espelho.**
 82774    e_Nome = projecao de Jones = espelho ; N_3L ⊂ C_W = contorno ;
 82775    Ind(E_3L) = resistencia do contorno ; J_ref = referencial ;
 82776    U_Π = J·J_ref = paridade inversa LINEARIZADA (produto de duas antiunitarias).
 82777  
 82778  DUAS CORRECOES FISCAIS ENCODADAS:
 82779  (1) [REFUTED] a rota Haar/pontos-fixos NAO da' csc²θ universalmente (acao de grupo
 82780      finito ⟹ indice = ordem do grupo). A rota valida e' Pimsner-Popa: a constante
 82781      otima λ(E) e' o INVERSO do indice [KNOWN, Pimsner-Popa 1986; Kosaki 1986];
 82782      `λ(E_3L) = sin²θ` e' o ALVO MODELO-ESPECIFICO, nao um fato de Haar.
 82783  (2) `index · sin²θ = 1` NAO pode ser campo (hipotetizaria a conclusao): aqui
 82784      `ppIndex := 1/ppBest` e' DEFINIDO e a equacao e' CONCLUSAO do teorema.
 82785  
 82786  Kernel-checked aqui:
 82787    - camada da PARIDADE INVERSA: dado γ (StarAlgEquiv linear, γ²=id -- a
 82788      linearizacao U_Π=J·J_ref vive a montante), a media E_Π=(x+γx)/2 e'
 82789      idempotente, unital, γ-invariante, fixa os fixos e e' bimodular sobre eles;
 82790    - camada PIMSNER-POPA: `IsPPLowerBound`, `ppBest = sSup`, `ppIndex = 1/ppBest`;
 82791      otimalidade ⟹ `ppBest = sin²θ` ⟹ **TEOREMA DO INDICE DO NOME**:
 82792      `ppIndex = csc²θ` e `ppIndex · sin²θ = 1` (CONCLUSOES);
 82793    - forma TEMPERLEY-LIEB escalar [UNCONDITIONAL]: δ=1/sinθ; δ⁻²=sin²θ;
 82794      amplitude → (quadrado) → peso → (inversao) → indice.
 82795  
 82796  [MODEL-SPECIFIC TARGET, nao provado aqui]: P_F = e_Nome; E₁(e_Nome)=sin²θ·1;
 82797  sin²θ = constante PP otima de E_3L. Falhas nomeadas: mirror_not_jones,
 82798  markov_weight_not_sin_squared, pimsner_popa_constant_not_optimal,
 82799  reference_parity_not_involutive, no_expectation_exists, index_not_beta.
 82800  Nenhuma instancia e' construida. β jamais literal (θ e' variavel).
 82801  -/
 82802  
 82803  namespace TGL.NameIndex
 82804  
 82805  open TGL.TransportData
 82806  
 82807  /-- Dados da PARIDADE INVERSA linearizada: `γ = Ad(U_Π)` com `U_Π = J·J_ref`
 82808      (produto de duas antiunitarias = linear). O dado exigido e' a involutividade:
 82809      a paridade inversa e' o referencial que compara `J` com `J_ref`. -/
 82810  structure ParityData (A : Type) [Ring A] [StarRing A] [Algebra ℂ A] where
 82811    γ : A ≃⋆ₐ[ℂ] A
 82812    γ_involutive : ∀ x : A, γ (γ x) = x
 82813  
 82814  namespace ParityData
 82815  
 82816  variable {A : Type} [Ring A] [StarRing A] [Algebra ℂ A] (P : ParityData A)
 82817  
 82818  /-- A media de paridade: `E_Π(x) = (x + γ(x))/2` -- a esperanca do referencial. -/
 82819  noncomputable def average (x : A) : A := (2⁻¹ : ℂ) • (x + P.γ x)
 82820  
 82821  theorem γ_average (x : A) : P.γ (P.average x) = P.average x := by
 82822    simp only [average, map_smul, map_add, P.γ_involutive]
 82823    rw [add_comm]
 82824  
 82825  theorem average_idem (x : A) : P.average (P.average x) = P.average x := by
 82826    have h := P.γ_average x
 82827    simp only [average] at h ⊢
 82828    rw [h]
 82829    module
 82830  
 82831  theorem average_of_fixed (x : A) (h : P.γ x = x) : P.average x = x := by
 82832    simp only [average, h]
 82833    module
 82834  
 82835  theorem average_unital : P.average 1 = 1 := by
 82836    simpa [average] using P.average_of_fixed 1 (map_one P.γ)
 82837  
 82838  /-- Bimodularidade sobre os pontos fixos: a media e' uma esperanca sobre o
 82839      subanel do referencial. -/
 82840  theorem average_bimodular (a b x : A) (ha : P.γ a = a) (hb : P.γ b = b) :
 82841      P.average (a * x * b) = a * P.average x * b := by
 82842    simp only [average, map_mul, ha, hb]
 82843    rw [mul_smul_comm, smul_mul_assoc, mul_add, add_mul]
 82844  
 82845  end ParityData
 82846  
 82847  /-- Elemento positivo em forma concreta: `x = y*·y`. -/
 82848  def IsPositiveElem {A : Type} [Ring A] [StarRing A] (x : A) : Prop :=
 82849    ∃ y : A, x = star y * y
 82850  
 82851  /-- Cota inferior de Pimsner-Popa para uma esperanca (em DADOS): para todo
 82852      positivo `x`, `ι(E x) − λ·x` e' positivo (i.e. `E(x) ≥ λx`). -/
 82853  def IsPPLowerBound {M Ext : Type}
 82854      [Ring M] [StarRing M] [Algebra ℂ M]
 82855      [Ring Ext] [StarRing Ext] [Algebra ℂ Ext]
 82856      (D : ConditionalExpectationData M Ext) (lam : ℝ) : Prop :=
 82857    ∀ x : Ext, IsPositiveElem x → IsPositiveElem (D.incl (D.E x) - (lam : ℂ) • x)
 82858  
 82859  variable {M Ext : Type}
 82860    [Ring M] [StarRing M] [Algebra ℂ M]
 82861    [Ring Ext] [StarRing Ext] [Algebra ℂ Ext]
 82862  
 82863  /-- A MELHOR constante de Pimsner-Popa (supremo das cotas validas). -/
 82864  noncomputable def ppBest (D : ConditionalExpectationData M Ext) : ℝ :=
 82865    sSup {lam : ℝ | IsPPLowerBound D lam}
 82866  
 82867  /-- O INDICE lido pela constante otima: `Ind = 1/ppBest`
 82868      [KNOWN, Pimsner-Popa 1986: o melhor λ e' o inverso do indice]. DEFINIDO,
 82869      jamais hipotetizado. -/
 82870  noncomputable def ppIndex (D : ConditionalExpectationData M Ext) : ℝ :=
 82871    1 / ppBest D
 82872  
 82873  /-- Otimalidade fixa o supremo: se `b` e' cota valida e domina toda cota,
 82874      `ppBest = b`. -/
 82875  theorem ppBest_eq_of_optimal (D : ConditionalExpectationData M Ext) {b : ℝ}
 82876      (hb : IsPPLowerBound D b)
 82877      (hopt : ∀ lam : ℝ, IsPPLowerBound D lam → lam ≤ b) :
 82878      ppBest D = b :=
 82879    IsGreatest.csSup_eq ⟨hb, hopt⟩
 82880  
 82881  /-- **O TEOREMA DO INDICE DO NOME** [KERNEL/CONDITIONAL ON DATA]: se `sin²θ` e'
 82882      cota PP valida E OTIMA da esperanca do contorno, o indice e' `csc²θ`.
 82883      A OTIMALIDADE e' indispensavel (sem ela so' se prova `Ind ≤ csc²θ`). -/
 82884  theorem name_index_eq_csc_sq (D : ConditionalExpectationData M Ext) (θ : ℝ)
 82885      (hpp : IsPPLowerBound D (Real.sin θ ^ 2))
 82886      (hopt : ∀ lam : ℝ, IsPPLowerBound D lam → lam ≤ Real.sin θ ^ 2) :
 82887      ppIndex D = 1 / Real.sin θ ^ 2 := by
 82888    unfold ppIndex
 82889    rw [ppBest_eq_of_optimal D hpp hopt]
 82890  
 82891  /-- A CONCLUSAO (jamais hipotese): `Ind · sin²θ = 1`. No angulo de Miguel
 82892      (`sin²θ_M = β`, com β = α√e em runtime -- variavel aqui):
 82893      `Ind(E_3L) = 1/β`. -/
 82894  theorem name_index_mul_sin_sq (D : ConditionalExpectationData M Ext) (θ : ℝ)
 82895      (hs : Real.sin θ ≠ 0)
 82896      (hpp : IsPPLowerBound D (Real.sin θ ^ 2))
 82897      (hopt : ∀ lam : ℝ, IsPPLowerBound D lam → lam ≤ Real.sin θ ^ 2) :
 82898      ppIndex D * Real.sin θ ^ 2 = 1 := by
 82899    rw [name_index_eq_csc_sq D θ hpp hopt]
 82900    field_simp
 82901  
 82902  /-- Forma Temperley-Lieb escalar [KERNEL/UNCONDITIONAL]: o parametro de loop
 82903      `δ = 1/sinθ` tem `δ⁻² = sin²θ` -- o peso Markov da primeira reflexao. -/
 82904  theorem tl_loop_parameter_sq_inv (θ : ℝ) (hs : Real.sin θ ≠ 0) :
 82905      ((1 / Real.sin θ) ^ 2)⁻¹ = Real.sin θ ^ 2 := by
 82906    field_simp
 82907  
 82908  /-- A cadeia amplitude → peso → indice [KERNEL/UNCONDITIONAL]:
 82909      `amplitude² · indice = indice · peso = 1` com amplitude `= sinθ = √β`,
 82910      peso `= sin²θ = β`, indice `= δ² = csc²θ = 1/β`. -/
 82911  theorem amplitude_weight_index_chain (θ : ℝ) (hs : Real.sin θ ≠ 0) :
 82912      (1 / Real.sin θ) ^ 2 * Real.sin θ ^ 2 = 1 := by
 82913    field_simp
 82914  
 82915  end TGL.NameIndex
 82916  ''',
 82917      "TGL/NameRelation.lean":
 82918  r'''import Mathlib
 82919  import TGL.TransportData
 82920  
 82921  set_option autoImplicit false
 82922  
 82923  /-!
 82924  # O Nome e' a relacao   [KERNEL]   (v30 -- correcao do especialista, auditada)
 82925  
 82926  CORRECAO DE ESTATUTO do v28: **o finito NAO expulsa o Nome** — ele expulsa a
 82927  identificacao indevida entre o peso geometrico de retorno e o peso tracial de
 82928  Markov. O Nome CABE no finito COMO RELACAO:
 82929  
 82930      p·q_β·p = β·p   ;   q_β·p·q_β = β·q_β        [as relacoes locais TL, δ⁻² = β]
 82931  
 82932  com `p = [[1,0],[0,0]]` e `q_β = [[β,s],[s,1−β]]`, `s = √(β(1−β))` — β e' a
 82933  SOBREPOSICAO GEOMETRICA entre os dois espelhos (`β = sin²θ_M`; o angulo
 82934  principal φ satisfaz `cos²φ = β`, i.e. `φ = π/2 − θ_M`: a paridade inversa
 82935  fornece o referencial complementar). O que o finito separa [KERNEL]:
 82936  
 82937      peso geometrico de retorno = β   ;   peso tracial rank-one = 1/2
 82938      coincidem  ⟺  β = 1/2            [o refinamento honesto do v28]
 82939  
 82940  O Nome nao e' `p`, nem `q_β`, nem o numero β isolado: o Nome e' a IDENTIFICACAO
 82941  `p —q_β→ p` com retorno ponderado — o Nome e' Verbo (seletor de defasagem
 82942  algebrico). A matriz ISOLADA e' forma sem denotacao TGL (numeros sem a prova da
 82943  referencia); o PAR com as provas e' conteudo carregando a forma.
 82944  
 82945  TERCEIRO HABITANTE [KERNEL]: a representacao FIEL de TL₃(δ), δ = 1/√β, em
 82946  `M₃(ℝ) = ℝ ⊕ M₂(ℝ)`: `E₁ = 0⊕p`, `E₂ = 0⊕q_β`; os cinco elementos
 82947  `{1, E₁, E₂, E₁E₂, E₂E₁}` sao linearmente independentes para `0<β<1`
 82948  (dim TL₃ = C₃ = 5). β entra como PARAMETRO GENERICO — o valor fisico e' do
 82949  runtime; jamais literal.
 82950  
 82951  Honestidades: a torre de Jones do core NAO esta construida (o proximo gerador
 82952  nasce da PROXIMA construcao basica, nao de translacao modular automatica —
 82953  `e_{i+1} ≠ θ_s(e_i)` sem prova); a falha mais provavel segue
 82954  `INDEX_MATCHES_BUT_NOT_CANONICAL`. Pureza: rank-one NAO e' 0_abs — separa-se
 82955  pureza FECHADA (separavel; CCI=0; autorreferencia) de pureza RELACIONAL
 82956  (Bell; CCI=1/2); o que se expulsa e' a pureza sem alteridade e sem retorno.
 82957  -/
 82958  
 82959  namespace TGL.NameRelation
 82960  
 82961  /-- A sobreposicao: `s = √(β(1−β))`. -/
 82962  noncomputable def s (b : ℝ) : ℝ := Real.sqrt (b * (1 - b))
 82963  
 82964  theorem s_sq {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) : s b * s b = b * (1 - b) :=
 82965    Real.mul_self_sqrt (by nlinarith)
 82966  
 82967  theorem s_ne_zero {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) : s b ≠ 0 := by
 82968    have h : 0 < b * (1 - b) := by nlinarith
 82969    exact (Real.sqrt_pos.mpr h).ne'
 82970  
 82971  /-- O primeiro espelho: `p = [[1,0],[0,0]]`. -/
 82972  noncomputable def p : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, 0]
 82973  
 82974  /-- O espelho do Nome: `q_β = [[β,s],[s,1−β]]` (rank-one sobre `v_β`). -/
 82975  noncomputable def qb (b : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
 82976    !![b, s b; s b, 1 - b]
 82977  
 82978  theorem p_idem : p * p = p := by
 82979    ext i j
 82980    fin_cases i <;> fin_cases j <;>
 82981      simp [p, Matrix.mul_apply, Fin.sum_univ_two]
 82982  
 82983  theorem qb_idem {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) : qb b * qb b = qb b := by
 82984    have hs := s_sq hb0 hb1
 82985    ext i j
 82986    fin_cases i <;> fin_cases j <;>
 82987      simp [qb, Matrix.mul_apply, Fin.sum_univ_two] <;>
 82988      nlinarith [hs]
 82989  
 82990  /-- [KERNEL] O retorno ponderado: `p·q_β·p = β·p` — o Nome como Verbo. -/
 82991  theorem pqp_eq {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) : p * qb b * p = b • p := by
 82992    ext i j
 82993    fin_cases i <;> fin_cases j <;>
 82994      simp [p, qb, Matrix.mul_apply, Fin.sum_univ_two]
 82995  
 82996  /-- [KERNEL] E no outro sentido: `q_β·p·q_β = β·q_β`. -/
 82997  theorem qpq_eq {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) :
 82998      qb b * p * qb b = b • qb b := by
 82999    have hs := s_sq hb0 hb1
 83000    ext i j
 83001    fin_cases i <;> fin_cases j <;>
 83002      simp [p, qb, Matrix.mul_apply, Fin.sum_univ_two] <;>
 83003      nlinarith [hs]
 83004  
 83005  /-- Ambos os espelhos tem traco 1 (peso tracial normalizado 1/2 em `τ₂`). -/
 83006  theorem trace_p : Matrix.trace p = 1 := by
 83007    simp [p, Matrix.trace, Fin.sum_univ_two, Matrix.diag]
 83008  
 83009  theorem trace_qb (b : ℝ) : Matrix.trace (qb b) = 1 := by
 83010    simp [qb, Matrix.trace, Fin.sum_univ_two, Matrix.diag]
 83011  
 83012  /-- [KERNEL — o refinamento honesto do v28] O peso geometrico coincide com o
 83013      peso tracial rank-one (1/2) SE E SOMENTE SE `β = 1/2`. O finito nao expulsa
 83014      o Nome: ele separa as duas quantidades. -/
 83015  theorem geometric_eq_trace_weight_iff {b : ℝ} :
 83016      b • p = ((1 : ℝ) / 2) • p ↔ b = 1 / 2 := by
 83017    constructor
 83018    · intro h
 83019      have h00 := congrArg (fun M => M 0 0) h
 83020      simpa [p] using h00
 83021    · rintro rfl
 83022      rfl
 83023  
 83024  /-! ## O terceiro habitante: TL₃(δ) fiel em `M₃(ℝ)` -/
 83025  
 83026  /-- `E₁ = 0 ⊕ p`. -/
 83027  noncomputable def E1 : Matrix (Fin 3) (Fin 3) ℝ := !![0, 0, 0; 0, 1, 0; 0, 0, 0]
 83028  
 83029  /-- `E₂ = 0 ⊕ q_β`. -/
 83030  noncomputable def E2 (b : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
 83031    !![0, 0, 0; 0, b, s b; 0, s b, 1 - b]
 83032  
 83033  theorem E1_idem : E1 * E1 = E1 := by
 83034    ext i j
 83035    fin_cases i <;> fin_cases j <;>
 83036      simp [E1, Matrix.mul_apply, Fin.sum_univ_three]
 83037  
 83038  theorem E2_idem {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) : E2 b * E2 b = E2 b := by
 83039    have hs := s_sq hb0 hb1
 83040    ext i j
 83041    fin_cases i <;> fin_cases j <;>
 83042      simp [E2, Matrix.mul_apply, Fin.sum_univ_three] <;>
 83043      nlinarith [hs]
 83044  
 83045  /-- [KERNEL] A relacao TL local no nivel 3: `E₁E₂E₁ = β·E₁` (δ⁻² = β). -/
 83046  theorem tl_left {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) :
 83047      E1 * E2 b * E1 = b • E1 := by
 83048    ext i j
 83049    fin_cases i <;> fin_cases j <;>
 83050      simp [E1, E2, Matrix.mul_apply, Fin.sum_univ_three]
 83051  
 83052  theorem tl_right {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) :
 83053      E2 b * E1 * E2 b = b • E2 b := by
 83054    have hs := s_sq hb0 hb1
 83055    ext i j
 83056    fin_cases i <;> fin_cases j <;>
 83057      simp [E1, E2, Matrix.mul_apply, Fin.sum_univ_three] <;>
 83058      nlinarith [hs]
 83059  
 83060  /-- [KERNEL — a FIDELIDADE] Os cinco elementos `{1, E₁, E₂, E₁E₂, E₂E₁}` sao
 83061      linearmente independentes para `0<β<1`: TL₃ (dim = C₃ = 5) entra FIEL em
 83062      `M₃(ℝ)`. O finito carrega a gramatica local do Nome com β generico. -/
 83063  theorem tl3_linearly_independent {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1)
 83064      (c0 c1 c2 c3 c4 : ℝ)
 83065      (h : c0 • (1 : Matrix (Fin 3) (Fin 3) ℝ) + c1 • E1 + c2 • E2 b
 83066          + c3 • (E1 * E2 b) + c4 • (E2 b * E1) = 0) :
 83067      c0 = 0 ∧ c1 = 0 ∧ c2 = 0 ∧ c3 = 0 ∧ c4 = 0 := by
 83068    have hs0 := s_ne_zero hb0 hb1
 83069    have h00 := congrArg (fun M => M 0 0) h
 83070    have h12 := congrArg (fun M => M 1 2) h
 83071    have h21 := congrArg (fun M => M 2 1) h
 83072    have h22 := congrArg (fun M => M 2 2) h
 83073    have h11 := congrArg (fun M => M 1 1) h
 83074    simp [E1, E2, Matrix.mul_apply, Fin.sum_univ_three, Matrix.one_apply] at h00 h12 h21 h22 h11
 83075    have hc0 : c0 = 0 := h00
 83076    have hc2 : c2 = 0 := by
 83077      have : c2 * (1 - b) = 0 := by nlinarith [h22]
 83078      rcases mul_eq_zero.mp this with hc | hb
 83079      · exact hc
 83080      · nlinarith
 83081    have hc3 : c3 = 0 := by
 83082      have : (c2 + c3) * s b = 0 := by nlinarith [h12]
 83083      rcases mul_eq_zero.mp this with hc | hb
 83084      · nlinarith
 83085      · exact absurd hb hs0
 83086    have hc4 : c4 = 0 := by
 83087      have : (c2 + c4) * s b = 0 := by nlinarith [h21]
 83088      rcases mul_eq_zero.mp this with hc | hb
 83089      · nlinarith
 83090      · exact absurd hb hs0
 83091    have hc1 : c1 = 0 := by nlinarith [h11]
 83092    exact ⟨hc0, hc1, hc2, hc3, hc4⟩
 83093  
 83094  /-- O TERCEIRO HABITANTE: a gramatica TL local do Nome, com β GENERICO
 83095      (o valor fisico e' do runtime — jamais literal). -/
 83096  structure TLThreeInhabitant (b : ℝ) where
 83097    hb0 : 0 < b
 83098    hb1 : b < 1
 83099    e1_idem : E1 * E1 = E1
 83100    e2_idem : E2 b * E2 b = E2 b
 83101    tl_l : E1 * E2 b * E1 = b • E1
 83102    tl_r : E2 b * E1 * E2 b = b • E2 b
 83103  
 83104  /-- [KERNEL] O TERMO — para TODO `0<β<1` (o Nome cabe no finito como relacao). -/
 83105  noncomputable def canonicalTLThree {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) :
 83106      TLThreeInhabitant b where
 83107    hb0 := hb0
 83108    hb1 := hb1
 83109    e1_idem := E1_idem
 83110    e2_idem := E2_idem hb0 hb1
 83111    tl_l := tl_left hb0 hb1
 83112    tl_r := tl_right hb0 hb1
 83113  
 83114  /-- O corolario existencial — SOMENTE via `⟨termo⟩`. -/
 83115  theorem canonicalTLThree_exists {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) :
 83116      Nonempty (TLThreeInhabitant b) :=
 83117    ⟨canonicalTLThree hb0 hb1⟩
 83118  
 83119  end TGL.NameRelation
 83120  ''',
 83121      "TGL/Probe.lean":
 83122  r'''import Mathlib
 83123  
 83124  set_option autoImplicit false
 83125  
 83126  /-!
 83127  # Probe -- API de projecao ortogonal (NAO importado pela biblioteca TGL)
 83128  
 83129  RESOLVIDO: a projecao ortogonal como endomorfismo e' `Submodule.starProjection`.
 83130    Submodule.starProjection            : (U : Submodule 𝕜 E) → [U.HasOrthogonalProjection] → E →L[𝕜] E
 83131    Submodule.starProjection_apply_mem  : U.starProjection x ∈ U
 83132    Submodule.starProjection_eq_self_iff: U.starProjection v = v ↔ v ∈ U
 83133    Submodule.isIdempotentElem_starProjection : IsIdempotentElem U.starProjection
 83134  
 83135  FALTA: o nome da AUTO-ADJUNCAO. Candidatos abaixo -- o que existir imprime a
 83136  assinatura; os demais acusam "Unknown constant" (que e' a informacao desejada).
 83137  
 83138  Rodar:  lake env lean TGL/Probe.lean
 83139  -/
 83140  
 83141  #check @Submodule.starProjection_isSelfAdjoint
 83142  #check @Submodule.starProjection_isSymmetric
 83143  #check @Submodule.inner_starProjection_left_eq_right
 83144  #check @Submodule.starProjection_inner_eq
 83145  #check @Submodule.isSelfAdjoint_starProjection
 83146  #check @Submodule.starProjection_adjoint
 83147  ''',
 83148      "TGL/Probe2.lean":
 83149  r'''import Mathlib
 83150  
 83151  set_option autoImplicit false
 83152  
 83153  /-!
 83154  Probe de diagnostico (NAO importado pela biblioteca TGL, nao entra em selo).
 83155  
 83156  RESULTADO DA INVESTIGACAO (mathlib v4.31.0):
 83157    - `inner_self_eq_norm_sq_to_K : inner 𝕜 x x = (‖x‖ : 𝕜) ^ 2`  usa `RCLike.ofReal`;
 83158      misturar isso com `Complex.ofReal` no enunciado da a dois ATOMOS distintos e
 83159      `ring`/`rfl` nao fecham. Solucao: ficar em ℝ via `RCLike.re`.
 83160    - `inner_self_eq_norm_sq : RCLike.re (inner 𝕜 x x) = ‖x‖ ^ 2`  <-- a rota usada.
 83161    - `inner_self_nonneg : 0 ≤ RCLike.re (inner 𝕜 x x)`.
 83162  -/
 83163  
 83164  #check @inner_self_eq_norm_sq_to_K
 83165  #check @inner_self_eq_norm_sq
 83166  #check @inner_self_nonneg
 83167  #check @inner_self_eq_zero
 83168  
 83169  -- a forma SEM coercao (compila)
 83170  example (n : ℕ) (D : EuclideanSpace ℂ (Fin n) →ₗ[ℂ] EuclideanSpace ℂ (Fin n))
 83171      (x : EuclideanSpace ℂ (Fin n)) :
 83172      inner ℂ x (LinearMap.adjoint D (D x)) = inner ℂ (D x) (D x) := by
 83173    rw [LinearMap.adjoint_inner_right]
 83174  
 83175  -- a forma REAL, que evita a coercao ℝ→ℂ (compila)
 83176  example (n : ℕ) (D : EuclideanSpace ℂ (Fin n) →ₗ[ℂ] EuclideanSpace ℂ (Fin n))
 83177      (x : EuclideanSpace ℂ (Fin n)) :
 83178      RCLike.re (inner ℂ (D x) (D x)) = ‖D x‖ ^ 2 :=
 83179    inner_self_eq_norm_sq (D x)
 83180  ''',
 83181      "TGL/Probe3.lean":
 83182  r'''import Mathlib
 83183  
 83184  set_option autoImplicit false
 83185  
 83186  /-!
 83187  # Probe3 -- descoberta de API para a rigidificacao (FASE B)   [DIAGNOSTICO]
 83188  
 83189  Verifica o que EXISTE na mathlib v4.31.0 antes de escrever a estrutura rigida:
 83190  von Neumann algebras, star/adjoint em `H →L[ℂ] H`, SetLike, Dense+span,
 83191  pecas de Minkowski. NAO importado por TGL.lean.
 83192  -/
 83193  
 83194  namespace TGL.Probe3
 83195  
 83196  -- (1) VonNeumannAlgebra existe? membership? coercao a Set?
 83197  #check @VonNeumannAlgebra
 83198  example (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 83199      (A : VonNeumannAlgebra H) (a : H →L[ℂ] H) : Prop := a ∈ A
 83200  example (H : Type) [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
````
