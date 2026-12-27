<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 93 de 484 · reading edition, part 93 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 125.544 a 127.054 do um.py; bytes [7235269, 7304668) da fonte (o original exato desta faixa: `curl -L -r 7235269-7304667 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0092.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0094.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0093.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
125544  set_option linter.unusedSectionVars false
125545  set_option linter.unnecessarySimpa false
125546  
125547  /-!
125548  # O campo Ψ define a morada; a gravidade EMERGE
125549    [TGLExt — v57, a correção lógica do especialista + a ontologia do operador]
125550  
125551  Dois lances corrigem o alvo do v56:
125552  
125553  (1) RESULTADO LÓGICO [do especialista, agora KERNEL]: `ω(I) = 1` NÃO
125554  determina a morada. Contraexemplo: `A₁ = ℂ` com `ω₁ = id` e `A₂ = M₂(ℂ)`
125555  com `ω₂ = ½Tr` são ambos normalizados (`ω(1) = 1`), fiéis, e AMBOS têm
125556  realização GNS completa (termos do v54) — mas as moradas têm dimensões
125557  1 ≠ 4. Logo `ω(I)=1 ⟹ pacote` é SUBDETERMINADO
125558  (`omega_one_underdetermines_home`).
125559  
125560  (2) A ORDEM CORRIGIDA [do operador: "a gravidade quântica não é derivada,
125561  ela é emergente; quem define a morada é o campo Ψ; a morada é o pacote de
125562  Hilbert"]: Ψ ⟶ ω_Ψ ⟶ ℋ_Ψ ⟶ ∇^Ψ ⟶ F_{∇^Ψ} ⟶ gravidade. Aqui o campo
125563  anterior à representação (`PsiHomeData`: a REGRA 𝒪 ↦ ρ_Ψ(𝒪), único dado
125564  primitivo) tem TUDO derivado como def/teorema:
125565  
125566  * ★ o NOME emerge (`PsiHomeData.name` é def) e ★ `ω_Ψ(I) = 1` é TEOREMA
125567    (`name_one`) — a seta vai de Ψ para a normalização, não o contrário;
125568  * ★ a MORADA emerge como TERMO (`PsiHomeData.home` = a realização GNS
125569    completa do v54, fibra a fibra) — autorrepresentação, não circularidade:
125570    Ψ_alg é regra; Ω_Ψ reaparece dentro da morada como seção cíclica;
125571  * ★ o TRANSPORTE emerge (`PsiHomeData.flow` é def) com o NOME FIXADO pelo
125572    próprio transporte (`name_flow_invariant` — Δ_Ψ não é acrescentado à
125573    morada: emerge da posição de Ψ em relação à álgebra) e a lei de
125574    composição do Verbo (`flow_comp`);
125575  * ★ o CANTO ESPECTRAL do campo é fixado pelo transporte emergente
125576    (`flow_fixes_spectral_corner` — composição com v46/v55).
125577  
125578  HONESTIDADE. O aberto corrigido NÃO é "derivar a gravidade de ω(I)=1"
125579  (subdeterminado — item 1); é: **provar que a dinâmica fundamental de Ψ
125580  gera canonicamente (ℋ_Ψ, 𝒟_Ψ, τ_Ψ, e_Ψ)** — `EMERGENT_QG(Ψ)`. As quatro
125581  propriedades do canto e a recuperação da solda JÁ SEGUEM (v55/v56); a
125582  GERAÇÃO canônica dos locks, do traço de Breuer e da solda pela dinâmica
125583  de Ψ é o teorema físico-matemático aberto. A gravidade emergirá da
125584  dinâmica — quando a dinâmica for dada; Ψ é INPUT físico por design (como
125585  α). β JAMAIS entra. Sem sorry, sem axiom. Negativo honesto é resultado.
125586  -/
125587  
125588  namespace TGLExt
125589  
125590  open Matrix
125591  open scoped ComplexOrder MatrixOrder
125592  
125593  noncomputable section
125594  
125595  /-! ## A — o contraexemplo: ω(I)=1 subdetermina a morada [KERNEL] -/
125596  
125597  /-- o Nome normalizado sobre `A₁ = M₁(ℂ) ≅ ℂ`: `ρ₁ = 1` (ω₁ = id). -/
125598  def rhoOne : Matrix (Fin 1) (Fin 1) ℂ := Matrix.diagonal fun _ => 1
125599  
125600  /-- o Nome normalizado sobre `A₂ = M₂(ℂ)`: `ρ₂ = ½·I` (ω₂ = ½Tr). -/
125601  def rhoTwo : Matrix (Fin 2) (Fin 2) ℂ := Matrix.diagonal fun _ => (2 : ℂ)⁻¹
125602  
125603  theorem rhoOne_posDef : rhoOne.PosDef := by
125604    rw [rhoOne, Matrix.posDef_diagonal_iff]
125605    intro i
125606    have : (0 : ℝ) < 1 := one_pos
125607    simpa using Complex.zero_lt_real.mpr this
125608  
125609  theorem rhoTwo_posDef : rhoTwo.PosDef := by
125610    rw [rhoTwo, Matrix.posDef_diagonal_iff]
125611    intro i
125612    have h : (0 : ℝ) < (2 : ℝ)⁻¹ := by norm_num
125613    have := Complex.zero_lt_real.mpr h
125614    simpa using this
125615  
125616  theorem rhoOne_trace : rhoOne.trace = 1 := by
125617    simp [rhoOne]
125618  
125619  theorem rhoTwo_trace : rhoTwo.trace = 1 := by
125620    rw [rhoTwo, Matrix.trace_diagonal]
125621    simp
125622  
125623  /-- [KERNEL] ★ AMBAS as moradas EXISTEM (termos GNS completos do v54):
125624      os dois Nomes normalizados são genuínos — nenhum é degenerado. -/
125625  theorem both_homes_exist :
125626      Nonempty (FiniteNameGNS rhoOne) ∧ Nonempty (FiniteNameGNS rhoTwo) :=
125627    ⟨nameFiniteGNS_exists rhoOne rhoOne_posDef rhoOne_trace,
125628     nameFiniteGNS_exists rhoTwo rhoTwo_posDef rhoTwo_trace⟩
125629  
125630  /-- [KERNEL] ★ ω(I)=1 NÃO DETERMINA A MORADA (o contraexemplo do
125631      especialista como teorema): dois Nomes normalizados fiéis, ambos com
125632      realização GNS completa, cujas moradas têm dimensões 1 ≠ 4. A seta
125633      `ω(I)=1 ⟹ pacote` é SUBDETERMINADA — quem define a morada é o CAMPO. -/
125634  theorem omega_one_underdetermines_home :
125635      gibbs rhoOne 1 = 1 ∧ gibbs rhoTwo 1 = 1 ∧
125636        Module.finrank ℂ (Matrix (Fin 1) (Fin 1) ℂ)
125637          ≠ Module.finrank ℂ (Matrix (Fin 2) (Fin 2) ℂ) := by
125638    refine ⟨gibbs_one rhoOne rhoOne_trace, gibbs_one rhoTwo rhoTwo_trace, ?_⟩
125639    have h1 : Module.finrank ℂ (Matrix (Fin 1) (Fin 1) ℂ) = 1 := by
125640      rw [Module.finrank_matrix]
125641      simp
125642    have h2 : Module.finrank ℂ (Matrix (Fin 2) (Fin 2) ℂ) = 4 := by
125643      rw [Module.finrank_matrix]
125644      simp
125645    rw [h1, h2]
125646    norm_num
125647  
125648  /-! ## B — o campo Ψ anterior à representação: TUDO derivado -/
125649  
125650  variable {Region : Type} {n : Type} [Fintype n] [DecidableEq n]
125651  
125652  /-- O CAMPO ANTERIOR À REPRESENTAÇÃO (Ψ_alg): a REGRA que a cada região dá
125653      a densidade fiel normalizada — o ÚNICO dado primitivo. Nada mais é
125654      campo: Nome, morada, fluxo, KMS e canto são DERIVADOS abaixo. -/
125655  structure PsiHomeData (Region : Type) (n : Type) [Fintype n] [DecidableEq n] where
125656    /-- a regra do campo: `𝒪 ↦ ρ_Ψ(𝒪)`. -/
125657    rho : Region → Matrix n n ℂ
125658    /-- fidelidade fibra a fibra. -/
125659    rho_posDef : ∀ O, (rho O).PosDef
125660    /-- normalização do campo (o Um do campo). -/
125661    rho_trace_one : ∀ O, (rho O).trace = 1
125662  
125663  /-- ★ O NOME EMERGE: `ω_{Ψ,𝒪} = ⟨Ψ_𝒪, ·\,Ψ_𝒪⟩` — def, não campo. -/
125664  def PsiHomeData.name (Ψ : PsiHomeData Region n) (O : Region)
125665      (a : Matrix n n ℂ) : ℂ :=
125666    gibbs (Ψ.rho O) a
125667  
125668  /-- [KERNEL] ★ `ω_Ψ(I) = 1` É TEOREMA (emerge do campo): a normalização
125669      não é axioma da morada — é consequência de Ψ. A correção do
125670      especialista tipada: a seta vai de Ψ para ω(I)=1. -/
125671  theorem PsiHomeData.name_one (Ψ : PsiHomeData Region n) (O : Region) :
125672      Ψ.name O 1 = 1 :=
125673    gibbs_one (Ψ.rho O) (Ψ.rho_trace_one O)
125674  
125675  /-- ★ A MORADA EMERGE COMO TERMO: a realização GNS completa de cada fibra
125676      (o `nameFiniteGNS` do v54) — Ψ define a morada; a morada é o pacote;
125677      Ω_Ψ reaparece dentro dela como seção cíclica (autorrepresentação). -/
125678  noncomputable def PsiHomeData.home (Ψ : PsiHomeData Region n) (O : Region) :
125679      FiniteNameGNS (Ψ.rho O) :=
125680    nameFiniteGNS (Ψ.rho O) (Ψ.rho_posDef O) (Ψ.rho_trace_one O)
125681  
125682  /-- ★ O TRANSPORTE EMERGE: `σ^Ψ` — def, não campo (Δ_Ψ emerge da posição
125683      de Ψ em relação à álgebra; nada é acrescentado à morada). -/
125684  noncomputable def PsiHomeData.flow (Ψ : PsiHomeData Region n) (O : Region)
125685      (t : ℝ) (a : Matrix n n ℂ) : Matrix n n ℂ :=
125686    sigma (Ψ.rho O) t a
125687  
125688  /-- [KERNEL] ★ O NOME É FIXADO PELO TRANSPORTE EMERGENTE: o KMS dinâmico
125689      do campo — `ω_Ψ ∘ σ^Ψ_t = ω_Ψ` (o Verbo do campo preserva o Nome). -/
125690  theorem PsiHomeData.name_flow_invariant (Ψ : PsiHomeData Region n)
125691      (O : Region) (t : ℝ) (a : Matrix n n ℂ) :
125692      Ψ.name O (Ψ.flow O t a) = Ψ.name O a :=
125693    gibbs_sigma (Ψ.rho O) t a
125694  
125695  /-- [KERNEL] ★ a lei de composição do Verbo emergente. -/
125696  theorem PsiHomeData.flow_comp (Ψ : PsiHomeData Region n) (O : Region)
125697      (s t : ℝ) (a : Matrix n n ℂ) :
125698      Ψ.flow O s (Ψ.flow O t a) = Ψ.flow O (s + t) a :=
125699    sigma_sigma (Ψ.rho O) s t a
125700  
125701  /-- [KERNEL] ★ O CANTO ESPECTRAL DO CAMPO É FIXADO PELO SEU TRANSPORTE:
125702      para gerador comutante com ρ_Ψ, o canto `cfc f H` é covariantemente
125703      constante sob `σ^Ψ` (composição v46/v55 na linguagem do campo). -/
125704  theorem PsiHomeData.flow_fixes_spectral_corner (Ψ : PsiHomeData Region n)
125705      (O : Region) {Hm : Matrix n n ℂ} (h : Commute (Ψ.rho O) Hm)
125706      (f : ℝ → ℝ) (t : ℝ) :
125707      Ψ.flow O t (cfc f Hm) = cfc f Hm :=
125708    corner_fixed_by_flow (Ψ.rho O) Hm h f t
125709  
125710  end
125711  
125712  end TGLExt
125713  ''',
125714      "TGLExt/RGStability.lean":
125715  r'''import TGLExt.CornerFamily
125716  
125717  set_option autoImplicit false
125718  set_option linter.unusedSectionVars false
125719  
125720  /-!
125721  # A estabilidade do canto sob renormalização — o gate 8 tipado   [TGLExt — v51]
125722  
125723  A pergunta crucial do roadmap: "o canto P_F·C·P_F é estável sob o fluxo
125724  de renormalização?" — e a conjectura "β_RG ↔ fluxo modular ou sua
125725  projeção". O que este arquivo PROVA [KERNEL]:
125726  
125727  * ★ **O CANTO É PONTO FIXO DA COARSE-GRAINING** (`Ecomp_fixes_cornerProj`):
125728    a esperança condicional do produto cruzado (o passo de
125729    renormalização por blocos) FIXA a família do canto;
125730  * ★ **O CANTO É PONTO FIXO DO FLUXO DISSIPATIVO**
125731    (`dephase_fixes_cornerProj`): o dephasing (v43, o semigrupo de
125732    Davies da casa) NÃO move o canto — composição limpa de
125733    `dephase_fixes_diagonal` (v43) com a diagonalidade do canto (v46);
125734  * junto com `cornerProj_comm_modPow` (v46: o canto comuta com o fluxo
125735    modular do peso dual), o canto é ESTÁVEL sob as TRÊS dinâmicas da
125736    casa: coarse-graining, dissipação e fluxo modular — a resposta
125737    finita à pergunta do gate 8 é SIM;
125738  * ★ **O PASSO DE RG DOBRA O ANIQUILADOR MODULAR**
125739    (`rg_step_doubles_annihilator`): um refinamento diádico da escada
125740    (v45) leva s_n = 2π·2ⁿ em s_{n+1} = 2·s_n — a primeira âncora TIPADA
125741    da conjectura "β_RG ↔ fluxo modular": o passo de escala É um passo
125742    na torre dos aniquiladores modulares.
125743  
125744  **HONESTIDADE.** É a face FINITA da estabilidade de RG. O que segue
125745  OPEN (nomeado): matéria INTERAGENTE genuína (campos de gauge, férmions,
125746  anomalias) e a estabilidade do tipo III₁ sob o fluxo de renormalização
125747  — pesquisa de contínuo. Nota estrutural [leitura]: os teoremas do
125748  produto cruzado (v44) e do canto (v46) valem para G GENÉRICO — a
125749  uniformidade sob extensão de grupo (Z₂ → S₃ → ...) é a forma finita da
125750  estabilidade sob acréscimo de sabor. β JAMAIS entra. Sem sorry, sem
125751  axiom. Negativo honesto é resultado.
125752  -/
125753  
125754  namespace TGLExt
125755  
125756  open Matrix
125757  
125758  noncomputable section
125759  
125760  variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
125761  variable {n : Type} [Fintype n] [DecidableEq n]
125762  
125763  /-! ## A — o canto é ponto fixo da coarse-graining e da dissipação -/
125764  
125765  /-- [KERNEL] ★ A COARSE-GRAINING FIXA O CANTO: `E(P(S)) = P(S)` — a
125766      esperança condicional por blocos (o passo de renormalização do
125767      produto cruzado) não move a família do canto. -/
125768  theorem Ecomp_fixes_cornerProj (S : Finset G) :
125769      Ecomp (cornerProj (n := n) S) = cornerProj S := by
125770    ext p q
125771    rcases eq_or_ne p q with h | h
125772    · subst h
125773      simp [Ecomp_apply]
125774    · have hzero : cornerProj (n := n) S p q = 0 := by
125775        simp [cornerProj_apply, h]
125776      simp only [Ecomp_apply, hzero, ite_self]
125777  
125778  /-- [KERNEL] ★ A DISSIPAÇÃO FIXA O CANTO: `D_t(P(S)) = P(S)` — o
125779      dephasing (o semigrupo de Davies da casa, v43) não move o canto:
125780      composição de `dephase_fixes_diagonal` (v43) com a diagonalidade da
125781      família (v46). Com `cornerProj_comm_modPow` (v46), o canto é estável
125782      sob coarse-graining + dissipação + fluxo modular: a resposta finita
125783      ao gate 8 é SIM. -/
125784  theorem dephase_fixes_cornerProj (g : (G × n) → (G × n) → ℝ)
125785      (hg0 : ∀ p, g p p = 0) (t : ℝ) (S : Finset G) :
125786      dephase g t (cornerProj (n := n) S) = cornerProj S := by
125787    have h : cornerProj (n := n) S
125788        = diagExpect (cornerProj (n := n) S) := by
125789      unfold cornerProj
125790      rw [diagExpect_diagonal]
125791    rw [h, dephase_fixes_diagonal g hg0 t]
125792  
125793  /-! ## B — o passo de RG na torre dos aniquiladores -/
125794  
125795  /-- [KERNEL] ★ O PASSO DE RG DOBRA O ANIQUILADOR: `s_n·2 = s_{n+1}` para
125796      `s_n = 2π·2ⁿ` — um refinamento diádico da escada (v45) é um passo na
125797      torre dos aniquiladores modulares: a primeira âncora TIPADA da
125798      conjectura β_RG ↔ fluxo modular. -/
125799  theorem rg_step_doubles_annihilator (m : ℕ) :
125800      (2 * Real.pi * 2 ^ m) * 2 = 2 * Real.pi * 2 ^ (m + 1) := by
125801    rw [pow_succ]
125802    ring
125803  
125804  end
125805  
125806  end TGLExt
125807  ''',
125808      "TGLExt/SMatrix.lean":
125809  r'''import TGLExt.MarkovTower
125810  
125811  set_option autoImplicit false
125812  
125813  /-!
125814  # A matriz-S da fronteira: 𝒮_∂ = exp(θ·G)   [TGLExt — Teorema S-∂]
125815  
125816  O FECHAMENTO DA MATRIZ-S da casa, no kernel, com ângulo θ GENÉRICO:
125817  
125818  * (S0) o gerador `G = !![0,1;-1,0]`: `G² = −1` e `Gᴴ = −G` — a estrutura
125819    complexa real antissimétrica do canal de dois modos;
125820  * (S1) `exp(θ·G) = S(θ) = cos θ·1 + sin θ·G` — a exponencial do gerador
125821    FECHA na forma cos/sin (diagonalização explícita + fórmula de Euler);
125822  * (S2) unitariedade: `S(θ)ᴴ·S(θ) = 1 = S(θ)·S(θ)ᴴ`;
125823  * (S3) lei de grupo: `S(a)·S(b) = S(a+b)`;
125824  * (S4) espectro EXPLÍCITO: `S(θ) = U·diag(e^{iθ}, e^{−iθ})·U⁻¹` com
125825    `U = !![1,1;i,−i]` — Spec 𝒮_∂ = {e^{±iθ}} em forma construtiva
125826    (autovetores explícitos), sem API de spectrum;
125827  * (S5) amplitudes de espalhamento: `𝓣 = cos θ`, `𝓡 = −sin θ`,
125828    `|𝓡|² = sin²θ`, `|𝓣|² = cos²θ`, `|𝓡|² + |𝓣|² = 1` — o TEOREMA S-∂;
125829  * (S6) leitura de densidade (o canto do v10): `ρ_out = S·E₀₀·Sᴴ` com
125830    `(ρ_out)₁₁ = sin²θ`, `(ρ_out)₀₀ = cos²θ`, `Tr ρ_out = 1` — a matriz-S
125831    como CANAL: o peso refletido é `sin²θ`.
125832  
125833  θ é GENÉRICO e β JAMAIS aparece neste arquivo: a identificação física
125834  `θ_M = arcsin √β`, `|𝓡|² = β = α·√e`, `|𝓣|² = 1−β` é leitura de RUNTIME
125835  (Python, `tgl_paper_unified.py`) — aqui vive só a estrutura provada.
125836  Sem sorry, sem axiom. Negativo honesto é resultado.
125837  -/
125838  
125839  namespace TGLExt
125840  
125841  open Matrix NormedSpace
125842  
125843  noncomputable section
125844  
125845  /-- [KERNEL] O GERADOR DA ROTAÇÃO DE ESPALHAMENTO: a estrutura complexa
125846      real antissimétrica `G = !![0,1;-1,0]` — o "i" matricial do canal de
125847      dois modos da fronteira (propagação ↔ permanência). -/
125848  def Grot : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; -1, 0]
125849  
125850  /-- [KERNEL] A MATRIZ-S DA FRONTEIRA em forma fechada:
125851      `S(θ) = cos θ·1 + sin θ·G`. No runtime da casa θ = θ_M = arcsin √β;
125852      AQUI θ é genérico — β jamais entra no Lean. -/
125853  def Smat (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
125854    (Real.cos θ : ℂ) • 1 + (Real.sin θ : ℂ) • Grot
125855  
125856  /-! ## S0 — o gerador -/
125857  
125858  /-- [KERNEL] `G² = −1`: o gerador é uma estrutura complexa (o "i" do canal). -/
125859  theorem Grot_sq : Grot * Grot = -1 := by
125860    ext i j
125861    fin_cases i <;> fin_cases j <;>
125862      simp [Grot, Matrix.mul_apply, Fin.sum_univ_two]
125863  
125864  /-- [KERNEL] `Gᴴ = −G`: o gerador é real antissimétrico (anti-hermitiano),
125865      logo `θ·G` é skew-adjoint — a raiz da unitariedade de `S(θ)`. -/
125866  theorem Grot_conjTranspose : Grotᴴ = -Grot := by
125867    ext i j
125868    fin_cases i <;> fin_cases j <;>
125869      simp [Grot, Matrix.conjTranspose_apply]
125870  
125871  /-! ## A forma fechada entrada a entrada -/
125872  
125873  /-- A matriz-S em notação explícita: `S(θ) = !![cos θ, sin θ; −sin θ, cos θ]`. -/
125874  theorem Smat_eq (θ : ℝ) :
125875      Smat θ = !![(Real.cos θ : ℂ), (Real.sin θ : ℂ);
125876                  -(Real.sin θ : ℂ), (Real.cos θ : ℂ)] := by
125877    ext i j
125878    fin_cases i <;> fin_cases j <;>
125879      simp [Smat, Grot]
125880  
125881  /-- `S(0) = 1`: ângulo zero, canal transparente. -/
125882  @[simp] theorem Smat_zero : Smat 0 = 1 := by
125883    simp [Smat]
125884  
125885  /-! ## S3 — lei de grupo -/
125886  
125887  /-- [KERNEL] LEI DE GRUPO: `S(a)·S(b) = S(a+b)` — as reflexões modulares
125888      compõem somando o ângulo de mistura. -/
125889  theorem Smat_mul (a b : ℝ) : Smat a * Smat b = Smat (a + b) := by
125890    rw [Smat_eq a, Smat_eq b, Smat_eq (a + b)]
125891    ext i j
125892    fin_cases i <;> fin_cases j <;>
125893      simp [Matrix.mul_apply, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;>
125894      ring
125895  
125896  /-! ## S2 — unitariedade -/
125897  
125898  /-- `S(θ)ᴴ = S(−θ)`: a adjunta é a rotação reversa. -/
125899  theorem Smat_conjTranspose (θ : ℝ) : (Smat θ)ᴴ = Smat (-θ) := by
125900    unfold Smat
125901    rw [Matrix.conjTranspose_add, Matrix.conjTranspose_smul, Matrix.conjTranspose_smul,
125902      Matrix.conjTranspose_one, Grot_conjTranspose, Complex.star_def,
125903      Complex.conj_ofReal, Complex.conj_ofReal, Real.cos_neg, Real.sin_neg,
125904      Complex.ofReal_neg, smul_neg, neg_smul]
125905  
125906  /-- [KERNEL] UNITARIEDADE: `S(θ)ᴴ·S(θ) = 1` — nenhum peso se perde na
125907      fronteira. -/
125908  theorem Smat_conjTranspose_mul (θ : ℝ) : (Smat θ)ᴴ * Smat θ = 1 := by
125909    rw [Smat_conjTranspose, Smat_mul, neg_add_cancel, Smat_zero]
125910  
125911  /-- [KERNEL] UNITARIEDADE (outro lado): `S(θ)·S(θ)ᴴ = 1`. -/
125912  theorem Smat_mul_conjTranspose (θ : ℝ) : Smat θ * (Smat θ)ᴴ = 1 := by
125913    rw [Smat_conjTranspose, Smat_mul, add_neg_cancel, Smat_zero]
125914  
125915  /-- [KERNEL] `S(θ)` é UNITÁRIA (membro de `unitary`). -/
125916  theorem Smat_mem_unitary (θ : ℝ) :
125917      Smat θ ∈ unitary (Matrix (Fin 2) (Fin 2) ℂ) := by
125918    rw [Unitary.mem_iff]
125919    constructor <;> rw [Matrix.star_eq_conjTranspose]
125920    · exact Smat_conjTranspose_mul θ
125921    · exact Smat_mul_conjTranspose θ
125922  
125923  /-! ## S4 — diagonalização explícita: Spec 𝒮_∂ = {e^{iθ}, e^{−iθ}} -/
125924  
125925  /-- A matriz de autovetores `U = !![1,1;i,−i]` (colunas = autovetores de G,
125926      os modos quirais `(1, ±i)` do canal). -/
125927  def Umat : Matrix (Fin 2) (Fin 2) ℂ := !![1, 1; Complex.I, -Complex.I]
125928  
125929  /-- A inversa explícita `U⁻¹ = ½·!![1,−i;1,i]`. -/
125930  def Uinv : Matrix (Fin 2) (Fin 2) ℂ := (2⁻¹ : ℂ) • !![1, -Complex.I; 1, Complex.I]
125931  
125932  theorem Umat_mul_Uinv : Umat * Uinv = 1 := by
125933    have h : Umat * !![1, -Complex.I; 1, Complex.I] = (2 : ℂ) • 1 := by
125934      ext i j
125935      fin_cases i <;> fin_cases j <;>
125936        norm_num [Umat, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply,
125937          Complex.I_mul_I]
125938    rw [Uinv, mul_smul_comm, h, smul_smul]
125939    norm_num
125940  
125941  theorem Uinv_mul_Umat : Uinv * Umat = 1 := by
125942    have h : !![1, -Complex.I; 1, Complex.I] * Umat = (2 : ℂ) • 1 := by
125943      ext i j
125944      fin_cases i <;> fin_cases j <;>
125945        norm_num [Umat, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply,
125946          Complex.I_mul_I]
125947    rw [Uinv, smul_mul_assoc, h, smul_smul]
125948    norm_num
125949  
125950  /-- O gerador diagonalizado: `U·diag(i,−i)·U⁻¹ = G`. -/
125951  theorem Grot_diagonalized :
125952      Umat * Matrix.diagonal ![Complex.I, -Complex.I] * Uinv = Grot := by
125953    have h : Umat * Matrix.diagonal ![Complex.I, -Complex.I]
125954        * !![1, -Complex.I; 1, Complex.I] = (2 : ℂ) • Grot := by
125955      ext i j
125956      fin_cases i <;> fin_cases j <;>
125957        norm_num [Umat, Grot, Matrix.diagonal_vec2, Matrix.mul_apply,
125958          Fin.sum_univ_two, Complex.I_mul_I]
125959    rw [Uinv, mul_smul_comm, h, smul_smul]
125960    norm_num
125961  
125962  /-- `θ·G` diagonalizada: `θ·G = U·diag(iθ,−iθ)·U⁻¹`. -/
125963  theorem smul_Grot_diagonalized (θ : ℝ) :
125964      (θ : ℂ) • Grot
125965        = Umat * Matrix.diagonal ![(θ : ℂ) * Complex.I,
125966            -((θ : ℂ) * Complex.I)] * Uinv := by
125967    have h : Matrix.diagonal ![(θ : ℂ) * Complex.I, -((θ : ℂ) * Complex.I)]
125968        = (θ : ℂ) • Matrix.diagonal ![Complex.I, -Complex.I] := by
125969      ext i j
125970      fin_cases i <;> fin_cases j <;> simp [Matrix.diagonal_vec2]
125971    rw [h, mul_smul_comm, smul_mul_assoc, Grot_diagonalized]
125972  
125973  /-- O núcleo da diagonalização: `U·diag(cos θ + i·sin θ, cos θ − i·sin θ)·U⁻¹
125974      = S(θ)` — as duas fases de Euler recombinam na forma fechada cos/sin. -/
125975  theorem Umat_diag_mul_Uinv (θ : ℝ) :
125976      Umat * Matrix.diagonal ![(Real.cos θ : ℂ) + (Real.sin θ : ℂ) * Complex.I,
125977          (Real.cos θ : ℂ) - (Real.sin θ : ℂ) * Complex.I] * Uinv = Smat θ := by
125978    have hsplit : Matrix.diagonal ![(Real.cos θ : ℂ) + (Real.sin θ : ℂ) * Complex.I,
125979        (Real.cos θ : ℂ) - (Real.sin θ : ℂ) * Complex.I]
125980        = (Real.cos θ : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ)
125981          + (Real.sin θ : ℂ) • Matrix.diagonal ![Complex.I, -Complex.I] := by
125982      ext i j
125983      fin_cases i <;> fin_cases j <;>
125984        simp [Matrix.diagonal_vec2, sub_eq_add_neg]
125985    rw [hsplit]
125986    simp only [mul_add, add_mul, mul_smul_comm, smul_mul_assoc, mul_one]
125987    rw [Umat_mul_Uinv, Grot_diagonalized]
125988    simp only [Smat]
125989  
125990  /-- A fase reversa de Euler: `e^{−iθ} = cos θ − i·sin θ`. -/
125991  theorem exp_neg_ofReal_mul_I (θ : ℝ) :
125992      Complex.exp (-((θ : ℂ) * Complex.I))
125993        = (Real.cos θ : ℂ) - (Real.sin θ : ℂ) * Complex.I := by
125994    have hneg : -((θ : ℂ) * Complex.I) = ((-θ : ℝ) : ℂ) * Complex.I := by
125995      push_cast
125996      ring
125997    rw [hneg, Complex.exp_ofReal_mul_I, Real.cos_neg, Real.sin_neg,
125998      Complex.ofReal_neg]
125999    ring
126000  
126001  /-! ## S1 — a exponencial do gerador FECHA na matriz-S -/
126002  
126003  /-- [KERNEL] TEOREMA S-∂ (forma exponencial): `exp(θ·G) = S(θ)`.
126004      A exponencial do gerador antissimétrico é EXATAMENTE a matriz-S em
126005      forma fechada cos/sin — rota: diagonalização explícita
126006      (`Matrix.exp_conj` + `Matrix.exp_diagonal` + Euler `e^{±iθ}`).
126007      θ genérico; a leitura θ_M = arcsin √β é do runtime. -/
126008  theorem exp_smul_Grot (θ : ℝ) : exp ((θ : ℂ) • Grot) = Smat θ := by
126009    have hU : IsUnit Umat := ⟨⟨Umat, Uinv, Umat_mul_Uinv, Uinv_mul_Umat⟩, rfl⟩
126010    have hUinv : Umat⁻¹ = Uinv := Matrix.inv_eq_right_inv Umat_mul_Uinv
126011    rw [smul_Grot_diagonalized θ, ← hUinv, Matrix.exp_conj _ _ hU,
126012      Matrix.exp_diagonal, hUinv, Pi.exp_def, Matrix.diagonal_fin_two]
126013    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
126014    rw [← Complex.exp_eq_exp_ℂ, Complex.exp_ofReal_mul_I, exp_neg_ofReal_mul_I,
126015      ← Matrix.diagonal_vec2]
126016    exact Umat_diag_mul_Uinv θ
126017  
126018  /-- [KERNEL] ESPECTRO EXPLÍCITO: `S(θ) = U·diag(e^{iθ}, e^{−iθ})·U⁻¹` —
126019      Spec 𝒮_∂ = {e^{±iθ}} na forma construtiva (autovetores explícitos
126020      `(1, ±i)`), sem API de spectrum. -/
126021  theorem Smat_spectral (θ : ℝ) :
126022      Smat θ = Umat * Matrix.diagonal ![Complex.exp ((θ : ℂ) * Complex.I),
126023          Complex.exp (-((θ : ℂ) * Complex.I))] * Uinv := by
126024    rw [Complex.exp_ofReal_mul_I, exp_neg_ofReal_mul_I]
126025    exact (Umat_diag_mul_Uinv θ).symm
126026  
126027  /-! ## S5 — amplitudes de espalhamento: o TEOREMA S-∂ -/
126028  
126029  /-- O modo incidente `e₁ = ![1,0]` (o canal que chega à fronteira). -/
126030  def e1 : Fin 2 → ℂ := ![1, 0]
126031  
126032  /-- O modo refletido `e₂ = ![0,1]` (o canal de retorno). -/
126033  def e2 : Fin 2 → ℂ := ![0, 1]
126034  
126035  /-- [KERNEL] TRANSMISSÃO: `𝓣 = (S(θ)·e₁)₀ = cos θ`. -/
126036  theorem Smat_transmission (θ : ℝ) :
126037      (Smat θ).mulVec e1 0 = (Real.cos θ : ℂ) := by
126038    rw [Smat_eq]
126039    simp [e1, Matrix.mulVec]
126040  
126041  /-- [KERNEL] REFLEXÃO: `𝓡 = (S(θ)·e₁)₁ = −sin θ` — a amplitude que volta. -/
126042  theorem Smat_reflection (θ : ℝ) :
126043      (Smat θ).mulVec e1 1 = -(Real.sin θ : ℂ) := by
126044    rw [Smat_eq]
126045    simp [e1, Matrix.mulVec]
126046  
126047  /-- [KERNEL] `|𝓡|² = sin²θ` — o peso refletido. NO RUNTIME (e só lá):
126048      `sin²θ_M = β = α·√e`. Aqui θ é genérico, β não entra. -/
126049  theorem normSq_reflection (θ : ℝ) :
126050      Complex.normSq ((Smat θ).mulVec e1 1) = Real.sin θ ^ 2 := by
126051    rw [Smat_reflection, Complex.normSq_neg, Complex.normSq_ofReal]
126052    ring
126053  
126054  /-- [KERNEL] `|𝓣|² = cos²θ` — o peso transmitido (no runtime: `1 − β`). -/
126055  theorem normSq_transmission (θ : ℝ) :
126056      Complex.normSq ((Smat θ).mulVec e1 0) = Real.cos θ ^ 2 := by
126057    rw [Smat_transmission, Complex.normSq_ofReal]
126058    ring
126059  
126060  /-- [KERNEL] O TEOREMA S-∂: `|𝓡|² + |𝓣|² = 1` — a unitariedade das
126061      amplitudes de espalhamento. No runtime da casa: `β + (1−β) = 1`. -/
126062  theorem normSq_reflection_add_transmission (θ : ℝ) :
126063      Complex.normSq ((Smat θ).mulVec e1 1)
126064        + Complex.normSq ((Smat θ).mulVec e1 0) = 1 := by
126065    rw [normSq_reflection, normSq_transmission, Real.sin_sq_add_cos_sq]
126066  
126067  /-! ## S6 — a matriz-S como CANAL: leitura de densidade (o canto do v10) -/
126068  
126069  /-- O estado de saída `ρ_out = S(θ)·E₀₀·S(θ)ᴴ` — o canal aplicado ao
126070      estado puro incidente `E₀₀ = |0⟩⟨0|`. -/
126071  def rhoOut (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
126072    Smat θ * Matrix.single 0 0 1 * (Smat θ)ᴴ
126073  
126074  /-- A forma fechada do estado de saída. -/
126075  theorem rhoOut_eq (θ : ℝ) :
126076      rhoOut θ = !![(Real.cos θ : ℂ) ^ 2, -((Real.cos θ : ℂ) * (Real.sin θ : ℂ));
126077          -((Real.sin θ : ℂ) * (Real.cos θ : ℂ)), (Real.sin θ : ℂ) ^ 2] := by
126078    have hE : (Matrix.single 0 0 1 : Matrix (Fin 2) (Fin 2) ℂ) = !![1, 0; 0, 0] := by
126079      ext i j
126080      fin_cases i <;> fin_cases j <;> simp
126081    unfold rhoOut
126082    rw [Smat_conjTranspose, Smat_eq θ, Smat_eq (-θ), hE]
126083    ext i j
126084    fin_cases i <;> fin_cases j <;>
126085      simp [Matrix.mul_apply, Fin.sum_univ_two, Real.cos_neg, Real.sin_neg] <;>
126086      ring
126087  
126088  /-- [KERNEL] LEITURA DE DENSIDADE: o peso REFLETIDO é
126089      `(ρ_out)₁₁ = sin²θ` — a probabilidade de reflexão do canal.
126090      NO RUNTIME (e só lá): `sin²θ_M = β`. -/
126091  theorem rhoOut_one_one (θ : ℝ) : rhoOut θ 1 1 = (Real.sin θ : ℂ) ^ 2 := by
126092    rw [rhoOut_eq]
126093    simp
126094  
126095  /-- [KERNEL] O peso TRANSMITIDO: `(ρ_out)₀₀ = cos²θ` (runtime: `1 − β`). -/
126096  theorem rhoOut_zero_zero (θ : ℝ) : rhoOut θ 0 0 = (Real.cos θ : ℂ) ^ 2 := by
126097    rw [rhoOut_eq]
126098    simp
126099  
126100  /-- [KERNEL] CONSERVAÇÃO: `Tr ρ_out = 1` — o canal preserva o traço:
126101      o que não transmite, reflete. -/
126102  theorem rhoOut_trace (θ : ℝ) : (rhoOut θ).trace = 1 := by
126103    rw [Matrix.trace_fin_two, rhoOut_zero_zero, rhoOut_one_one]
126104    exact_mod_cast Real.cos_sq_add_sin_sq θ
126105  
126106  end
126107  
126108  end TGLExt
126109  ''',
126110      "TGLExt/SemifiniteSeed.lean":
126111  r'''import TGLExt.LinearizedSpin2
126112  
126113  set_option autoImplicit false
126114  set_option linter.unusedSectionVars false
126115  set_option maxHeartbeats 1000000
126116  
126117  /-!
126118  # A SEMENTE SEMIFINITA: o primeiro tijolo da biblioteca do fecho
126119    [TGLExt — v76, o incremento 1 do programa SemifiniteAnalysis]
126120  
126121  O caminho ao selo TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED começa pela
126122  biblioteca que a mathlib não tem: FaithfulNormalSemifiniteTrace →
126123  AffiliatedOperator → TauCompactIdeal → BreuerFredholm. Esta pedra deposita
126124  o PRIMEIRO TIJOLO honesto: os axiomas do peso tracial fiel verificados no
126125  primeiro habitante concreto (o traço matricial no cone psd) — em
126126  particular o axioma central de FIDELIDADE, que não estava na mathlib.
126127  
126128  O QUE ESTA PEDRA PROVA [KERNEL]:
126129  
126130  * ★ `psd_offdiag_zero_of_diag_zero` — o argumento do menor 2×2: se A ⪰ 0
126131    e TODA a diagonal é nula, então A = 0 (para i ≠ j, o vetor
126132    x = s·eᵢ + eⱼ dá 0 ≤ xᵀAx = 2s·Aᵢⱼ para todo s ⟹ Aᵢⱼ = 0);
126133  * ★★ `psd_trace_eq_zero_iff` — **A FIDELIDADE DO TRAÇO NO CONE PSD**
126134    (o axioma central de FaithfulNormalSemifiniteTrace, provado em
126135    concreto): A ⪰ 0 ⟹ (tr A = 0 ⟺ A = 0);
126136  * ★ `trace_monotone_of_psd_sub` — MONOTONIA: B − A ⪰ 0 ⟹ tr A ≤ tr B —
126137    a face concreta do campo `mono` da camada abstrata v64;
126138  * ★ `matrix_trace_is_faithful_weight` — O PRIMEIRO HABITANTE: positividade
126139    + fidelidade + monotonia empacotadas — os axiomas do peso tracial no
126140    primeiro modelo concreto (normalidade é trivial em dimensão finita;
126141    a semifinitude é a finitude).
126142  
126143  HONESTIDADE: dimensão FINITA — o tijolo 1 de um programa nomeado
126144  plurianual (o contínuo II_∞/III₁ exige operadores afiliados e
126145  normalidade genuína); NENHUMA flag concreta do fecho se move com isto
126146  (os probes v75 garantem). β jamais literal. Sem sorry, sem axiom.
126147  -/
126148  
126149  namespace TGLExt
126150  
126151  open Matrix
126152  
126153  noncomputable section
126154  
126155  variable {n : Type} [Fintype n] [DecidableEq n]
126156  
126157  /-- [KERNEL] ★ o argumento do menor 2×2: A ⪰ 0 com diagonal toda nula ⟹
126158      A = 0 (o vetor x = s·eᵢ + eⱼ força cada entrada fora da diagonal). -/
126159  theorem psd_offdiag_zero_of_diag_zero (A : Matrix n n ℝ) (hA : A.PosSemidef)
126160      (hdiag : ∀ i, A i i = 0) : A = 0 := by
126161    ext i j
126162    by_cases hij : i = j
126163    · subst hij
126164      simpa using hdiag i
126165    · have hji : A j i = A i j := by
126166        conv_lhs => rw [← hA.1]
126167        simp [Matrix.conjTranspose_apply]
126168      have key : ∀ s : ℝ, 0 ≤ 2 * s * A i j := by
126169        intro s
126170        have hp := hA.dotProduct_mulVec_nonneg
126171          ((Pi.single i s : n → ℝ) + (Pi.single j 1 : n → ℝ))
126172        have hstar : star ((Pi.single i s : n → ℝ) + (Pi.single j 1 : n → ℝ))
126173            = (Pi.single i s : n → ℝ) + (Pi.single j 1 : n → ℝ) := by
126174          funext k
126175          simp [Pi.star_apply]
126176        rw [hstar] at hp
126177        have hmv : ∀ k, (A *ᵥ ((Pi.single i s : n → ℝ) + (Pi.single j 1 : n → ℝ))) k
126178            = A k i * s + A k j * 1 := by
126179          intro k
126180          simp only [Matrix.mulVec, dotProduct, Pi.add_apply, Pi.single_apply,
126181            mul_add, mul_ite, mul_one, mul_zero]
126182          rw [Finset.sum_add_distrib]
126183          simp [Finset.sum_ite_eq', Finset.mem_univ]
126184        have hval : ((Pi.single i s : n → ℝ) + (Pi.single j 1 : n → ℝ)) ⬝ᵥ
126185            (A *ᵥ ((Pi.single i s : n → ℝ) + (Pi.single j 1 : n → ℝ)))
126186            = s * (A i i * s + A i j * 1) + 1 * (A j i * s + A j j * 1) := by
126187          rw [add_dotProduct, single_dotProduct, single_dotProduct, hmv i, hmv j]
126188        rw [hval, hdiag i, hdiag j, hji] at hp
126189        nlinarith [hp]
126190      have h2 := key (-(A i j))
126191      have h3 := key (A i j)
126192      have hz : A i j = 0 := by nlinarith [sq_nonneg (A i j)]
126193      simpa using hz
126194  
126195  /-- [KERNEL] ★★ A FIDELIDADE DO TRAÇO NO CONE PSD — o axioma central de
126196      `FaithfulNormalSemifiniteTrace`, provado no primeiro habitante
126197      concreto: A ⪰ 0 ⟹ (tr A = 0 ⟺ A = 0). -/
126198  theorem psd_trace_eq_zero_iff (A : Matrix n n ℝ) (hA : A.PosSemidef) :
126199      A.trace = 0 ↔ A = 0 := by
126200    constructor
126201    · intro htr
126202      have hdiag : ∀ i, A i i = 0 := by
126203        have hsum : ∑ k, A k k = 0 := by
126204          simpa [Matrix.trace, Matrix.diag] using htr
126205        intro i
126206        exact (Finset.sum_eq_zero_iff_of_nonneg
126207          (fun k _ => hA.diag_nonneg)).mp hsum i (Finset.mem_univ i)
126208      exact psd_offdiag_zero_of_diag_zero A hA hdiag
126209    · rintro rfl
126210      simp
126211  
126212  /-- [KERNEL] ★ MONOTONIA do traço na ordem de Loewner (a face concreta do
126213      campo `mono` da camada abstrata v64): B − A ⪰ 0 ⟹ tr A ≤ tr B. -/
126214  theorem trace_monotone_of_psd_sub (A B : Matrix n n ℝ)
126215      (h : (B - A).PosSemidef) : A.trace ≤ B.trace := by
126216    have hnn := h.trace_nonneg
126217    rw [Matrix.trace_sub] at hnn
126218    linarith
126219  
126220  /-- [KERNEL] ★ O PRIMEIRO HABITANTE da biblioteca semifinita: o traço
126221      matricial satisfaz os três axiomas do peso tracial fiel no cone psd —
126222      positividade, FIDELIDADE e monotonia (normalidade trivial em dimensão
126223      finita; a semifinitude é a finitude). O tijolo 1 do caminho
126224      SemifiniteAnalysis → ... → CanonicalBoundaryWitness. -/
126225  theorem matrix_trace_is_faithful_weight :
126226      (∀ A : Matrix n n ℝ, A.PosSemidef → 0 ≤ A.trace) ∧
126227        (∀ A : Matrix n n ℝ, A.PosSemidef → (A.trace = 0 ↔ A = 0)) ∧
126228        (∀ A B : Matrix n n ℝ, (B - A).PosSemidef → A.trace ≤ B.trace) :=
126229    ⟨fun _ hA => hA.trace_nonneg, psd_trace_eq_zero_iff, trace_monotone_of_psd_sub⟩
126230  
126231  end
126232  
126233  end TGLExt
126234  ''',
126235      "TGLExt/Solder4D.lean":
126236  r'''import TGLExt.NoFullWitness
126237  
126238  set_option autoImplicit false
126239  set_option linter.unusedSectionVars false
126240  set_option maxHeartbeats 1000000
126241  
126242  /-!
126243  # A solda 4D: so(1,3), a marca não-compacta e a curvatura recuperada
126244    [TGLExt — v63, o enfrentamento solo da segunda metade do aberto]
126245  
126246  Das duas metades do único teorema aberto (Dirac de Breuer–Fredholm + solda
126247  4D operádica), esta pedra ataca a SEGUNDA na sua face kernelizável:
126248  
126249  * `eta4` — a métrica de Minkowski 4D; ★ `solderMetric4_symm` +
126250    `solderMetric4_det` + `solder4_lorentzian` — a métrica soldada 4D é
126251    simétrica, `det g = −(det e)²`, e o caráter lorentziano (det < 0)
126252    sobrevive a QUALQUER solda invertível (a face determinante; a assinatura
126253    plena de Sylvester é \[KNOWN clássico, kernel OPEN]);
126254  * os SEIS geradores de so(1,3) (boosts K₁K₂K₃, rotações J₁J₂J₃) com
126255    ★ `generators_in_so13` — a propriedade DEFINIDORA `XᵀΗ + ΗX = 0` provada
126256    para todos;
126257  * ★ `bracket_in_so_eta` — o FECHAMENTO SOB COLCHETE para η GERAL (álgebra
126258    pura, qualquer dimensão): o espaço das η-antissimétricas é uma álgebra
126259    de Lie — a solda tem onde morar;
126260  * ★ `so_eta_infinitesimal_isometry` — METRICIDADE: os geradores de so(η)
126261    são exatamente as isometrias infinitesimais de η (a face algébrica de
126262    `∇g = 0` para conexão so(1,3)-valuada);
126263  * ★ `boosts_close_in_minus_rotation` + `rotations_close_in_rotation` —
126264    A MARCA NÃO-COMPACTA: `[K₁,K₂] = −J₃` mas `[J₁,J₂] = +J₃` — o sinal
126265    que distingue Lorentz de Euclides está em kernel; e o corolário físico
126266    ★ `boosts_curvature_is_rotation`: A CURVATURA DE DOIS BOOSTS É UMA
126267    ROTAÇÃO (a face algébrica da precessão de Thomas–Wigner) — o análogo
126268    4D do R = 2c₁c₂ do v60;
126269  * ★ `lorentzRep_injective` — a representação 6-paramétrica é FIEL; e
126270    ★ `curvature4_recovered` — a curvatura 4D dos boosts determina seus
126271    SEIS coeficientes de forma ÚNICA (instância 4D do
126272    `solder_recovers_curvature`, v56);
126273  * ★ `susy_discrete_threshold` — bônus para a PRIMEIRA metade: na face
126274    discreta, `H = BᴴB + c•1 ⪰ c•1` — o limiar ¼ do parceiro SUSY (v59)
126275    como teorema de matrizes (o espectro do contínuo começa ACIMA de ¼;
126276    o zero de H₋ fica isolado).
126277  
126278  HONESTIDADE. O que segue aberto após esta pedra: a solda como CAMPO
126279  (x-dependente, ∇e = 0 diferencial) gerada pela dinâmica de Ψ; a assinatura
126280  plena (1,3) de Sylvester em kernel; e a metade de Breuer–Fredholm no core
126281  semifinito genuíno — esta última é a PAREDE (a mathlib não tem traços
126282  semifinitos/Breuer; formalizar do zero é pesquisa de meses) e vai à
126283  Pergunta 8. β JAMAIS entra. Sem sorry, sem axiom. Negativo honesto é
126284  resultado.
126285  -/
126286  
126287  namespace TGLExt
126288  
126289  open Matrix
126290  
126291  noncomputable section
126292  
126293  /-! ## A — a métrica soldada 4D -/
126294  
126295  /-- a métrica de Minkowski 4D: `η = diag(1,−1,−1,−1)`. -/
126296  def eta4 : Matrix (Fin 4) (Fin 4) ℝ :=
126297    Matrix.diagonal ![1, -1, -1, -1]
126298  
126299  theorem eta4_symm : eta4ᵀ = eta4 := by
126300    unfold eta4
126301    rw [Matrix.diagonal_transpose]
126302  
126303  theorem eta4_det : eta4.det = -1 := by
126304    unfold eta4
126305    rw [Matrix.det_diagonal]
126306    simp [Fin.prod_univ_four]
126307  
126308  /-- a métrica soldada 4D: `g = eᵀ η e`. -/
126309  def solderMetric4 (e : Matrix (Fin 4) (Fin 4) ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
126310    eᵀ * eta4 * e
126311  
126312  /-- [KERNEL] ★ g é simétrica. -/
126313  theorem solderMetric4_symm (e : Matrix (Fin 4) (Fin 4) ℝ) :
126314      (solderMetric4 e)ᵀ = solderMetric4 e := by
126315    unfold solderMetric4
126316    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
126317      eta4_symm, Matrix.mul_assoc]
126318  
126319  /-- [KERNEL] ★ `det g = −(det e)²`. -/
126320  theorem solderMetric4_det (e : Matrix (Fin 4) (Fin 4) ℝ) :
126321      (solderMetric4 e).det = -(e.det ^ 2) := by
126322    unfold solderMetric4
126323    rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, eta4_det]
126324    ring
126325  
126326  /-- [KERNEL] ★ O CARÁTER LORENTZIANO SOBREVIVE EM 4D: solda invertível ⟹
126327      `det g < 0` (a face determinante; Sylvester pleno = KNOWN clássico). -/
126328  theorem solder4_lorentzian {e : Matrix (Fin 4) (Fin 4) ℝ} (he : e.det ≠ 0) :
126329      (solderMetric4 e).det < 0 := by
126330    rw [solderMetric4_det]
126331    have h2 : 0 < e.det * e.det := mul_self_pos.mpr he
126332    rw [sq]
126333    linarith
126334  
126335  /-! ## B — os seis geradores de so(1,3) e a propriedade definidora -/
126336  
126337  def K1 : Matrix (Fin 4) (Fin 4) ℝ := !![0,1,0,0; 1,0,0,0; 0,0,0,0; 0,0,0,0]
126338  def K2 : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,1,0; 0,0,0,0; 1,0,0,0; 0,0,0,0]
126339  def K3 : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,0,1; 0,0,0,0; 0,0,0,0; 1,0,0,0]
126340  def J1 : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,0,0; 0,0,0,0; 0,0,0,-1; 0,0,1,0]
126341  def J2 : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,0,0; 0,0,0,1; 0,0,0,0; 0,-1,0,0]
126342  def J3 : Matrix (Fin 4) (Fin 4) ℝ := !![0,0,0,0; 0,0,-1,0; 0,1,0,0; 0,0,0,0]
126343  
126344  /-- a propriedade DEFINIDORA de so(η): `Xᵀ η + η X = 0`. -/
126345  def InSOEta {n : Type} [Fintype n] (η X : Matrix n n ℝ) : Prop :=
126346    Xᵀ * η + η * X = 0
126347  
126348  /-- [KERNEL] ★ OS SEIS GERADORES ESTÃO EM so(1,3): a propriedade definidora
126349      provada para todos (boosts e rotações). -/
126350  theorem generators_in_so13 :
126351      InSOEta eta4 K1 ∧ InSOEta eta4 K2 ∧ InSOEta eta4 K3 ∧
126352      InSOEta eta4 J1 ∧ InSOEta eta4 J2 ∧ InSOEta eta4 J3 := by
126353    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
126354    · simp only [InSOEta, eta4, K1, K2, K3, J1, J2, J3]
126355      ext i j
126356      fin_cases i <;> fin_cases j <;>
126357        simp [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_four,
126358          Matrix.diagonal_apply]
126359  
126360  /-! ## C — o fechamento sob colchete e a metricidade (η geral) -/
126361  
126362  /-- [KERNEL] ★ FECHAMENTO SOB COLCHETE (η GERAL, qualquer dimensão): o
126363      colchete de duas η-antissimétricas é η-antissimétrica — so(η) é uma
126364      álgebra de Lie: a solda tem onde morar. -/
126365  theorem bracket_in_so_eta {n : Type} [Fintype n]
126366      {η X Y : Matrix n n ℝ} (hX : InSOEta η X) (hY : InSOEta η Y) :
126367      InSOEta η (X * Y - Y * X) := by
126368    unfold InSOEta at *
126369    have hX' : Xᵀ * η = -(η * X) := add_eq_zero_iff_eq_neg.mp hX
126370    have hY' : Yᵀ * η = -(η * Y) := add_eq_zero_iff_eq_neg.mp hY
126371    have step : (X * Y - Y * X)ᵀ * η + η * (X * Y - Y * X)
126372        = Yᵀ * (Xᵀ * η) - Xᵀ * (Yᵀ * η) + η * (X * Y) - η * (Y * X) := by
126373      rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul]
126374      noncomm_ring
126375    rw [step, hX', hY']
126376    have step2 : Yᵀ * -(η * X) - Xᵀ * -(η * Y) + η * (X * Y) - η * (Y * X)
126377        = -((Yᵀ * η) * X) + (Xᵀ * η) * Y + η * (X * Y) - η * (Y * X) := by
126378      noncomm_ring
126379    rw [step2, hX', hY']
126380    noncomm_ring
126381  
126382  /-- [KERNEL] ★ METRICIDADE: os elementos de so(η) são as ISOMETRIAS
126383      INFINITESIMAIS de η — `⟨Xv, ηw⟩ + ⟨v, η(Xw)⟩ = 0` (a face algébrica
126384      de `∇g = 0` para conexão so(1,3)-valuada). -/
126385  theorem so_eta_infinitesimal_isometry {n : Type} [Fintype n]
126386      {η X : Matrix n n ℝ} (hX : InSOEta η X) (v w : n → ℝ) :
126387      (X.mulVec v) ⬝ᵥ (η.mulVec w) + v ⬝ᵥ (η.mulVec (X.mulVec w)) = 0 := by
126388    have h1 : (X.mulVec v) ⬝ᵥ (η.mulVec w) = v ⬝ᵥ ((Xᵀ * η).mulVec w) := by
126389      rw [dotProduct_comm, dotProduct_mulVec, ← Matrix.mulVec_transpose,
126390        ← Matrix.mulVec_mulVec, dotProduct_comm]
126391    have h2 : v ⬝ᵥ (η.mulVec (X.mulVec w)) = v ⬝ᵥ ((η * X).mulVec w) := by
126392      rw [Matrix.mulVec_mulVec]
126393    rw [h1, h2, ← dotProduct_add, ← Matrix.add_mulVec, hX]
126394    simp
126395  
126396  /-! ## D — a marca não-compacta e a curvatura dos boosts -/
126397  
126398  /-- a curvatura da conexão 4D constante: `F₁₂ = [A₁, A₂]`. -/
126399  def curv4 (A₁ A₂ : Matrix (Fin 4) (Fin 4) ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
126400    A₁ * A₂ - A₂ * A₁
126401  
126402  /-- [KERNEL] ★ A MARCA NÃO-COMPACTA (metade 1): `[K₁, K₂] = −J₃` — dois
126403      boosts fecham em MENOS uma rotação. -/
126404  theorem boosts_close_in_minus_rotation : curv4 K1 K2 = -J3 := by
126405    unfold curv4 K1 K2 J3
126406    ext i j
126407    fin_cases i <;> fin_cases j <;>
126408      simp [Matrix.mul_apply, Fin.sum_univ_four]
126409  
126410  /-- [KERNEL] ★ A MARCA NÃO-COMPACTA (metade 2): `[J₁, J₂] = +J₃` — duas
126411      rotações fecham em MAIS uma rotação. O SINAL relativo é o que separa
126412      Lorentz de Euclides — e ele está em kernel. -/
126413  theorem rotations_close_in_rotation : curv4 J1 J2 = J3 := by
126414    unfold curv4 J1 J2 J3
126415    ext i j
126416    fin_cases i <;> fin_cases j <;>
126417      simp [Matrix.mul_apply, Fin.sum_univ_four]
126418  
126419  /-- [KERNEL] ★ A CURVATURA DE DOIS BOOSTS É UMA ROTAÇÃO (Thomas–Wigner,
126420      face algébrica): `F₁₂(c₁K₁, c₂K₂) = −c₁c₂·J₃` — o análogo 4D do
126421      `R = 2c₁c₂` do v60. -/
126422  theorem boosts_curvature_is_rotation (c₁ c₂ : ℝ) :
126423      curv4 (c₁ • K1) (c₂ • K2) = (-(c₁ * c₂)) • J3 := by
126424    have h : curv4 (c₁ • K1) (c₂ • K2) = (c₁ * c₂) • curv4 K1 K2 := by
126425      unfold curv4
126426      rw [smul_mul_assoc, mul_smul_comm, smul_smul, smul_mul_assoc,
126427        mul_smul_comm, smul_smul, mul_comm c₂ c₁, ← smul_sub]
126428    rw [h, boosts_close_in_minus_rotation, smul_neg, ← neg_smul]
126429  
126430  /-! ## E — a representação fiel e a recuperação da curvatura 4D -/
126431  
126432  /-- a representação 6-paramétrica de so(1,3): `c ↦ Σ cᵢ Gᵢ`. -/
126433  def lorentzRep (c : Fin 6 → ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
126434    c 0 • K1 + c 1 • K2 + c 2 • K3 + c 3 • J1 + c 4 • J2 + c 5 • J3
126435  
126436  theorem lorentzRep_zero_iff (c : Fin 6 → ℝ) :
126437      lorentzRep c = 0 ↔ c = 0 := by
126438    constructor
126439    · intro h
126440      have h01 := congrFun (congrFun h 0) 1
126441      have h02 := congrFun (congrFun h 0) 2
126442      have h03 := congrFun (congrFun h 0) 3
126443      have h23 := congrFun (congrFun h 2) 3
126444      have h13 := congrFun (congrFun h 1) 3
126445      have h12 := congrFun (congrFun h 1) 2
126446      simp [lorentzRep, K1, K2, K3, J1, J2, J3] at h01 h02 h03 h23 h13 h12
126447      funext i
126448      fin_cases i <;> simp <;> linarith
126449    · intro h
126450      rw [h]
126451      simp [lorentzRep]
126452  
126453  /-- [KERNEL] ★ a representação de so(1,3) é FIEL (injetiva). -/
126454  theorem lorentzRep_injective : Function.Injective lorentzRep := by
126455    intro a b hab
126456    have hdiff : lorentzRep (a - b) = 0 := by
126457      unfold lorentzRep at *
126458      simp only [Pi.sub_apply, sub_smul]
126459      rw [← sub_eq_zero] at hab
126460      rw [← hab]
126461      noncomm_ring
126462    have := (lorentzRep_zero_iff (a - b)).mp hdiff
126463    funext i
126464    have hi := congrFun this i
126465    simp at hi
126466    linarith
126467  
126468  /-- [KERNEL] ★ A CURVATURA 4D RECUPERADA: a curvatura de dois boosts
126469      determina seus SEIS coeficientes de forma ÚNICA na representação fiel
126470      (a instância 4D do `solder_recovers_curvature`, v56) — e o único
126471      coeficiente não-nulo é a ROTAÇÃO J₃ com peso `−c₁c₂`. -/
126472  theorem curvature4_recovered (c₁ c₂ : ℝ) :
126473      ∃! c : Fin 6 → ℝ, lorentzRep c = curv4 (c₁ • K1) (c₂ • K2) := by
126474    refine ⟨fun i => if i = 5 then -(c₁ * c₂) else 0, ?_, ?_⟩
126475    · rw [boosts_curvature_is_rotation]
126476      simp [lorentzRep]
126477    · intro c' hc'
126478      apply lorentzRep_injective
126479      rw [hc', boosts_curvature_is_rotation]
126480      simp [lorentzRep]
126481  
126482  /-! ## F — bônus para a metade de Breuer: o limiar discreto -/
126483  
126484  open scoped ComplexOrder MatrixOrder in
126485  /-- [KERNEL] ★ O LIMIAR SUSY DISCRETO: `H = BᴴB + c•1 ⪰ c•1` — a face de
126486      matrizes do limiar ¼ (v59): o parceiro `H₊ = Laplaciano + ¼` fica
126487      ACIMA de ¼; o zero de `H₋` fica isolado do contínuo. -/
126488  theorem susy_discrete_threshold {n m : Type} [Fintype n] [Fintype m]
126489      [DecidableEq n] (B : Matrix m n ℂ) (c : ℝ) :
126490      ((c : ℂ) • (1 : Matrix n n ℂ)) ≤ Bᴴ * B + (c : ℂ) • 1 := by
126491    rw [Matrix.le_iff, add_sub_cancel_right]
126492    exact Matrix.posSemidef_conjTranspose_mul_self B
126493  
126494  end
126495  
126496  end TGLExt
126497  ''',
126498      "TGLExt/SusyRelativeGap.lean":
126499  r'''import TGLExt.LocalBreuerGap
126500  
126501  set_option autoImplicit false
126502  set_option linter.unusedSectionVars false
126503  set_option maxHeartbeats 1000000
126504  
126505  /-!
126506  # O NÍVEL 4 DA CAMADA: SUSY-relativo ⟹ gap local de Breuer
126507    [TGLExt — v65, completando a arquitetura da Resposta 8]
126508  
126509  A Resposta 8 desenhou QUATRO níveis de dados (Q8.3). O v64 tipou os
126510  níveis 1 e 3 e compôs o (B3). Esta pedra fecha o NÍVEL 4:
126511  `SusyRelativeData` — o certificado de que o operador LIVRE tem gap
126512  τ-finito (fisicamente VAZIO: spec(D₀) ⊂ [¼,∞), ε < ½), a perturbação é
126513  relativamente τ-compacta (tipado: o gap do perturbado está sob o do
126514  livre ⊔ um suporte τ-finito — a face reticular do teorema de Weyl
126515  relativo), e o kernel habita o gap. TEOREMA: nível 4 ⟹ nível 3 ⟹ (B3).
126516  É a forma tipada do `susy_relative_compact_gives_breuer_gap` que o
126517  especialista pediu. E duas faces novas que cedem terreno solo:
126518  
126519  O QUE ESTA PEDRA PROVA [KERNEL]:
126520  
126521  * ★ `susy_relative_gap_finite` — do certificado SUSY-relativo segue a
126522    finitude do gap do PERTURBADO: τ(P_ε(D)) ≤ τ(P_ε(D₀)) + τ(diff) < ∞
126523    (monotonia + SUBADITIVIDADE do traço sobre o sup — o mecanismo de
126524    Weyl relativo em forma reticular);
126525  * ★ `susy_relative_gives_breuer` — **NÍVEL 4 ⟹ (B3)**: a composição
126526    completa SusyRelativeData → BreuerGapData → 0 < τ(ker) < ∞;
126527  * ★ `susy_relative_package_consistent` — o nível 4 é HABITADO;
126528  * ★ `perturbation_injective_on_kernel` / `kernel_dim_le_rank_of_perturbation`
126529    — **a face DISCRETA de Birman–Schwinger**: se H₀ é positivo-definido
126530    (o livre tem gap) então V é INJETIVA sobre ker(H₀ − V), logo
126531    **dim ker(H₀ − V) ≤ posto(V)** — o número de modos zero é limitado
126532    pelo POSTO DA INSCRIÇÃO. O modo zero do TGL é único porque a
126533    inscrição −½sech² é de posto um no sentido do limite;
126534  * ★ `discrete_parallel_solder_preserves_metric` — **o germe da
126535    solda-campo**: a face algébrica discreta de ∇e = 0 — se o transporte
126536    Λ é isométrico (Λᵀ η Λ = η) e e′ = Λ e, então e′ᵀ η e′ = eᵀ η e:
126537    a solda transportada inscreve a MESMA métrica. O que falta para o
126538    campo contínuo é exatamente o core (a parede única).
126539  
126540  VOCABULÁRIO: a subaditividade τ(p ⊔ q) ≤ τ(p) + τ(q) é verdadeira para
126541  traços genuínos (Kaplansky: p∨q − q ∼ p − p∧q) e entra como DADO da
126542  camada, não como fabricação; a instanciação no double core GENUÍNO
126543  segue ABERTA e nomeada. β jamais literal. Sem sorry, sem axiom.
126544  -/
126545  
126546  namespace TGLExt
126547  
126548  open scoped ENNReal
126549  open Matrix
126550  
126551  noncomputable section
126552  
126553  /- ═══════ 1. A camada subaditiva e o certificado nível 4 ═══════ -/
126554  
126555  /-- [DATA] camada tracial semifinita SUBADITIVA: o peso respeita
126556      τ(p ⊔ q) ≤ τ(p) + τ(q) (verdadeiro para traços: Kaplansky). -/
126557  structure SubadditiveTraceData (L : Type) [Lattice L] [BoundedOrder L]
126558      extends SemifiniteTraceData L where
126559    subadd : ∀ p q : L, tau (p ⊔ q) ≤ tau p + tau q
126560  
126561  /-- [DATA — Q8.3, nível 4] o certificado SUSY-relativo: gap do livre
126562      τ-finito (fisicamente ⊥); gap do perturbado sob livre ⊔ diferença
126563      (Weyl relativo, face reticular); diferença τ-finita; kernel no gap. -/
126564  structure SusyRelativeData (L : Type) [Lattice L] [BoundedOrder L]
126565      (T : SubadditiveTraceData L) where
126566    ker : L
126567    gapD : L
126568    gapD0 : L
126569    diff : L
126570    free_gap_finite : T.tau gapD0 < ⊤
126571    gap_relative : gapD ≤ gapD0 ⊔ diff
126572    diff_finite : T.tau diff < ⊤
126573    ker_le_gap : ker ≤ gapD
126574    ker_ne_bot : ker ≠ ⊥
126575  
126576  variable {L : Type} [Lattice L] [BoundedOrder L] {T : SubadditiveTraceData L}
126577  
126578  /- ═══════ 2. Nível 4 ⟹ nível 3 ⟹ (B3) ═══════ -/
126579  
126580  /-- [KERNEL] ★ O GAP DO PERTURBADO É FINITO: monotonia sob o Weyl
126581      relativo + subaditividade — τ(P_ε(D)) ≤ τ(P_ε(D₀)) + τ(diff) < ∞. -/
126582  theorem susy_relative_gap_finite (S : SusyRelativeData L T) :
126583      T.tau S.gapD < ⊤ :=
126584    lt_of_le_of_lt (T.mono S.gap_relative)
126585      (lt_of_le_of_lt (T.subadd S.gapD0 S.diff)
126586        (ENNReal.add_lt_top.mpr ⟨S.free_gap_finite, S.diff_finite⟩))
126587  
126588  /-- [KERNEL] o empacotamento: nível 4 constrói o nível 3. -/
126589  def SusyRelativeData.toBreuerGapData (S : SusyRelativeData L T) :
126590      BreuerGapData L T.toSemifiniteTraceData where
126591    ker := S.ker
126592    gap := S.gapD
126593    ker_le_gap := S.ker_le_gap
126594    gap_finite := susy_relative_gap_finite S
126595    ker_ne_bot := S.ker_ne_bot
126596  
126597  /-- [KERNEL] ★★ NÍVEL 4 ⟹ (B3): a composição completa da arquitetura
126598      da Resposta 8 — do certificado SUSY-relativo segue
126599      0 < τ(1_{{0}}(𝔻)) < ∞ (o `susy_relative_compact_gives_breuer_gap`
126600      pedido, na camada tipada). -/
126601  theorem susy_relative_gives_breuer (S : SusyRelativeData L T) :
126602      0 < T.tau S.ker ∧ T.tau S.ker < ⊤ :=
126603    breuer_kernel_weight S.toBreuerGapData
126604  
126605  /-- [MODEL] a camada subaditiva é habitada (peso identidade em ℝ≥0∞:
126606      p ⊔ q = max ≤ p + q). -/
126607  def idTraceSub : SubadditiveTraceData ℝ≥0∞ where
126608    toSemifiniteTraceData := idTrace
126609    subadd := fun p q => sup_le le_self_add le_add_self
126610  
126611  /-- [MODEL] o certificado nível 4 é habitado (livre com gap VAZIO ⊥;
126612      diferença de peso 1; kernel = gap = 1). -/
126613  def modelSusy : SusyRelativeData ℝ≥0∞ idTraceSub where
126614    ker := 1
126615    gapD := 1
126616    gapD0 := ⊥
126617    diff := 1
126618    free_gap_finite := bot_lt_top
126619    gap_relative := le_sup_right
126620    diff_finite := ENNReal.one_lt_top
126621    ker_le_gap := le_rfl
126622    ker_ne_bot := one_ne_zero
126623  
126624  /-- [KERNEL] ★ CONSISTÊNCIA do nível 4: o certificado não é vazio. -/
126625  theorem susy_relative_package_consistent :
126626      Nonempty (SusyRelativeData ℝ≥0∞ idTraceSub) := ⟨modelSusy⟩
126627  
126628  /- ═══════ 3. A face discreta de Birman–Schwinger ═══════ -/
126629  
126630  /-- [KERNEL] ★ V É INJETIVA SOBRE O KERNEL DO PERTURBADO: se H₀ é
126631      positivo-definido (o livre tem gap) e (H₀ − V) x = 0 com V x = 0,
126632      então H₀ x = 0 e a positividade força x = 0. -/
126633  theorem perturbation_injective_on_kernel {n : Type} [Fintype n]
126634      (H0 V : Matrix n n ℝ)
126635      (hpd : ∀ x : n → ℝ, x ≠ 0 → 0 < x ⬝ᵥ (H0 *ᵥ x))
126636      (x : n → ℝ) (hker : (H0 - V) *ᵥ x = 0) (hVx : V *ᵥ x = 0) : x = 0 := by
126637    have hH0x : H0 *ᵥ x = 0 := by
126638      have h := hker
126639      rw [Matrix.sub_mulVec, hVx, sub_zero] at h
126640      exact h
126641    by_contra hx0
126642    have hpos := hpd x hx0
126643    rw [hH0x] at hpos
126644    simp at hpos
126645  
126646  /-- [KERNEL] ★★ A FACE DISCRETA DE BIRMAN--SCHWINGER: dim ker(H₀ − V) ≤
126647      posto(V) — **o número de modos zero é limitado pelo POSTO DA
126648      INSCRIÇÃO**. O modo zero do TGL é único porque a inscrição
126649      −½sech²(κ/2) é de posto um (um único estado ligado). -/
126650  theorem kernel_dim_le_rank_of_perturbation {n : Type} [Fintype n]
126651      [DecidableEq n]
126652      (H0 V : Matrix n n ℝ)
126653      (hpd : ∀ x : n → ℝ, x ≠ 0 → 0 < x ⬝ᵥ (H0 *ᵥ x)) :
126654      Module.finrank ℝ (LinearMap.ker (H0 - V).mulVecLin) ≤
126655        Module.finrank ℝ (LinearMap.range V.mulVecLin) := by
126656    set K := LinearMap.ker (H0 - V).mulVecLin
126657    set f := V.mulVecLin.domRestrict K
126658    have hinj : Function.Injective f := by
126659      rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
126660      intro a ha
126661      have hxK : (H0 - V) *ᵥ (a : n → ℝ) = 0 := by
126662        have := a.2
126663        rwa [LinearMap.mem_ker, Matrix.mulVecLin_apply] at this
126664      have hVx : V *ᵥ (a : n → ℝ) = 0 := by
126665        simpa [f, LinearMap.domRestrict_apply, Matrix.mulVecLin_apply] using ha
126666      have hx0 : (a : n → ℝ) = 0 :=
126667        perturbation_injective_on_kernel H0 V hpd _ hxK hVx
126668      exact Subtype.ext hx0
126669    have hle : LinearMap.range f ≤ LinearMap.range V.mulVecLin := by
126670      rintro y ⟨a, rfl⟩
126671      exact ⟨(a : n → ℝ), by simp [f, LinearMap.domRestrict_apply]⟩
126672    calc Module.finrank ℝ K
126673        = Module.finrank ℝ (LinearMap.range f) :=
126674          (LinearMap.finrank_range_of_inj hinj).symm
126675      _ ≤ Module.finrank ℝ (LinearMap.range V.mulVecLin) :=
126676          Submodule.finrank_mono hle
126677  
126678  /- ═══════ 4. O germe da solda-campo ═══════ -/
126679  
126680  /-- [KERNEL] ★ A SOLDA TRANSPORTADA INSCREVE A MESMA MÉTRICA — a face
126681      algébrica discreta de ∇e = 0 (o germe da solda-campo): se o
126682      transporte Λ é isométrico (Λᵀ η Λ = η) e e′ = Λ e, então
126683      e′ᵀ η e′ = eᵀ η e. O que falta para o campo CONTÍNUO é exatamente
126684      o core — a parede única. -/
126685  theorem discrete_parallel_solder_preserves_metric {n : Type} [Fintype n]
126686      (eta Lam e : Matrix n n ℝ) (hiso : Lamᵀ * eta * Lam = eta) :
126687      (Lam * e)ᵀ * eta * (Lam * e) = eᵀ * eta * e := by
126688    rw [Matrix.transpose_mul]
126689    have h : eᵀ * Lamᵀ * eta * (Lam * e) = eᵀ * (Lamᵀ * eta * Lam) * e := by
126690      noncomm_ring
126691    rw [h, hiso]
126692  
126693  end
126694  
126695  end TGLExt
126696  ''',
126697      "TGLExt/TransportWitness.lean":
126698  r'''import TGLExt.ModularFlow
126699  import TGLExt.CornerFamily
126700  import TGLExt.GravitonPolarization
126701  
126702  set_option autoImplicit false
126703  set_option linter.unusedSectionVars false
126704  
126705  /-!
126706  # A testemunha é o transporte: Euler–Lagrange, a lei 𝒯_{t,s} e a holonomia
126707    [TGLExt — v54, derivação do operador tipada]
126708  
126709  Derivação do operador (14/07/2026, `DERIVACAO_OPERADOR_A_TESTEMUNHA_E_O_
126710  TRANSPORTE.md`): a testemunha completa é a LAGRANGIANA; e "o ponto físico
126711  crítico não é ponto — é o TRANSPORTE". Faces finitas tipadas aqui:
126712  
126713  * ★ SETOR DA AÇÃO (a Lagrangiana dos Three Locks): `⟨v, DᴴD v⟩ = ⟨Dv, Dv⟩`
126714    (cada setor é um quadrado — `lock_pairing_eq`); a ação dos três locks
126715    anula SSE cada lock anula (`action_locks_zero_iff` — Euler–Lagrange
126716    SELECIONA o núcleo: `ker H_{3L} = ∩ ker Dᵢ`, e `P_F` projeta os
126717    MINIMIZADORES da ação, não uma escolha posterior);
126718  * ★ EULER–LAGRANGE COMO DERIVADA GENUÍNA (`action_hasDerivAt`):
126719    `d/dε ⟨v+εη, H(v+εη)⟩|₀ = 2·re⟨η, Hv⟩` — e crítico em TODA direção ⟺
126720    `Hv = 0` (`critical_pairing_iff`): as equações de EL são o certificado;
126721  * ★ O TRANSPORTE (`transport ρ t s := σ_{t−s}`): reflexividade e a LEI DE
126722    COMPOSIÇÃO `𝒯_{t,r}∘𝒯_{r,s} = 𝒯_{t,s}`; o NOME é fixado pelo próprio
126723    transporte (`transport_fixes_name` — KMS dinâmico); o traço é preservado
126724    (`transport_trace` — `c_{t,s} = 1` interno, o par honesto da escala dual
126725    `e^{−s}` do v45); o canto espectral é COVARIANTEMENTE CONSTANTE
126726    (`transport_corner` — `P_F(t) = P_F` sob o transporte do próprio gerador);
126727  * `NamedTransportData` + ★ o TERMO `canonicalNamedTransport` (o tipo admite
126728    habitantes triviais — o CONTEÚDO está no termo canônico sobre o fluxo
126729    modular e nos teoremas acima; a lição do v22/v23 declarada);
126730  * ★ HOLONOMIA INFINITESIMAL (`excite_holonomy`): `δ_A∘δ_B − δ_B∘δ_A =
126731    δ_{[A,B]}` — a curvatura do transporte infinitesimal FECHA no comutador
126732    dos geradores ("gravidade = curvatura do transporte", face infinitesimal;
126733    ponte com `[h₊,h×] = 2J` do v49); geradores comutantes ⟹ transporte
126734    PLANO (`excite_holonomy_flat`).
126735  
126736  HONESTIDADE. Isto NÃO fecha a testemunha contínua: a família covariante
126737  não-trivial de cantos exige transporte EXTERNO ao gerador (`U(g)` de
126738  Poincaré — o gate do canto covariante, memorando §4); a reconstrução
126739  holonomia ⟶ `R_{μνρσ}` completa segue ABERTA; a guarda anti-`S_fake`
126740  (a ação não pode ser a soma das conclusões desejadas) é princípio de
126741  design registrado no módulo do runtime. β JAMAIS entra: ρ, H genéricos.
126742  Sem sorry, sem axiom. Negativo honesto é resultado.
126743  -/
126744  
126745  namespace TGLExt
126746  
126747  open Matrix
126748  open scoped ComplexOrder MatrixOrder
126749  
126750  noncomputable section
126751  
126752  variable {n : Type} [Fintype n] [DecidableEq n]
126753  
126754  /-! ## A — o setor da ação: cada lock é um quadrado; EL seleciona o núcleo -/
126755  
126756  /-- [KERNEL] O PAREAMENTO DO LOCK: `⟨v, DᴴD v⟩ = ⟨Dv, Dv⟩` — cada setor da
126757      ação dos Three Locks é um quadrado perfeito (a positividade é estrutural,
126758      não postulada). -/
126759  theorem lock_pairing_eq (D : Matrix n n ℂ) (v : n → ℂ) :
126760      star v ⬝ᵥ (Dᴴ * D).mulVec v = star (D.mulVec v) ⬝ᵥ D.mulVec v := by
126761    rw [← Matrix.mulVec_mulVec, dotProduct_mulVec, Matrix.star_mulVec]
126762  
126763  /-- [KERNEL] ★ EULER–LAGRANGE SELECIONA O NÚCLEO: a ação dos três locks
126764      `S_{3L}[v] = ⟨v, (D_cᴴD_c + D_bᴴD_b + D_zᴴD_z) v⟩` anula SSE cada lock
126765      anula — `ker H_{3L} = ker D_c ∩ ker D_b ∩ ker D_z`. `P_F = 1_{{0}}(H_{3L})`
126766      é o projetor sobre os MINIMIZADORES da ação (derivação do operador:
126767      o canto não é escolhido depois da Lagrangiana; é o suporte do mínimo). -/
126768  theorem action_locks_zero_iff (Dc Db Dz : Matrix n n ℂ) (v : n → ℂ) :
126769      star v ⬝ᵥ (Dcᴴ * Dc + Dbᴴ * Db + Dzᴴ * Dz).mulVec v = 0 ↔
126770        Dc.mulVec v = 0 ∧ Db.mulVec v = 0 ∧ Dz.mulVec v = 0 := by
126771    have hsplit : star v ⬝ᵥ (Dcᴴ * Dc + Dbᴴ * Db + Dzᴴ * Dz).mulVec v
126772        = star (Dc.mulVec v) ⬝ᵥ Dc.mulVec v
126773          + star (Db.mulVec v) ⬝ᵥ Db.mulVec v
126774          + star (Dz.mulVec v) ⬝ᵥ Dz.mulVec v := by
126775      rw [Matrix.add_mulVec, Matrix.add_mulVec, dotProduct_add, dotProduct_add,
126776        lock_pairing_eq, lock_pairing_eq, lock_pairing_eq]
126777    rw [hsplit]
126778    constructor
126779    · intro h
126780      have h1 : (0 : ℂ) ≤ star (Dc.mulVec v) ⬝ᵥ Dc.mulVec v :=
126781        dotProduct_star_self_nonneg _
126782      have h2 : (0 : ℂ) ≤ star (Db.mulVec v) ⬝ᵥ Db.mulVec v :=
126783        dotProduct_star_self_nonneg _
126784      have h3 : (0 : ℂ) ≤ star (Dz.mulVec v) ⬝ᵥ Dz.mulVec v :=
126785        dotProduct_star_self_nonneg _
126786      have h12 := (add_eq_zero_iff_of_nonneg (add_nonneg h1 h2) h3).mp h
126787      have hcb := (add_eq_zero_iff_of_nonneg h1 h2).mp h12.1
126788      exact ⟨dotProduct_star_self_eq_zero.mp hcb.1,
126789        dotProduct_star_self_eq_zero.mp hcb.2,
126790        dotProduct_star_self_eq_zero.mp h12.2⟩
126791    · rintro ⟨h1, h2, h3⟩
126792      rw [h1, h2, h3]
126793      simp
126794  
126795  /-! ## B — Euler–Lagrange como derivada genuína: o certificado -/
126796  
126797  /-- [KERNEL] Simetria hermitiana do pareamento (parte real):
126798      `re⟨v, Hη⟩ = re⟨η, Hv⟩` para `H` hermitiana. -/
126799  theorem hermitian_pairing_re (H : Matrix n n ℂ) (hH : H.IsHermitian)
126800      (v η : n → ℂ) :
126801      (star v ⬝ᵥ H.mulVec η).re = (star η ⬝ᵥ H.mulVec v).re := by
126802    have hconj : star (star η ⬝ᵥ H.mulVec v) = star v ⬝ᵥ H.mulVec η := by
126803      rw [star_dotProduct, star_star, Matrix.star_mulVec, hH.eq,
126804        ← dotProduct_mulVec]
126805    calc (star v ⬝ᵥ H.mulVec η).re
126806        = (star (star η ⬝ᵥ H.mulVec v)).re := by rw [hconj]
126807      _ = (star η ⬝ᵥ H.mulVec v).re := by
126808          rw [Complex.star_def, Complex.conj_re]
126809  
126810  /-- [KERNEL] ★ EULER–LAGRANGE COMO DERIVADA GENUÍNA: ao longo de QUALQUER
126811      direção `η`, `d/dε S[v + εη]|_{ε=0} = 2·re⟨η, Hv⟩` (`HasDerivAt`, não
126812      forma-check). A variação da ação quadrática é o pareamento com `Hv` —
126813      "as equações de Euler–Lagrange são o certificado". -/
126814  theorem action_hasDerivAt (H : Matrix n n ℂ) (hH : H.IsHermitian)
126815      (v η : n → ℂ) :
126816      HasDerivAt
126817        (fun ε : ℝ => (star (v + (ε : ℂ) • η) ⬝ᵥ H.mulVec (v + (ε : ℂ) • η)).re)
126818        (2 * (star η ⬝ᵥ H.mulVec v).re) 0 := by
126819    have hpoly : ∀ ε : ℝ,
126820        (star (v + (ε : ℂ) • η) ⬝ᵥ H.mulVec (v + (ε : ℂ) • η)).re
126821          = (star v ⬝ᵥ H.mulVec v).re
126822            + ε * ((star η ⬝ᵥ H.mulVec v).re + (star v ⬝ᵥ H.mulVec η).re)
126823            + ε ^ 2 * (star η ⬝ᵥ H.mulVec η).re := by
126824      intro ε
126825      have hstar : star (v + (ε : ℂ) • η) = star v + (ε : ℂ) • star η := by
126826        rw [star_add, star_smul]
126827        congr 1
126828        simp [Complex.conj_ofReal]
126829      rw [Matrix.mulVec_add, Matrix.mulVec_smul, hstar]
126830      simp only [add_dotProduct, dotProduct_add, smul_dotProduct,
126831        dotProduct_smul, smul_eq_mul]
126832      simp only [Complex.add_re, Complex.mul_re, Complex.ofReal_re,
126833        Complex.ofReal_im]
126834      ring
126835    have hfun : (fun ε : ℝ =>
126836        (star (v + (ε : ℂ) • η) ⬝ᵥ H.mulVec (v + (ε : ℂ) • η)).re)
126837        = fun ε : ℝ => (star v ⬝ᵥ H.mulVec v).re
126838            + ε * ((star η ⬝ᵥ H.mulVec v).re + (star v ⬝ᵥ H.mulVec η).re)
126839            + ε ^ 2 * (star η ⬝ᵥ H.mulVec η).re :=
126840      funext hpoly
126841    rw [hfun]
126842    have hlin : HasDerivAt (fun ε : ℝ =>
126843        ε * ((star η ⬝ᵥ H.mulVec v).re + (star v ⬝ᵥ H.mulVec η).re))
126844        ((star η ⬝ᵥ H.mulVec v).re + (star v ⬝ᵥ H.mulVec η).re) 0 := by
126845      simpa using (hasDerivAt_id (0 : ℝ)).mul_const
126846        ((star η ⬝ᵥ H.mulVec v).re + (star v ⬝ᵥ H.mulVec η).re)
126847    have hquad : HasDerivAt (fun ε : ℝ =>
126848        ε ^ 2 * (star η ⬝ᵥ H.mulVec η).re) 0 0 := by
126849      have := (hasDerivAt_pow 2 (0 : ℝ)).mul_const
126850        ((star η ⬝ᵥ H.mulVec η).re)
126851      simpa using this
126852    have htotal := (hlin.const_add ((star v ⬝ᵥ H.mulVec v).re)).add hquad
126853    have hval : (star η ⬝ᵥ H.mulVec v).re + (star v ⬝ᵥ H.mulVec η).re + 0
126854        = 2 * (star η ⬝ᵥ H.mulVec v).re := by
126855      rw [hermitian_pairing_re H hH v η]
126856      ring
126857    rw [← hval]
126858    exact htotal
126859  
126860  /-- [KERNEL] ★ CRÍTICO ⟺ EQUAÇÃO DE EULER–LAGRANGE: o pareamento direcional
126861      anula em TODA direção sse `Hv = 0` (tome `η = Hv`: `⟨Hv, Hv⟩ = 0`).
126862      O físico não guarda um ponto — guarda a equação que o transporte resolve. -/
126863  theorem critical_pairing_iff (H : Matrix n n ℂ) (v : n → ℂ) :
126864      (∀ η : n → ℂ, star η ⬝ᵥ H.mulVec v = 0) ↔ H.mulVec v = 0 := by
126865    constructor
126866    · intro h
126867      exact dotProduct_star_self_eq_zero.mp (h (H.mulVec v))
126868    · intro h η
126869      rw [h]
126870      simp
126871  
126872  /-! ## C — o transporte 𝒯_{t,s}: reflexividade, composição, o Nome fixado -/
126873  
126874  /-- O TRANSPORTE modular de dois parâmetros: `𝒯_{t,s} := σ_{t−s}` — a lei
126875      da passagem entre inscrições (VERBO = transporte). -/
126876  def transport (ρ : Matrix n n ℂ) (t s : ℝ) (a : Matrix n n ℂ) :
126877      Matrix n n ℂ :=
126878    sigma ρ (t - s) a
126879  
126880  /-- [KERNEL] `𝒯_{t,t} = id`: o transporte nulo é a identidade. -/
126881  @[simp] theorem transport_refl (ρ : Matrix n n ℂ) (t : ℝ)
126882      (a : Matrix n n ℂ) : transport ρ t t a = a := by
126883    simp [transport, sigma, modPow_zero]
126884  
126885  /-- [KERNEL] ★ A LEI DE COMPOSIÇÃO: `𝒯_{t,r} ∘ 𝒯_{r,s} = 𝒯_{t,s}` — a
126886      testemunha é uma lei de composição temporal/modular, não um habitante
126887      imóvel. -/
126888  theorem transport_comp (ρ : Matrix n n ℂ) (t r s : ℝ) (a : Matrix n n ℂ) :
126889      transport ρ t r (transport ρ r s a) = transport ρ t s a := by
126890    unfold transport
126891    rw [sigma_sigma, sub_add_sub_cancel]
126892  
126893  /-- [KERNEL] ★ O NOME É FIXADO PELO SEU PRÓPRIO TRANSPORTE:
126894      `ω(𝒯_{t,s}(a)) = ω(a)` — o estado crítico (KMS) é exatamente aquele cuja
126895      lei de transporte o preserva (o encontro do variacional v52 com o
126896      transporte: o físico é a relação, não o ponto). -/
126897  theorem transport_fixes_name (ρ : Matrix n n ℂ) (t s : ℝ)
126898      (a : Matrix n n ℂ) :
126899      gibbs ρ (transport ρ t s a) = gibbs ρ a :=
126900    gibbs_sigma ρ (t - s) a
126901  
126902  /-- [KERNEL] ★ O TRANSPORTE INTERNO PRESERVA O TRAÇO: `c_{t,s} = 1` — o par
126903      honesto da compatibilidade `τ ∘ 𝒯 = c·τ` (interno `c = 1` AQUI; dual
126904      `c = e^{−s}`, já tipado em `DualScalingData`, v45 — e é EXATAMENTE essa
126905      diferença que obstrui o traço nos degraus discretos). -/
126906  theorem transport_trace (ρ : Matrix n n ℂ) (t s : ℝ) (a : Matrix n n ℂ) :
126907      (transport ρ t s a).trace = a.trace := by
126908    unfold transport sigma
126909    rw [Matrix.trace_mul_cycle, modPow_neg_mul, one_mul]
126910  
126911  /-- [KERNEL] ★ O CANTO É COVARIANTEMENTE CONSTANTE: sob o transporte gerado
126912      pelo PRÓPRIO fluxo, `P_F(t) = 𝒯_{t,s}(P_F) = P_F` (canto espectral de
126913      gerador comutante). A família NÃO-trivial de cantos exige transporte
126914      EXTERNO (`U(g)` de Poincaré) — o gate aberto do canto covariante. -/
126915  theorem transport_corner (ρ H : Matrix n n ℂ) (h : Commute ρ H)
126916      (f : ℝ → ℝ) (t s : ℝ) :
126917      transport ρ t s (cfc f H) = cfc f H :=
126918    corner_fixed_by_flow ρ H h f (t - s)
126919  
126920  /-! ## D — a testemunha-transporte tipada e o termo canônico -/
126921  
126922  /-- A LEI DO TRANSPORTE COM NOME: o tipo da testemunha do operador
126923      (`𝔚 = ({W_t}, {𝒯_{t,s}}, ℒ)` na face finita): transporte de dois
126924      parâmetros + funcional transportado. HONESTIDADE: o TIPO admite
126925      habitantes triviais (`T = id`); o conteúdo está no TERMO canônico
126926      sobre o fluxo modular (`canonicalNamedTransport`) e nos teoremas
126927      ★ acima — a mesma disciplina do v22/v23 (rigidez medida, não suposta). -/
126928  structure NamedTransportData (M : Type) where
126929    /-- o transporte `𝒯_{t,s}`. -/
126930    T : ℝ → ℝ → M → M
126931    /-- o NOME transportado (o funcional). -/
126932    name : M → ℂ
126933    /-- `𝒯_{t,t} = id`. -/
126934    refl : ∀ (t : ℝ) (x : M), T t t x = x
126935    /-- `𝒯_{t,r} ∘ 𝒯_{r,s} = 𝒯_{t,s}`. -/
126936    comp : ∀ (t r s : ℝ) (x : M), T t r (T r s x) = T t s x
126937    /-- o Nome é constante ao longo do próprio transporte. -/
126938    name_transported : ∀ (t s : ℝ) (x : M), name (T t s x) = name x
126939  
126940  /-- ★ O TERMO: o transporte modular canônico com o Nome de Gibbs —
126941      construído, não postulado (primeiro o termo; existência corolário). -/
126942  noncomputable def canonicalNamedTransport (ρ : Matrix n n ℂ) :
126943      NamedTransportData (Matrix n n ℂ) where
126944    T := fun t s a => transport ρ t s a
126945    name := gibbs ρ
126946    refl := fun t x => transport_refl ρ t x
126947    comp := fun t r s x => transport_comp ρ t r s x
126948    name_transported := fun t s x => transport_fixes_name ρ t s x
126949  
126950  /-- [KERNEL] ★ EXISTÊNCIA (corolário do termo): a testemunha-transporte
126951      com Nome existe sobre toda matriz densidade. -/
126952  theorem canonicalNamedTransport_exists (ρ : Matrix n n ℂ) :
126953      Nonempty (NamedTransportData (Matrix n n ℂ)) :=
126954    ⟨canonicalNamedTransport ρ⟩
126955  
126956  /-! ## E — a holonomia: a curvatura do transporte fecha no comutador -/
126957  
126958  /-- [KERNEL] ★ A HOLONOMIA INFINITESIMAL FECHA NO COMUTADOR:
126959      `δ_A ∘ δ_B − δ_B ∘ δ_A = δ_{[A,B]}` — a falha de comutação de dois
126960      transportes infinitesimais É a excitação gerada pelo comutador dos
126961      geradores ("gravidade = curvatura do transporte", face infinitesimal;
126962      a ponte com `[h₊, h×] = 2J` do v49: a geometria fecha no gerador de
126963      helicidade). -/
126964  theorem excite_holonomy (A B x : Matrix n n ℂ) :
126965      excite A (excite B x) - excite B (excite A x) = excite (excite A B) x := by
126966    simp only [excite]
126967    noncomm_ring
126968  
126969  /-- [KERNEL] TRANSPORTE PLANO: geradores comutantes ⟹ holonomia zero —
126970      a curvatura mede exatamente a não-comutatividade (sem contraste,
126971      sem gravidade). -/
126972  theorem excite_holonomy_flat (A B : Matrix n n ℂ) (h : Commute A B)
126973      (x : Matrix n n ℂ) :
126974      excite A (excite B x) - excite B (excite A x) = 0 := by
126975    rw [excite_holonomy]
126976    simp [excite, h.eq]
126977  
126978  end
126979  
126980  end TGLExt
126981  ''',
126982      "TGLExt/TriadMaster.lean":
126983  r'''import TGLExt.EmergenceTriad
126984  
126985  set_option autoImplicit false
126986  set_option linter.unusedSectionVars false
126987  set_option maxHeartbeats 1000000
126988  
126989  /-!
126990  # O TEOREMA MESTRE COMPLETO: H1 ∧ H2 ∧ H3 — e o 8πG de Clausius
126991    [TGLExt — v74, o fecho da composição da tríade]
126992  
126993  O v66 compôs H1 ∧ H2 ⟹ (Breuer + Nome=1 + Lorentz). Esta pedra COMPLETA a
126994  composição com a face H3 (TGL_LOCAL_HORIZON_EQUILIBRIUM = a face EINSTEIN):
126995  o equilíbrio de horizonte local tipado como dado (T = κ/2π, S = ηA, Clausius
126996  δQ = TδS) COMPÕE — e a joia quantitativa: com a entropia de Bekenstein–Hawking
126997  (η = 1/4G), **o coeficiente da equação de Einstein EMERGE por álgebra**:
126998  δQ = (κ/2π)·(δA/4G) = κ·δA/(8πG). O 8πG não é posto: SAI de Clausius.
126999  
127000  O QUE ESTA PEDRA PROVA [KERNEL]:
127001  
127002  * ★ `einstein_coefficient_from_clausius` — **O 8πG DE CLAUSIUS**: para
127003    κ, a reais e G > 0: (κ/(2π))·(a/(4G)) = κ·a/(8πG) — o coeficiente da
127004    equação de campo composto de temperatura de Unruh × entropia de área;
127005  * ★ `clausius_composition` — a face geral de H3: T = κ/(2π), δS = η·δA,
127006    δQ = T·δS ⟹ δQ = (κη/(2π))·δA (a 1ª lei modular v51 na camada de dados);
127007  * ★ `jacobi_commutator_bianchi_seed` — a SEMENTE ALGÉBRICA DE BIANCHI:
127008    [[A,B],C] + [[B,C],A] + [[C,A],B] = 0 em qualquer álgebra associativa
127009    (matrizes) — a identidade que sustenta ∇G = 0 (Bianchi contraída), o elo
127010    entre a conservação (∇T = 0, cláusula de H3) e o colchete (v63);
127011  * ★★ `emergence_master_full_triad` — **O TEOREMA MESTRE COMPLETO**:
127012    H1 (SusyRelativeData) ∧ H2 (four-frame invertível) ∧ H3
127013    (HorizonEquilibriumData) ⟹ a PÊNTADA: (1) 0 < τ(ker) < ∞ [Breuer];
127014    (2) τ/τ = 1 [o Nome pesa 1]; (3) coframe dual E⁻¹E = 1; (4) métrica
127015    soldada lorentziana por congruência; (5) δQ = κ·δA/(8πG) [o lado
127016    térmico de Einstein com o coeficiente certo]. Lean prova
127017    H1 ∧ H2 ∧ H3 ⟹ E — como a Resposta 9 pediu; NÃO que a natureza
127018    realiza H1–H3: a construção concreta prova as hipóteses (Certificados
127019    II–IV, em curso no runtime); a natureza decide a teoria.
127020  
127021  β jamais literal. Sem sorry, sem axiom. A implicação fecha; a fronteira
127022  são as hipóteses — e é exatamente onde os certificados trabalham.
127023  -/
127024  
127025  namespace TGLExt
127026  
127027  open scoped ENNReal
127028  open Matrix
127029  
127030  noncomputable section
127031  
127032  /- ═══════ 1. H3 tipado: o equilíbrio de horizonte local ═══════ -/
127033  
127034  /-- [DATA — H3, TGL\_LOCAL\_HORIZON\_EQUILIBRIUM] o certificado de
127035      equilíbrio: gravidade superficial κ, constante G > 0, temperatura de
127036      Unruh T = κ/2π, entropia de área com η = 1/(4G) (Bekenstein–Hawking),
127037      e Clausius δQ = T·δS para as variações (q, s, a). -/
127038  structure HorizonEquilibriumData where
127039    kappa : ℝ
127040    G : ℝ
127041    G_pos : 0 < G
127042    dA : ℝ
127043    dS : ℝ
127044    dQ : ℝ
127045    area_entropy : dS = dA / (4 * G)
127046    clausius : dQ = (kappa / (2 * Real.pi)) * dS
127047  
127048  /- ═══════ 2. As faces algébricas ═══════ -/
127049  
127050  /-- [KERNEL] ★ O 8πG DE CLAUSIUS: (κ/2π)·(a/4G) = κ·a/(8πG) — o
127051      coeficiente da equação de Einstein emerge da temperatura de Unruh
127052      vezes a entropia de área; nada é posto à mão. -/
127053  theorem einstein_coefficient_from_clausius (kappa a G : ℝ) (hG : G ≠ 0) :
127054      (kappa / (2 * Real.pi)) * (a / (4 * G)) = kappa * a / (8 * Real.pi * G) := by
````
