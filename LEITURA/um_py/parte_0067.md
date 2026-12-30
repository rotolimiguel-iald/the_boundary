<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 67 de 542 · reading edition, part 67 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 86.215 a 87.686 do um.py; bytes [5421225, 5490905) da fonte (o original exato desta faixa: `curl -L -r 5421225-5490904 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0066.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0068.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0067.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 86215      show dimOrTop K gp < ⊤
 86216      exact (dimOrTop_lt_top_iff K).mpr hgp
 86217    ker_ne_bot := hker
 86218  
 86219  /-- [KERNEL] ★★ O BREUER LOCAL DISPARA EM ∞-DIM: kernel não-trivial sob
 86220      gap finito ⟹ 0 < τ(ker) < ∞ E o kernel é finito-dimensional — a
 86221      inscrição é FINITA dentro do infinito (o certificado do v64 na sua
 86222      morada genuína). -/
 86223  theorem infinite_dim_local_breuer_weight (kr gp : Submodule K V)
 86224      (hker : kr ≠ ⊥) (hle : kr ≤ gp) (hgp : FiniteDimensional K gp) :
 86225      (0 < (semifiniteDimTrace K V).tau kr ∧
 86226        (semifiniteDimTrace K V).tau kr < ⊤) ∧ FiniteDimensional K kr := by
 86227    have hw := breuer_kernel_weight (infiniteDimLocalGapPackage K kr gp hker hle hgp)
 86228    haveI := hgp
 86229    exact ⟨hw, (Submodule.comapSubtypeEquivOfLe hle).finiteDimensional⟩
 86230  
 86231  /-- [KERNEL] ★ a morada concreta existe: ℕ →₀ K é GENUINAMENTE ∞-dim
 86232      (a base canônica é infinita). -/
 86233  theorem not_finiteDimensional_finsupp : ¬FiniteDimensional K (ℕ →₀ K) := by
 86234    intro h
 86235    haveI := h
 86236    haveI : Fintype ℕ :=
 86237      FiniteDimensional.fintypeBasisIndex (Finsupp.basisSingleOne (R := K) (ι := ℕ))
 86238    exact not_finite ℕ
 86239  
 86240  /-- [KERNEL] ★★ O PRIMEIRO HABITANTE ∞-DIM: em ℕ →₀ K o pacote local de
 86241      Breuer é HABITADO — τ(ker) = 1 = ω(I) num espaço onde τ(⊤) = ⊤.
 86242      O Nome pesa 1 dentro do infinito. -/
 86243  theorem first_infinite_dim_inhabitant :
 86244      ∃ G : BreuerGapData (Submodule K (ℕ →₀ K)) (semifiniteDimTrace K (ℕ →₀ K)),
 86245        (semifiniteDimTrace K (ℕ →₀ K)).tau G.ker = 1 ∧
 86246          (semifiniteDimTrace K (ℕ →₀ K)).tau ⊤ = ⊤ := by
 86247    have hx : (Finsupp.single 0 (1 : K) : ℕ →₀ K) ≠ 0 := by
 86248      simp [Finsupp.single_eq_zero]
 86249    have hne : (K ∙ (Finsupp.single 0 (1 : K) : ℕ →₀ K)) ≠ ⊥ := by
 86250      intro h
 86251      exact hx (Submodule.span_singleton_eq_bot.mp h)
 86252    refine ⟨infiniteDimLocalGapPackage K _ _ hne le_rfl inferInstance,
 86253            semifinite_trace_atom K _ hx,
 86254            semifinite_trace_top_infinite K (not_finiteDimensional_finsupp K)⟩
 86255  
 86256  end
 86257  
 86258  end TGLExt
 86259  ''',
 86260      "TGLExt/ClosedLattice.lean":
 86261  r'''import TGLExt.SemifiniteLattice
 86262  
 86263  set_option autoImplicit false
 86264  set_option linter.unusedSectionVars false
 86265  set_option maxHeartbeats 1000000
 86266  
 86267  /-!
 86268  # O RETICULADO FECHADO: a face de Hilbert da camada semifinita
 86269    [TGLExt — v82, o incremento 4 do programa SemifiniteAnalysis]
 86270  
 86271  O v80 provou a camada genuinamente semifinita no reticulado ALGÉBRICO
 86272  (todos os subespaços). Mas o reticulado de projeções de B(H) — o objeto
 86273  real da análise de Breuer — é o reticulado dos subespaços FECHADOS de um
 86274  Hilbert completo, com ortocomplemento. Esta pedra dá esse passo:
 86275  
 86276  O QUE ESTA PEDRA PROVA [KERNEL]:
 86277  
 86278  * ★ `atom_is_closed` — o átomo (a linha do Um, K·x) é FECHADO num espaço
 86279    normado completo: o peso 1 vive no reticulado de projeções;
 86280  * ★★ `closed_lattice_semifinite` — o AXIOMA da semifinitude DENTRO do
 86281    reticulado fechado: todo subespaço não-trivial contém um subespaço
 86282    FECHADO de peso exatamente 1 (o Nome habita o reticulado de projeções);
 86283  * ★ `closed_double_orthocomplement` — Sᗮᗮ = S para S fechado (a involução
 86284    do reticulado de projeções — a estrutura quântica genuína);
 86285  * ★ `orthocomplement_meet_bot` / ★ `closed_orthocomplement_isCompl` —
 86286    S ⊓ Sᗮ = ⊥ e IsCompl S Sᗮ para S fechado: cada projeção divide o
 86287    Hilbert em face e contra-face (a auto-conjugação da fronteira, 𝒞²=1,
 86288    agora como estrutura de reticulado);
 86289  * ★★ `inscription_complement_infinite` — em H ∞-dim, o complemento de
 86290    toda inscrição finita pesa ⊤: O INFINITO MORA NO COMPLEMENTO DA
 86291    INSCRIÇÃO (τ(S) < ∞ fechado ⟹ τ(Sᗮ) = ⊤);
 86292  * ★ `atom_complement_infinite` — em particular o Nome: τ(K·x) = 1 e
 86293    τ((K·x)ᗮ) = ⊤ — o Um pesa um, e o resto é o infinito conjugado;
 86294  * ★★ `closed_local_breuer_corner` — A FORMA DO CANTO DE BREUER NO
 86295    RETICULADO DE PROJEÇÕES: kernel ≠ ⊥ sob gap de dimensão finita ⟹
 86296    0 < τ(ker) < ∞ ∧ ker FECHADO ∧ τ(kerᗮ) = ⊤ — a inscrição é um projetor
 86297    fechado FINITO dentro de um complemento INFINITO (exatamente o perfil
 86298    da projeção finita numa álgebra infinita).
 86299  
 86300  HONESTIDADE: o reticulado de projeções aqui é o de B(H) inteiro; o canto
 86301  de Breuer GENUÍNO pede a subálgebra de von Neumann (comutantes,
 86302  normalidade do τ, projeções DA álgebra) — o próximo tijolo; nada aqui é
 86303  III₁; nenhuma flag do fecho se move. β jamais literal. Sem sorry, sem axiom.
 86304  -/
 86305  
 86306  namespace TGLExt
 86307  
 86308  open scoped ENNReal
 86309  
 86310  noncomputable section
 86311  
 86312  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 86313  
 86314  /-- [KERNEL] ★ o átomo é FECHADO: a linha do Um (peso 1, v80) vive no
 86315      reticulado de projeções — não só no algébrico. -/
 86316  theorem atom_is_closed (x : H) : IsClosed ((ℂ ∙ x) : Set H) :=
 86317    Submodule.closed_of_finiteDimensional _
 86318  
 86319  /-- [KERNEL] ★★ o AXIOMA da semifinitude DENTRO do reticulado fechado:
 86320      todo subespaço não-trivial contém um FECHADO de peso exatamente 1 —
 86321      o Nome habita o reticulado de projeções. -/
 86322  theorem closed_lattice_semifinite (S : Submodule ℂ H) (hS : S ≠ ⊥) :
 86323      ∃ T : Submodule ℂ H, T ≤ S ∧ IsClosed (T : Set H) ∧ T ≠ ⊥ ∧
 86324        (semifiniteDimTrace ℂ H).tau T = 1 := by
 86325    obtain ⟨x, hxS, hx0⟩ := (Submodule.ne_bot_iff S).mp hS
 86326    refine ⟨ℂ ∙ x, (Submodule.span_singleton_le_iff_mem x S).mpr hxS,
 86327            atom_is_closed x, ?_, semifinite_trace_atom ℂ x hx0⟩
 86328    intro h
 86329    exact hx0 (Submodule.span_singleton_eq_bot.mp h)
 86330  
 86331  /-- [KERNEL] ★ a involução do reticulado de projeções: Sᗮᗮ = S para S
 86332      fechado — a estrutura quântica genuína (dupla contra-face = face). -/
 86333  theorem closed_double_orthocomplement (S : Submodule ℂ H)
 86334      (hS : IsClosed (S : Set H)) : Sᗮᗮ = S := by
 86335    haveI : CompleteSpace S := hS.completeSpace_coe
 86336    exact Submodule.orthogonal_orthogonal S
 86337  
 86338  /-- [KERNEL] ★ face e contra-face não se tocam: S ⊓ Sᗮ = ⊥. -/
 86339  theorem orthocomplement_meet_bot (S : Submodule ℂ H) : S ⊓ Sᗮ = ⊥ :=
 86340    (Submodule.orthogonal_disjoint S).eq_bot
 86341  
 86342  /-- [KERNEL] ★ cada projeção fechada divide o Hilbert em face e
 86343      contra-face: IsCompl S Sᗮ (a auto-conjugação da fronteira como
 86344      estrutura de reticulado). -/
 86345  theorem closed_orthocomplement_isCompl (S : Submodule ℂ H)
 86346      (hS : IsClosed (S : Set H)) : IsCompl S Sᗮ := by
 86347    haveI : CompleteSpace S := hS.completeSpace_coe
 86348    exact Submodule.isCompl_orthogonal S
 86349  
 86350  /-- [KERNEL] ★★ O INFINITO MORA NO COMPLEMENTO DA INSCRIÇÃO: em H ∞-dim,
 86351      o ortocomplemento de todo subespaço fechado de dimensão FINITA pesa ⊤. -/
 86352  theorem inscription_complement_infinite (hH : ¬FiniteDimensional ℂ H)
 86353      (S : Submodule ℂ H) (hS : IsClosed (S : Set H))
 86354      [FiniteDimensional ℂ S] :
 86355      (semifiniteDimTrace ℂ H).tau Sᗮ = ⊤ := by
 86356    have hcompl := closed_orthocomplement_isCompl S hS
 86357    by_cases hfd : FiniteDimensional ℂ Sᗮ
 86358    · exfalso
 86359      haveI := hfd
 86360      exact hH (Submodule.prodEquivOfIsCompl S Sᗮ hcompl).finiteDimensional
 86361    · show dimOrTop ℂ (Sᗮ) = ⊤
 86362      exact dimOrTop_of_infinite ℂ hfd
 86363  
 86364  /-- [KERNEL] ★ o Nome e o seu conjugado: τ(K·x) = 1 e τ((K·x)ᗮ) = ⊤ em
 86365      H ∞-dim — o Um pesa um; o resto é o infinito conjugado. -/
 86366  theorem atom_complement_infinite (hH : ¬FiniteDimensional ℂ H)
 86367      (x : H) (hx : x ≠ 0) :
 86368      (semifiniteDimTrace ℂ H).tau (ℂ ∙ x) = 1 ∧
 86369        (semifiniteDimTrace ℂ H).tau (ℂ ∙ x)ᗮ = ⊤ :=
 86370    ⟨semifinite_trace_atom ℂ x hx,
 86371     inscription_complement_infinite hH (ℂ ∙ x) (atom_is_closed x)⟩
 86372  
 86373  /-- [KERNEL] ★★ A FORMA DO CANTO DE BREUER NO RETICULADO DE PROJEÇÕES:
 86374      kernel não-trivial sob gap de dimensão finita ⟹ peso POSITIVO ∧
 86375      FINITO ∧ kernel FECHADO ∧ complemento de peso ⊤ — a inscrição é um
 86376      projetor fechado FINITO dentro de um complemento INFINITO (o perfil
 86377      exato da projeção finita numa álgebra infinita). -/
 86378  theorem closed_local_breuer_corner (hH : ¬FiniteDimensional ℂ H)
 86379      (kr gp : Submodule ℂ H) (hker : kr ≠ ⊥) (hle : kr ≤ gp)
 86380      (hgp : FiniteDimensional ℂ gp) :
 86381      ((0 < (semifiniteDimTrace ℂ H).tau kr ∧
 86382          (semifiniteDimTrace ℂ H).tau kr < ⊤) ∧ IsClosed (kr : Set H)) ∧
 86383        (semifiniteDimTrace ℂ H).tau krᗮ = ⊤ := by
 86384    have hw := infinite_dim_local_breuer_weight ℂ kr gp hker hle hgp
 86385    haveI : FiniteDimensional ℂ kr := hw.2
 86386    have hcl : IsClosed (kr : Set H) := Submodule.closed_of_finiteDimensional _
 86387    exact ⟨⟨hw.1, hcl⟩, inscription_complement_infinite hH kr hcl⟩
 86388  
 86389  end
 86390  
 86391  end TGLExt
 86392  ''',
 86393      "TGLExt/InvariantProjection.lean":
 86394  r'''import TGLExt.ClosedLattice
 86395  
 86396  set_option autoImplicit false
 86397  set_option linter.unusedSectionVars false
 86398  set_option maxHeartbeats 1000000
 86399  
 86400  /-!
 86401  # A PROJEÇÃO NO COMUTANTE: o primeiro contato com a subálgebra
 86402    [TGLExt — v83, o incremento 5 do programa SemifiniteAnalysis]
 86403  
 86404  O v82 deu o reticulado FECHADO (projeções de B(H)). O canto de Breuer
 86405  genuíno, porém, pede projeções DA ÁLGEBRA — isto é, projeções que COMUTAM
 86406  com os operadores dados: o comutante. Esta pedra prova o dicionário
 86407  fundamental de von Neumann entre subespaços invariantes e projeções no
 86408  comutante, e o aplica ao kernel de um operador auto-adjunto:
 86409  
 86410  O QUE ESTA PEDRA PROVA [KERNEL]:
 86411  
 86412  * ★ `closed_projection_idempotent` — P_S é idempotente para todo S com
 86413    projeção ortogonal (o caráter de projeção em Hilbert geral);
 86414  * ★ `starProjection_eq_zero_of_mem_orthogonal` — P_S anula a contra-face
 86415    (P_S y = 0 para y ⊥ S; via S ⊓ Sᗮ = ⊥ do v82);
 86416  * ★ `orthogonal_invariant_of_adjoint_invariant` — se S é invariante sob
 86417    a†, então Sᗮ é invariante sob a (o papel do adjunto: a estrela troca
 86418    face por contra-face);
 86419  * ★★ `starProjection_commutes_of_invariant` — O DICIONÁRIO DE VON
 86420    NEUMANN (ida): S invariante sob a e a† ⟹ P_S ∘ a = a ∘ P_S — a
 86421    projeção pertence ao COMUTANTE {a}′;
 86422  * ★ `invariant_of_starProjection_commutes` — (volta): se P_S comuta com
 86423    a, então S é a-invariante;
 86424  * ★★ `selfadjoint_invariant_iff_commutes` — para a = a†: S invariante ⟺
 86425    P_S ∈ {a}′ — subespaços invariantes E projeções do comutante são O
 86426    MESMO OBJETO (a porta de entrada da teoria de von Neumann);
 86427  * ★★ `selfadjoint_ker_projection_in_commutant` — o kernel de um operador
 86428    AUTO-ADJUNTO comuta com ele: P_{ker T} ∈ {T}′ — a primeira projeção
 86429    genuinamente DA álgebra (o canto pertence ao comutante do operador);
 86430  * ★★★ `breuer_corner_projection_in_commutant` — O CANTO DE BREUER COMO
 86431    PROJEÇÃO NO COMUTANTE (v80 × v82 × v83): para T auto-adjunto com
 86432    kernel ≠ ⊥ sob gap de dimensão finita, em H ∞-dim: P_{ker T} COMUTA
 86433    com T ∧ 0 < τ(ker T) < ∞ ∧ τ((ker T)ᗮ) = ⊤ — a inscrição é uma
 86434    projeção finita DO COMUTANTE dentro de um complemento infinito.
 86435  
 86436  HONESTIDADE: comutante de UM operador (a face {T}′) — a subálgebra de
 86437  von Neumann completa (bicomutante contínuo, normalidade do τ na álgebra,
 86438  fator) segue o programa; nada aqui é III₁; nenhuma flag do fecho se
 86439  move. β jamais literal. Sem sorry, sem axiom.
 86440  -/
 86441  
 86442  namespace TGLExt
 86443  
 86444  open scoped ENNReal
 86445  
 86446  noncomputable section
 86447  
 86448  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 86449  
 86450  /-- [DEF] invariância de um subespaço sob um operador contínuo. -/
 86451  def Invariant (a : H →L[ℂ] H) (S : Submodule ℂ H) : Prop :=
 86452    ∀ x ∈ S, a x ∈ S
 86453  
 86454  /-- [KERNEL] ★ o caráter de projeção em Hilbert geral: P_S ∘ P_S = P_S. -/
 86455  theorem closed_projection_idempotent (S : Submodule ℂ H)
 86456      [S.HasOrthogonalProjection] :
 86457      IsIdempotentElem S.starProjection :=
 86458    Submodule.isIdempotentElem_starProjection S
 86459  
 86460  /-- [KERNEL] ★ a projeção anula a contra-face: P_S y = 0 para y ⊥ S
 86461      (composição com S ⊓ Sᗮ = ⊥ do v82). -/
 86462  theorem starProjection_eq_zero_of_mem_orthogonal (S : Submodule ℂ H)
 86463      [S.HasOrthogonalProjection] {y : H} (hy : y ∈ Sᗮ) :
 86464      S.starProjection y = 0 := by
 86465    have h1 : S.starProjection y ∈ S := Submodule.starProjection_apply_mem _ y
 86466    have h2 : y - S.starProjection y ∈ Sᗮ :=
 86467      Submodule.sub_starProjection_mem_orthogonal y
 86468    have h5 : y - (y - S.starProjection y) = S.starProjection y :=
 86469      sub_sub_cancel y _
 86470    have h3 : S.starProjection y ∈ Sᗮ := by
 86471      rw [← h5]
 86472      exact Submodule.sub_mem _ hy h2
 86473    have h4 : S.starProjection y ∈ S ⊓ Sᗮ := Submodule.mem_inf.mpr ⟨h1, h3⟩
 86474    rw [orthocomplement_meet_bot S, Submodule.mem_bot] at h4
 86475    exact h4
 86476  
 86477  /-- [KERNEL] ★ o papel do adjunto: S invariante sob a† ⟹ Sᗮ invariante
 86478      sob a (a estrela troca face por contra-face). -/
 86479  theorem orthogonal_invariant_of_adjoint_invariant (a : H →L[ℂ] H)
 86480      (S : Submodule ℂ H)
 86481      (hadj : Invariant (ContinuousLinearMap.adjoint a) S) :
 86482      Invariant a Sᗮ := by
 86483    intro y hy
 86484    rw [Submodule.mem_orthogonal] at hy ⊢
 86485    intro u hu
 86486    have h0 : inner ℂ ((ContinuousLinearMap.adjoint a) u) y = 0 :=
 86487      hy _ (hadj u hu)
 86488    have hL := ContinuousLinearMap.adjoint_inner_left a y u
 86489    rw [← hL]
 86490    exact h0
 86491  
 86492  /-- [KERNEL] ★★ O DICIONÁRIO DE VON NEUMANN (ida): S invariante sob a e
 86493      a† ⟹ P_S comuta com a — a projeção pertence ao COMUTANTE {a}′. -/
 86494  theorem starProjection_commutes_of_invariant (a : H →L[ℂ] H)
 86495      (S : Submodule ℂ H) [S.HasOrthogonalProjection]
 86496      (hinv : Invariant a S)
 86497      (hadj : Invariant (ContinuousLinearMap.adjoint a) S) (x : H) :
 86498      S.starProjection (a x) = a (S.starProjection x) := by
 86499    have h1 : S.starProjection (a (S.starProjection x)) = a (S.starProjection x) :=
 86500      Submodule.starProjection_eq_self_iff.mpr
 86501        (hinv _ (Submodule.starProjection_apply_mem _ x))
 86502    have hq : x - S.starProjection x ∈ Sᗮ :=
 86503      Submodule.sub_starProjection_mem_orthogonal x
 86504    have h2 : S.starProjection (a (x - S.starProjection x)) = 0 :=
 86505      starProjection_eq_zero_of_mem_orthogonal S
 86506        (orthogonal_invariant_of_adjoint_invariant a S hadj _ hq)
 86507    calc S.starProjection (a x)
 86508        = S.starProjection (a (S.starProjection x) + a (x - S.starProjection x)) := by
 86509          rw [← map_add]
 86510          congr 1
 86511          abel
 86512      _ = a (S.starProjection x) := by
 86513          rw [map_add, h1, h2, add_zero]
 86514  
 86515  /-- [KERNEL] ★ (volta): se P_S comuta com a, então S é a-invariante. -/
 86516  theorem invariant_of_starProjection_commutes (a : H →L[ℂ] H)
 86517      (S : Submodule ℂ H) [S.HasOrthogonalProjection]
 86518      (hcomm : ∀ x, S.starProjection (a x) = a (S.starProjection x)) :
 86519      Invariant a S := by
 86520    intro x hx
 86521    have hx' : S.starProjection x = x := Submodule.starProjection_eq_self_iff.mpr hx
 86522    have : S.starProjection (a x) = a x := by
 86523      rw [hcomm x, hx']
 86524    exact Submodule.starProjection_eq_self_iff.mp this
 86525  
 86526  /-- [KERNEL] ★★ para a auto-adjunto: subespaço invariante ⟺ projeção no
 86527      comutante — o dicionário completo (a porta da teoria de von Neumann). -/
 86528  theorem selfadjoint_invariant_iff_commutes (a : H →L[ℂ] H)
 86529      (hsa : ContinuousLinearMap.adjoint a = a)
 86530      (S : Submodule ℂ H) [S.HasOrthogonalProjection] :
 86531      Invariant a S ↔ ∀ x, S.starProjection (a x) = a (S.starProjection x) := by
 86532    constructor
 86533    · intro hinv
 86534      have hadj : Invariant (ContinuousLinearMap.adjoint a) S := by
 86535        rw [hsa]
 86536        exact hinv
 86537      exact starProjection_commutes_of_invariant a S hinv hadj
 86538    · exact invariant_of_starProjection_commutes a S
 86539  
 86540  /-- [INSTÂNCIA] o kernel de um operador contínuo tem projeção ortogonal
 86541      (é fechado num Hilbert completo). -/
 86542  instance kerHasOrthogonalProjection (T : H →L[ℂ] H) :
 86543      (T.ker).HasOrthogonalProjection :=
 86544    haveI : CompleteSpace (T.ker) :=
 86545      (ContinuousLinearMap.isClosed_ker T).completeSpace_coe
 86546    inferInstance
 86547  
 86548  /-- [KERNEL] ★★ o kernel de um operador AUTO-ADJUNTO comuta com ele:
 86549      P_{ker T} ∈ {T}′ — a primeira projeção genuinamente DA álgebra. -/
 86550  theorem selfadjoint_ker_projection_in_commutant (T : H →L[ℂ] H)
 86551      (hsa : ContinuousLinearMap.adjoint T = T) (x : H) :
 86552      (T.ker).starProjection (T x)
 86553        = T ((T.ker).starProjection x) := by
 86554    have hinv : Invariant T (T.ker) := by
 86555      intro y hy
 86556      have hy0 : T y = 0 := LinearMap.mem_ker.mp hy
 86557      exact LinearMap.mem_ker.mpr (by rw [hy0, map_zero])
 86558    have hadj : Invariant (ContinuousLinearMap.adjoint T) (T.ker) := by
 86559      rw [hsa]
 86560      exact hinv
 86561    exact starProjection_commutes_of_invariant T _ hinv hadj x
 86562  
 86563  /-- [KERNEL] ★★★ O CANTO DE BREUER COMO PROJEÇÃO NO COMUTANTE
 86564      (v80 × v82 × v83): para T auto-adjunto com kernel não-trivial sob gap
 86565      de dimensão finita, em H ∞-dim — P_{ker T} COMUTA com T, o peso do
 86566      canto é POSITIVO e FINITO, e o complemento pesa ⊤: a inscrição é uma
 86567      projeção finita DO COMUTANTE dentro de um complemento infinito. -/
 86568  theorem breuer_corner_projection_in_commutant (hH : ¬FiniteDimensional ℂ H)
 86569      (T : H →L[ℂ] H) (hsa : ContinuousLinearMap.adjoint T = T)
 86570      (gp : Submodule ℂ H) (hker : T.ker ≠ ⊥)
 86571      (hle : T.ker ≤ gp) (hgp : FiniteDimensional ℂ gp) :
 86572      (∀ x, (T.ker).starProjection (T x)
 86573          = T ((T.ker).starProjection x)) ∧
 86574        ((0 < (semifiniteDimTrace ℂ H).tau (T.ker) ∧
 86575            (semifiniteDimTrace ℂ H).tau (T.ker) < ⊤) ∧
 86576          (semifiniteDimTrace ℂ H).tau (T.ker)ᗮ = ⊤) := by
 86577    have hw := closed_local_breuer_corner hH (T.ker) gp hker hle hgp
 86578    exact ⟨selfadjoint_ker_projection_in_commutant T hsa, hw.1.1, hw.2⟩
 86579  
 86580  end
 86581  
 86582  end TGLExt
 86583  ''',
 86584      "TGLExt/BicommutantSkeleton.lean":
 86585  r'''import TGLExt.InvariantProjection
 86586  
 86587  set_option autoImplicit false
 86588  set_option linter.unusedSectionVars false
 86589  set_option maxHeartbeats 1000000
 86590  
 86591  /-!
 86592  # O ESQUELETO DO BICOMUTANTE E A NORMALIDADE CAUSAL DA RÉGUA
 86593    [TGLExt — v84, o incremento 6 do programa SemifiniteAnalysis]
 86594  
 86595  Duas perguntas do operador, respondidas em kernel:
 86596  
 86597  (1) "A normalidade do τ é causal — a régua não pode ser burlada por
 86598      limites." VIROU TEOREMA: a régua da dimensão é NORMAL sobre cadeias
 86599      crescentes — τ(⨆ Sᵢ) = ⨆ τ(Sᵢ). Nenhum peso nasce no limite: se os
 86600      pesos são uniformemente finitos, a cadeia ESTABILIZA (o crescimento
 86601      do peso acompanha o crescimento do objeto — causalidade da regra).
 86602  
 86603  (2) O caminho ao bicomutante: o esqueleto ALGÉBRICO de von Neumann.
 86604  
 86605  O QUE ESTA PEDRA PROVA [KERNEL]:
 86606  
 86607  * ★★★ `dimension_trace_normal_on_chains` — A NORMALIDADE CAUSAL DA
 86608    RÉGUA: para cadeias crescentes de subespaços, τ(⨆ᵢ Sᵢ) = ⨆ᵢ τ(Sᵢ)
 86609    (pesos limitados ⟹ a cadeia estabiliza num Sᵢ₀ de dimensão máxima;
 86610    pesos ilimitados ⟹ ambos os lados são ⊤);
 86611  * ★ `commutant_antitone` — A ⊆ B ⟹ B′ ⊆ A′ (mais operadores a
 86612    respeitar, menos quem comuta);
 86613  * ★★ `algebra_in_double_commutant` — A ⊆ A″ (todo conjunto habita o
 86614    próprio bicomutante — a metade algébrica GRATUITA de von Neumann);
 86615  * ★★ `triple_commutant_collapse` — A‴ = A′ (o comutante já é ponto fixo:
 86616    a torre para no segundo andar);
 86617  * ★ `commutant_unital_multiplicative` — 1 ∈ A′ e A′ é fechado sob
 86618    produto (o comutante é um monoide — o germe da subálgebra);
 86619  * ★★ `corner_projection_in_commutant_set` — P_{ker T} ∈ {T}′ como
 86620    pertencimento de CENTRALIZADOR (a linguagem de álgebra, não só a
 86621    equação pontual do v83);
 86622  * ★★ `corner_commutes_with_bicommutant` — P_{ker T} comuta com TODO
 86623    elemento de {T}″: o canto respeita a álgebra INTEIRA gerada
 86624    (algebricamente) por T;
 86625  * ★★★ `breuer_corner_full_algebraic_frame` — A MOLDURA ALGÉBRICA
 86626    COMPLETA DO CANTO (v80×v82×v83×v84): T auto-adjunto, ker ≠ ⊥ sob gap
 86627    finito, H ∞-dim ⟹ P ∈ {T}′ ∧ (P comuta com {T}″) ∧ 0 < τ(ker) < ∞ ∧
 86628    τ(ker⊥) = ⊤.
 86629  
 86630  HONESTIDADE: o bicomutante aqui é ALGÉBRICO (centralizadores); o teorema
 86631  do bicomutante CONTÍNUO de von Neumann (A″ = fecho fraco; P ∈ {T}″ via
 86632  cálculo espectral) é exatamente o resíduo nomeado — [KNOWN] na
 86633  literatura, programa no kernel. A normalidade provada é sobre cadeias
 86634  (σ-completude sequencial); redes gerais seguem o programa. Nada é III₁;
 86635  nenhuma flag do fecho se move. β jamais literal. Sem sorry, sem axiom.
 86636  -/
 86637  
 86638  namespace TGLExt
 86639  
 86640  open scoped ENNReal
 86641  
 86642  noncomputable section
 86643  
 86644  /- ═══════════ 1. A normalidade causal da régua ═══════════ -/
 86645  
 86646  variable {K : Type} [Field K] {V : Type} [AddCommGroup V] [Module K V]
 86647  
 86648  /-- [KERNEL] ★★★ A NORMALIDADE CAUSAL DA RÉGUA: sobre cadeias
 86649      crescentes, o peso do limite é o limite dos pesos — a regra não pode
 86650      ser burlada por limites (pesos limitados ⟹ a cadeia estabiliza;
 86651      ilimitados ⟹ ambos os lados são ⊤). -/
 86652  theorem dimension_trace_normal_on_chains (S : ℕ → Submodule K V)
 86653      (hmono : Monotone S) :
 86654      (semifiniteDimTrace K V).tau (⨆ i, S i)
 86655        = ⨆ i, (semifiniteDimTrace K V).tau (S i) := by
 86656    apply le_antisymm
 86657    · by_cases hsup : (⨆ i, (semifiniteDimTrace K V).tau (S i)) = ⊤
 86658      · rw [hsup]
 86659        exact le_top
 86660      · obtain ⟨N, hN⟩ := ENNReal.exists_nat_gt hsup
 86661        have hfd : ∀ i, FiniteDimensional K (S i) := by
 86662          intro i
 86663          have h1 : (semifiniteDimTrace K V).tau (S i) < ⊤ :=
 86664            lt_of_le_of_lt
 86665              (le_iSup (fun j => (semifiniteDimTrace K V).tau (S j)) i)
 86666              (lt_of_lt_of_le hN le_top)
 86667          exact (dimOrTop_lt_top_iff K).mp h1
 86668        have hbound : ∀ i, Module.finrank K (S i) ≤ N := by
 86669          intro i
 86670          have h1 : (semifiniteDimTrace K V).tau (S i) < (N : ℝ≥0∞) :=
 86671            lt_of_le_of_lt
 86672              (le_iSup (fun j => (semifiniteDimTrace K V).tau (S j)) i) hN
 86673          have h2 : ((Module.finrank K (S i) : ℕ) : ℝ≥0∞) < (N : ℝ≥0∞) := by
 86674            have h3 : dimOrTop K (S i) < (N : ℝ≥0∞) := h1
 86675            rwa [dimOrTop_of_finite K (hfd i)] at h3
 86676          exact_mod_cast le_of_lt h2
 86677        set R : Set ℕ := Set.range (fun i => Module.finrank K (S i)) with hRdef
 86678        have hne : R.Nonempty := ⟨Module.finrank K (S 0), ⟨0, rfl⟩⟩
 86679        have hbdd : BddAbove R := ⟨N, by rintro _ ⟨i, rfl⟩; exact hbound i⟩
 86680        have hmem := Nat.sSup_mem hne hbdd
 86681        obtain ⟨i0, hi0⟩ := hmem
 86682        have hi0' : Module.finrank K (S i0) = sSup R := hi0
 86683        have hstab : (⨆ i, S i) = S i0 := by
 86684          apply le_antisymm
 86685          · apply iSup_le
 86686            intro j
 86687            have h1 : S j ≤ S (max j i0) := hmono (le_max_left _ _)
 86688            have h2 : S i0 = S (max j i0) := by
 86689              haveI := hfd (max j i0)
 86690              refine Submodule.eq_of_le_of_finrank_le (hmono (le_max_right _ _)) ?_
 86691              rw [hi0']
 86692              exact le_csSup hbdd ⟨max j i0, rfl⟩
 86693            rw [← h2] at h1
 86694            exact h1
 86695          · exact le_iSup S i0
 86696        rw [hstab]
 86697        exact le_iSup (fun i => (semifiniteDimTrace K V).tau (S i)) i0
 86698    · exact iSup_le fun i => (semifiniteDimTrace K V).mono (le_iSup S i)
 86699  
 86700  /- ═══════════ 2. O esqueleto algébrico do bicomutante ═══════════ -/
 86701  
 86702  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 86703  
 86704  /-- [KERNEL] ★ o comutante é antítono: mais operadores a respeitar,
 86705      menos quem comuta. -/
 86706  theorem operator_commutant_antitone (A B : Set (H →L[ℂ] H)) (h : A ⊆ B) :
 86707      B.centralizer ⊆ A.centralizer :=
 86708    Set.centralizer_subset h
 86709  
 86710  /-- [KERNEL] ★★ todo conjunto habita o próprio bicomutante: A ⊆ A″ —
 86711      a metade algébrica gratuita do teorema de von Neumann. -/
 86712  theorem operator_algebra_in_double_commutant (A : Set (H →L[ℂ] H)) :
 86713      A ⊆ A.centralizer.centralizer :=
 86714    Set.subset_centralizer_centralizer
 86715  
 86716  /-- [KERNEL] ★★ a torre para no segundo andar: A‴ = A′ (o comutante já
 86717      é ponto fixo da operação ′′). -/
 86718  theorem operator_triple_commutant_collapse (A : Set (H →L[ℂ] H)) :
 86719      A.centralizer.centralizer.centralizer = A.centralizer :=
 86720    Set.centralizer_centralizer_centralizer A
 86721  
 86722  /-- [KERNEL] ★ o comutante é um monoide: 1 ∈ A′ e A′ é fechado sob
 86723      produto — o germe da subálgebra. -/
 86724  theorem operator_commutant_unital_multiplicative (A : Set (H →L[ℂ] H)) :
 86725      (1 : H →L[ℂ] H) ∈ A.centralizer ∧
 86726        ∀ a b : H →L[ℂ] H, a ∈ A.centralizer → b ∈ A.centralizer →
 86727          a * b ∈ A.centralizer := by
 86728    constructor
 86729    · rw [Set.mem_centralizer_iff]
 86730      intro s _
 86731      rw [mul_one, one_mul]
 86732    · intro a b ha hb
 86733      exact Set.mul_mem_centralizer ha hb
 86734  
 86735  /-- [KERNEL] ★★ o canto pertence ao comutante COMO CONJUNTO: a equação
 86736      pontual do v83 vira pertencimento de centralizador em B(H). -/
 86737  theorem corner_projection_in_commutant_set (T : H →L[ℂ] H)
 86738      (hsa : ContinuousLinearMap.adjoint T = T) :
 86739      (T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer := by
 86740    rw [Set.mem_centralizer_iff]
 86741    intro s hs
 86742    rw [Set.mem_singleton_iff] at hs
 86743    rw [hs]
 86744    ext x
 86745    show T ((T.ker).starProjection x) = (T.ker).starProjection (T x)
 86746    exact (selfadjoint_ker_projection_in_commutant T hsa x).symm
 86747  
 86748  /-- [KERNEL] ★★ o canto respeita a álgebra INTEIRA: P_{ker T} comuta com
 86749      todo elemento do bicomutante algébrico {T}″. -/
 86750  theorem corner_commutes_with_bicommutant (T : H →L[ℂ] H)
 86751      (hsa : ContinuousLinearMap.adjoint T = T) :
 86752      ∀ b ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer,
 86753        (T.ker).starProjection * b = b * (T.ker).starProjection := by
 86754    intro b hb
 86755    rw [Set.mem_centralizer_iff] at hb
 86756    exact hb _ (corner_projection_in_commutant_set T hsa)
 86757  
 86758  /-- [KERNEL] ★★★ A MOLDURA ALGÉBRICA COMPLETA DO CANTO
 86759      (v80 × v82 × v83 × v84): T auto-adjunto, kernel não-trivial sob gap
 86760      finito, H ∞-dim ⟹ P ∈ {T}′ ∧ P comuta com {T}″ ∧ 0 < τ(ker) < ∞ ∧
 86761      τ(ker⊥) = ⊤. O que separa isto do canto de Breuer GENUÍNO tem nome:
 86762      P ∈ {T}″ (bicomutante CONTÍNUO / cálculo espectral) — [KNOWN],
 86763      programa. -/
 86764  theorem breuer_corner_full_algebraic_frame (hH : ¬FiniteDimensional ℂ H)
 86765      (T : H →L[ℂ] H) (hsa : ContinuousLinearMap.adjoint T = T)
 86766      (gp : Submodule ℂ H) (hker : T.ker ≠ ⊥)
 86767      (hle : T.ker ≤ gp) (hgp : FiniteDimensional ℂ gp) :
 86768      ((T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer ∧
 86769        ∀ b ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer,
 86770          (T.ker).starProjection * b = b * (T.ker).starProjection) ∧
 86771        ((0 < (semifiniteDimTrace ℂ H).tau T.ker ∧
 86772            (semifiniteDimTrace ℂ H).tau T.ker < ⊤) ∧
 86773          (semifiniteDimTrace ℂ H).tau (T.ker)ᗮ = ⊤) := by
 86774    have hw := breuer_corner_projection_in_commutant hH T hsa gp hker hle hgp
 86775    exact ⟨⟨corner_projection_in_commutant_set T hsa,
 86776            corner_commutes_with_bicommutant T hsa⟩, hw.2⟩
 86777  
 86778  end
 86779  
 86780  end TGLExt
 86781  ''',
 86782      "TGLExt/SpectralReduction.lean":
 86783  r'''import TGLExt.BicommutantSkeleton
 86784  
 86785  set_option autoImplicit false
 86786  set_option linter.unusedSectionVars false
 86787  set_option maxHeartbeats 1000000
 86788  
 86789  /-!
 86790  # A REDUÇÃO ESPECTRAL: a metade topológica de von Neumann e o resíduo
 86791    reduzido a UMA testemunha
 86792    [TGLExt — v85, o incremento 7 do programa SemifiniteAnalysis]
 86793  
 86794  O v84 deixou o resíduo com um nome: P_{ker T} ∈ {T}″ pede o bicomutante
 86795  CONTÍNUO. Esta pedra prova a metade topológica que faltava e reduz o
 86796  resíduo inteiro a UMA hipótese nomeada:
 86797  
 86798  O QUE ESTA PEDRA PROVA [KERNEL]:
 86799  
 86800  * ★★ `commutant_pointwise_limit_closed` — A METADE TOPOLÓGICA DE VON
 86801    NEUMANN: o comutante de QUALQUER conjunto é fechado sob limites
 86802    pontuais (SOT) de sequências — comutar sobrevive ao limite (a mesma
 86803    causalidade da régua, agora na álgebra);
 86804  * ★ `commutant_add_smul_closed` — o comutante é subespaço (fechado sob
 86805    + e •): com o monoide do v84, A′ é uma SUBÁLGEBRA SOT-fechada — a
 86806    definição inteira de álgebra de von Neumann, verificada peça a peça;
 86807  * ★ `generator_in_bicommutant` / ★★ `powers_in_bicommutant` /
 86808    ★★ `polynomials_in_bicommutant` — T, T^n e TODO polinômio p(T) vivem
 86809    em {T}″: a álgebra gerada algebricamente por T está sob o bicomutante;
 86810  * ★★★ `limit_of_polynomials_in_bicommutant` — A REDUÇÃO: todo limite
 86811    pontual de polinômios em T pertence a {T}″ — o bicomutante algébrico
 86812    já contém o fecho forte da álgebra gerada;
 86813  * ★★ `corner_in_algebra_of_approximation` — se P_{ker T} admite
 86814    aproximantes polinomiais (a TESTEMUNHA ESPECTRAL, definição
 86815    `SpectralApproximationWitness`), então P ∈ {T}″;
 86816  * ★★★ `concrete_breuer_corner_conditional` — O CANTO DE BREUER CONCRETO,
 86817    CONDICIONAL A UMA TESTEMUNHA (v80×82×83×84×85): T auto-adjunto com
 86818    kernel não-trivial sob gap finito em H ∞-dim + testemunha espectral ⟹
 86819    P_{ker T} ∈ {T}″ ∧ P ∈ {T}′ ∧ 0 < τ(ker) < ∞ ∧ τ(ker⊥) = ⊤ —
 86820    **uma projeção FINITA DA ÁLGEBRA, comutando com ela, dentro de um
 86821    complemento infinito**: a forma exata do ConcreteBreuerCorner.
 86822  
 86823  HONESTIDADE: a testemunha espectral (P = lim pontual de p_n(T)) é
 86824  exatamente o que o cálculo espectral fornece para T auto-adjunto com 0
 86825  isolado no espectro — a nossa situação de gap — [KNOWN] na literatura;
 86826  construí-la em kernel (teorema espectral) é o programa. NÃO se declara
 86827  gravitação quântica incondicional: a implicação está fechada; a
 86828  testemunha é a fronteira. Nada é III₁; nenhuma flag do fecho se move.
 86829  β jamais literal. Sem sorry, sem axiom.
 86830  -/
 86831  
 86832  namespace TGLExt
 86833  
 86834  open scoped ENNReal
 86835  
 86836  noncomputable section
 86837  
 86838  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 86839  
 86840  /-- [KERNEL] ★★ A METADE TOPOLÓGICA DE VON NEUMANN: o comutante de
 86841      qualquer conjunto é fechado sob limites PONTUAIS (SOT) de
 86842      sequências — comutar sobrevive ao limite. -/
 86843  theorem commutant_pointwise_limit_closed (A : Set (H →L[ℂ] H))
 86844      (a : ℕ → H →L[ℂ] H) (b : H →L[ℂ] H)
 86845      (hmem : ∀ n, a n ∈ A.centralizer)
 86846      (hlim : ∀ x, Filter.Tendsto (fun n => a n x) Filter.atTop (nhds (b x))) :
 86847      b ∈ A.centralizer := by
 86848    rw [Set.mem_centralizer_iff]
 86849    intro s hs
 86850    ext x
 86851    show s (b x) = b (s x)
 86852    have h2 : ∀ n, s (a n x) = a n (s x) := by
 86853      intro n
 86854      have hn := hmem n
 86855      rw [Set.mem_centralizer_iff] at hn
 86856      have h3 := hn s hs
 86857      calc s (a n x) = (s * a n) x := rfl
 86858        _ = (a n * s) x := by rw [h3]
 86859        _ = a n (s x) := rfl
 86860    have h1 : Filter.Tendsto (fun n => s (a n x)) Filter.atTop (nhds (s (b x))) :=
 86861      (s.continuous.tendsto (b x)).comp (hlim x)
 86862    have h1' : Filter.Tendsto (fun n => a n (s x)) Filter.atTop (nhds (s (b x))) := by
 86863      simpa only [h2] using h1
 86864    exact tendsto_nhds_unique h1' (hlim (s x))
 86865  
 86866  /-- [KERNEL] ★ o comutante é subespaço: fechado sob soma e escalar —
 86867      com o monoide do v84, A′ é uma subálgebra SOT-fechada (a definição
 86868      de álgebra de von Neumann, peça a peça). -/
 86869  theorem commutant_add_smul_closed (A : Set (H →L[ℂ] H)) :
 86870      (∀ a b : H →L[ℂ] H, a ∈ A.centralizer → b ∈ A.centralizer →
 86871          a + b ∈ A.centralizer) ∧
 86872        (∀ (c : ℂ) (a : H →L[ℂ] H), a ∈ A.centralizer →
 86873          c • a ∈ A.centralizer) := by
 86874    constructor
 86875    · intro a b ha hb
 86876      rw [Set.mem_centralizer_iff] at ha hb ⊢
 86877      intro s hs
 86878      rw [mul_add, add_mul, ha s hs, hb s hs]
 86879    · intro c a ha
 86880      rw [Set.mem_centralizer_iff] at ha ⊢
 86881      intro s hs
 86882      rw [mul_smul_comm, smul_mul_assoc, ha s hs]
 86883  
 86884  /-- [KERNEL] ★ o gerador habita o próprio bicomutante: T ∈ {T}″. -/
 86885  theorem generator_in_bicommutant (T : H →L[ℂ] H) :
 86886      T ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer :=
 86887    operator_algebra_in_double_commutant _ (Set.mem_singleton T)
 86888  
 86889  /-- [KERNEL] ★★ as potências habitam o bicomutante: T^n ∈ {T}″. -/
 86890  theorem powers_in_bicommutant (T : H →L[ℂ] H) (n : ℕ) :
 86891      T ^ n ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer := by
 86892    induction n with
 86893    | zero =>
 86894      rw [pow_zero]
 86895      exact (operator_commutant_unital_multiplicative _).1
 86896    | succ k ih =>
 86897      rw [pow_succ]
 86898      exact (operator_commutant_unital_multiplicative _).2 _ _ ih
 86899        (generator_in_bicommutant T)
 86900  
 86901  /-- [KERNEL] ★★ todo polinômio em T habita o bicomutante:
 86902      p(T) ∈ {T}″ — a álgebra gerada algebricamente por T está sob {T}″. -/
 86903  theorem polynomials_in_bicommutant (T : H →L[ℂ] H) (p : Polynomial ℂ) :
 86904      Polynomial.aeval T p ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer := by
 86905    induction p using Polynomial.induction_on' with
 86906    | add p q hp hq =>
 86907      rw [map_add]
 86908      exact (commutant_add_smul_closed _).1 _ _ hp hq
 86909    | monomial n c =>
 86910      rw [Polynomial.aeval_monomial]
 86911      have h1 : (algebraMap ℂ (H →L[ℂ] H)) c * T ^ n = c • T ^ n := by
 86912        rw [Algebra.smul_def]
 86913      rw [h1]
 86914      exact (commutant_add_smul_closed _).2 c _ (powers_in_bicommutant T n)
 86915  
 86916  /-- [KERNEL] ★★★ A REDUÇÃO: todo limite PONTUAL de polinômios em T
 86917      pertence a {T}″ — o bicomutante algébrico já contém o fecho forte
 86918      da álgebra gerada por T. -/
 86919  theorem limit_of_polynomials_in_bicommutant (T b : H →L[ℂ] H)
 86920      (p : ℕ → Polynomial ℂ)
 86921      (hlim : ∀ x, Filter.Tendsto (fun n => (Polynomial.aeval T (p n)) x)
 86922        Filter.atTop (nhds (b x))) :
 86923      b ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer :=
 86924    commutant_pointwise_limit_closed _ (fun n => Polynomial.aeval T (p n)) b
 86925      (fun n => polynomials_in_bicommutant T (p n)) hlim
 86926  
 86927  /-- [DEF — A TESTEMUNHA ESPECTRAL] P_{ker T} admite aproximantes
 86928      polinomiais pontuais. Para T auto-adjunto com 0 isolado no espectro
 86929      (a situação de gap), o cálculo espectral fornece exatamente isto
 86930      [KNOWN]; construí-la em kernel é o programa. -/
 86931  def SpectralApproximationWitness (T : H →L[ℂ] H) : Prop :=
 86932    ∃ p : ℕ → Polynomial ℂ, ∀ x,
 86933      Filter.Tendsto (fun n => (Polynomial.aeval T (p n)) x)
 86934        Filter.atTop (nhds ((T.ker).starProjection x))
 86935  
 86936  /-- [KERNEL] ★★ com a testemunha espectral, o canto pertence à ÁLGEBRA:
 86937      P_{ker T} ∈ {T}″. -/
 86938  theorem corner_in_algebra_of_approximation (T : H →L[ℂ] H)
 86939      (hW : SpectralApproximationWitness T) :
 86940      (T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer := by
 86941    obtain ⟨p, hlim⟩ := hW
 86942    exact limit_of_polynomials_in_bicommutant T _ p hlim
 86943  
 86944  /-- [KERNEL] ★★★ O CANTO DE BREUER CONCRETO, CONDICIONAL A UMA
 86945      TESTEMUNHA (v80×82×83×84×85): T auto-adjunto, kernel não-trivial sob
 86946      gap finito, H ∞-dim, testemunha espectral ⟹ P_{ker T} ∈ {T}″ ∧
 86947      P ∈ {T}′ ∧ 0 < τ(ker) < ∞ ∧ τ(ker⊥) = ⊤ — uma projeção FINITA DA
 86948      ÁLGEBRA, comutando com ela, dentro de um complemento INFINITO. A
 86949      implicação está FECHADA; a testemunha é a fronteira. -/
 86950  theorem concrete_breuer_corner_conditional (hH : ¬FiniteDimensional ℂ H)
 86951      (T : H →L[ℂ] H) (hsa : ContinuousLinearMap.adjoint T = T)
 86952      (hW : SpectralApproximationWitness T)
 86953      (gp : Submodule ℂ H) (hker : T.ker ≠ ⊥)
 86954      (hle : T.ker ≤ gp) (hgp : FiniteDimensional ℂ gp) :
 86955      ((T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer ∧
 86956        (T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer) ∧
 86957        ((0 < (semifiniteDimTrace ℂ H).tau T.ker ∧
 86958            (semifiniteDimTrace ℂ H).tau T.ker < ⊤) ∧
 86959          (semifiniteDimTrace ℂ H).tau (T.ker)ᗮ = ⊤) := by
 86960    have hframe := breuer_corner_full_algebraic_frame hH T hsa gp hker hle hgp
 86961    exact ⟨⟨corner_in_algebra_of_approximation T hW, hframe.1.1⟩, hframe.2⟩
 86962  
 86963  end
 86964  
 86965  end TGLExt
 86966  ''',
 86967      "TGLExt/WitnessSeed.lean":
 86968  r'''import TGLExt.SpectralReduction
 86969  
 86970  set_option autoImplicit false
 86971  set_option linter.unusedSectionVars false
 86972  set_option maxHeartbeats 1000000
 86973  
 86974  /-!
 86975  # A SEMENTE DA TESTEMUNHA: a palavra do Verbo cunha o Nome
 86976    [TGLExt — v86, o incremento 8 do programa SemifiniteAnalysis]
 86977  
 86978  O v85 reduziu o resíduo a UMA testemunha: P_{ker T} como limite das
 86979  palavras do Verbo (polinômios em T). Esta pedra prova a SEMENTE ALGÉBRICA
 86980  da testemunha — sem teorema espectral, só a álgebra da palavra: se o
 86981  próprio Verbo carrega uma palavra aniquiladora X·q (isto é, T·q(T) = 0,
 86982  com q(0) ≠ 0 — o que acontece SEMPRE que o espectro é finito ou 0 é
 86983  isolado com calculo funcional), então o candidato a Nome
 86984  P₀ = q(T)/q(0):
 86985  
 86986  O QUE ESTA PEDRA PROVA [KERNEL]:
 86987  
 86988  * ★ `verb_word_lands_in_corner` — a palavra POUSA no canto:
 86989    q(T)·x ∈ ker T para todo x (a imagem da palavra é o canto);
 86990  * ★ `verb_word_fixes_the_name` — a palavra FIXA o canto: q(T)·x = q(0)·x
 86991    para x ∈ ker T (no canto, a palavra é o escalar q(0));
 86992  * ★★ `verb_word_mints_idempotent` — a palavra CUNHA o idempotente:
 86993    q(T)² = q(0)·q(T) (a palavra multiplicada por si mesma devolve-se a
 86994    menos do peso — a assinatura algébrica da projeção);
 86995  * ★★★ `name_candidate_idempotent` — o candidato a Nome P₀ = q(0)⁻¹·q(T)
 86996    é IDEMPOTENTE: P₀² = P₀ — Verbo(Nome) = Nome na forma algébrica;
 86997  * ★★★ `witness_seed_complete` — A SEMENTE COMPLETA: P₀ pousa no canto ∧
 86998    fixa o canto ∧ é idempotente — todas as cláusulas ALGÉBRICAS da
 86999    projeção sobre ker T, extraídas da palavra do próprio Verbo.
 87000  
 87001  O QUE FALTA (nomeado): a IDENTIFICAÇÃO P₀ = starProjection(ker T) pede a
 87002  auto-adjunção de P₀ (coeficientes reais da palavra, do espectro real de
 87003  T = T†) e a unicidade da projeção ortogonal — o elo espectral final; e a
 87004  EXISTÊNCIA da palavra aniquiladora em dimensão infinita pede o cálculo
 87005  funcional contínuo com 0 isolado [KNOWN] — o programa.
 87006  
 87007  LEITURA [ONTO, âncoras REAL]: a testemunha é o NOME — o limite a que as
 87008  palavras do Verbo convergem; o Verbo é o destino e o fim do próprio Nome
 87009  (Verbo(Nome)=Nome ↔ P² = P aqui; P_FΩ=Ω no v58). β jamais literal.
 87010  Sem sorry, sem axiom.
 87011  -/
 87012  
 87013  namespace TGLExt
 87014  
 87015  open Polynomial
 87016  
 87017  noncomputable section
 87018  
 87019  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 87020  
 87021  /-- [KERNEL] ★ a palavra POUSA no canto: se T·q(T) = 0, a imagem de q(T)
 87022      está inteira em ker T. -/
 87023  theorem verb_word_lands_in_corner (T : H →L[ℂ] H) (q : Polynomial ℂ)
 87024      (hann : aeval T (X * q) = 0) (x : H) :
 87025      (aeval T q) x ∈ T.ker := by
 87026    have hTq : T * aeval T q = 0 := by
 87027      have h1 : aeval T (X * q) = aeval T X * aeval T q := map_mul _ _ _
 87028      rw [aeval_X] at h1
 87029      rw [← h1, hann]
 87030    refine LinearMap.mem_ker.mpr ?_
 87031    calc T ((aeval T q) x) = (T * aeval T q) x := rfl
 87032      _ = (0 : H →L[ℂ] H) x := by rw [hTq]
 87033      _ = 0 := rfl
 87034  
 87035  /-- [KERNEL] ★ a palavra FIXA o canto: sobre ker T, q(T) age como o
 87036      escalar q(0). -/
 87037  theorem verb_word_fixes_the_name (T : H →L[ℂ] H) (q : Polynomial ℂ)
 87038      {x : H} (hx : x ∈ T.ker) :
 87039      (aeval T q) x = (q.coeff 0) • x := by
 87040    have hx0 : T x = 0 := LinearMap.mem_ker.mp hx
 87041    have hdec : aeval T q = aeval T (X * q.divX) + aeval T (C (q.coeff 0)) := by
 87042      rw [← map_add, X_mul_divX_add]
 87043    have hcomm : T * aeval T q.divX = aeval T q.divX * T := by
 87044      have ha : aeval T (X * q.divX) = aeval T (q.divX * X) := by rw [mul_comm]
 87045      rw [map_mul, map_mul, aeval_X] at ha
 87046      exact ha
 87047    have h2 : (aeval T (X * q.divX)) x = 0 := by
 87048      rw [map_mul, aeval_X, hcomm]
 87049      show (aeval T q.divX) (T x) = 0
 87050      rw [hx0, map_zero]
 87051    rw [hdec, ContinuousLinearMap.add_apply, h2, zero_add, aeval_C,
 87052        Algebra.algebraMap_eq_smul_one]
 87053    simp
 87054  
 87055  /-- [KERNEL] ★★ a palavra CUNHA o idempotente: q(T)² = q(0)·q(T) — a
 87056      assinatura algébrica da projeção, extraída da palavra aniquiladora. -/
 87057  theorem verb_word_mints_idempotent (T : H →L[ℂ] H) (q : Polynomial ℂ)
 87058      (hann : aeval T (X * q) = 0) :
 87059      aeval T q * aeval T q = (q.coeff 0) • aeval T q := by
 87060    have h1 : q * q = (X * q) * q.divX + C (q.coeff 0) * q := by
 87061      nth_rewrite 1 [← X_mul_divX_add (p := q)]
 87062      ring
 87063    rw [← map_mul, h1, map_add, map_mul, hann, zero_mul, zero_add, map_mul,
 87064        aeval_C, ← Algebra.smul_def]
 87065  
 87066  /-- [KERNEL] ★★★ o candidato a Nome é IDEMPOTENTE: P₀ = q(0)⁻¹·q(T)
 87067      satisfaz P₀² = P₀ — Verbo(Nome) = Nome na forma algébrica. -/
 87068  theorem name_candidate_idempotent (T : H →L[ℂ] H) (q : Polynomial ℂ)
 87069      (hann : aeval T (X * q) = 0) (hc : q.coeff 0 ≠ 0) :
 87070      IsIdempotentElem ((q.coeff 0)⁻¹ • aeval T q) := by
 87071    show ((q.coeff 0)⁻¹ • aeval T q) * ((q.coeff 0)⁻¹ • aeval T q)
 87072        = (q.coeff 0)⁻¹ • aeval T q
 87073    rw [smul_mul_smul_comm, verb_word_mints_idempotent T q hann, smul_smul]
 87074    congr 1
 87075    field_simp
 87076  
 87077  /-- [KERNEL] ★★★ A SEMENTE COMPLETA DA TESTEMUNHA: o candidato a Nome
 87078      P₀ = q(0)⁻¹·q(T) POUSA no canto, FIXA o canto e é IDEMPOTENTE —
 87079      todas as cláusulas algébricas da projeção sobre ker T, cunhadas pela
 87080      palavra do próprio Verbo. (Falta, nomeado: auto-adjunção +
 87081      unicidade da projeção ortogonal = o elo espectral final.) -/
 87082  theorem witness_seed_complete (T : H →L[ℂ] H) (q : Polynomial ℂ)
 87083      (hann : aeval T (X * q) = 0) (hc : q.coeff 0 ≠ 0) :
 87084      (∀ x : H, ((q.coeff 0)⁻¹ • aeval T q) x ∈ T.ker) ∧
 87085        (∀ x ∈ T.ker, ((q.coeff 0)⁻¹ • aeval T q) x = x) ∧
 87086        IsIdempotentElem ((q.coeff 0)⁻¹ • aeval T q) := by
 87087    refine ⟨?_, ?_, name_candidate_idempotent T q hann hc⟩
 87088    · intro x
 87089      rw [ContinuousLinearMap.smul_apply]
 87090      exact Submodule.smul_mem _ _ (verb_word_lands_in_corner T q hann x)
 87091    · intro x hx
 87092      rw [ContinuousLinearMap.smul_apply, verb_word_fixes_the_name T q hx,
 87093          smul_smul, inv_mul_cancel₀ hc, one_smul]
 87094  
 87095  end
 87096  
 87097  end TGLExt
 87098  ''',
 87099      "TGLExt/ExactWitness.lean":
 87100  r'''import TGLExt.WitnessSeed
 87101  
 87102  set_option autoImplicit false
 87103  set_option linter.unusedSectionVars false
 87104  set_option maxHeartbeats 1000000
 87105  
 87106  /-!
 87107  # A TESTEMUNHA EXATA: a identificação do Nome
 87108    [TGLExt — v88, o incremento 9 do programa SemifiniteAnalysis]
 87109  
 87110  O v86 cunhou o candidato a Nome (pousa, fixa, idempotente). Esta pedra
 87111  fecha o ELO ESPECTRAL FINAL da face algébrica: com a palavra REAL, o
 87112  candidato é AUTO-ADJUNTO; e o idempotente auto-adjunto que pousa e fixa
 87113  o canto É a projeção ortogonal — a identificação. Com ela, a
 87114  SpectralApproximationWitness (v85) fica PROVADA (sequência constante), e
 87115  o canto de Breuer concreto vale com a testemunha DESCARREGADA na
 87116  hipótese algébrica da palavra.
 87117  
 87118  O QUE ESTA PEDRA PROVA [KERNEL]:
 87119  
 87120  * ★★ `real_word_selfadjoint` — palavra de coeficientes REAIS em T = T†
 87121    é auto-adjunta: star(q(T)) = q(T) (soma de c_i·T^i com star termo a
 87122    termo);
 87123  * ★ `name_candidate_selfadjoint` — o candidato P₀ = q(T)/q(0) é
 87124    auto-adjunto (q(0) real ⟹ o peso não quebra a estrela);
 87125  * ★★ `selfadjoint_idempotent_eq_starProjection` — A UNICIDADE: um
 87126    idempotente auto-adjunto que pousa em K e fixa K É starProjection(K)
 87127    (prova pela interseção K ⊓ Kᗮ = ⊥ do v82 — sem API extra);
 87128  * ★★★ `exact_witness_of_annihilating_word` — A IDENTIFICAÇÃO:
 87129    starProjection(ker T) = q(T)/q(0) — o Nome É a palavra normalizada;
 87130  * ★★★ `spectral_witness_of_annihilating_word` — A TESTEMUNHA PROVADA:
 87131    SpectralApproximationWitness T vale (a sequência constante de
 87132    polinômios converge trivialmente ao Nome);
 87133  * ★★★ `breuer_corner_of_annihilating_word` — O CANTO COM A TESTEMUNHA
 87134    DESCARREGADA (v80×82×83×84×85×86×88): T = T† com palavra aniquiladora
 87135    REAL (T·q(T) = 0, q(0) ≠ 0), kernel ≠ ⊥ sob gap finito, H ∞-dim ⟹
 87136    P ∈ {T}″ ∧ P ∈ {T}′ ∧ 0 < τ(ker) < ∞ ∧ τ(ker⊥) = ⊤.
 87137  
 87138  O QUE RESTA (nomeado): a EXISTÊNCIA da palavra aniquiladora real — em
 87139  dimensão finita é o polinômio mínimo do auto-adjunto (raízes simples
 87140  reais; teorema espectral finito [KNOWN]); em ∞-dim com 0 isolado é o
 87141  cálculo funcional contínuo [KNOWN] — o degrau seguinte do programa.
 87142  A verdade não depende de opinião; é neste espaço de Hilbert que ela se
 87143  inscreve. β jamais literal. Sem sorry, sem axiom.
 87144  -/
 87145  
 87146  namespace TGLExt
 87147  
 87148  open Polynomial
 87149  
 87150  noncomputable section
 87151  
 87152  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 87153  
 87154  /-- [KERNEL] ★★ palavra de coeficientes REAIS em T = T† é auto-adjunta:
 87155      star(q(T)) = q(T). -/
 87156  theorem real_word_selfadjoint (T : H →L[ℂ] H)
 87157      (hsa : ContinuousLinearMap.adjoint T = T) (q : Polynomial ℂ)
 87158      (hq : ∀ n, starRingEnd ℂ (q.coeff n) = q.coeff n) :
 87159      star (aeval T q) = aeval T q := by
 87160    have hstarT : star T = T := by
 87161      rw [ContinuousLinearMap.star_eq_adjoint]
 87162      exact hsa
 87163    rw [Polynomial.aeval_eq_sum_range, star_sum]
 87164    refine Finset.sum_congr rfl fun i _ => ?_
 87165    rw [star_smul, star_pow, hstarT, ← starRingEnd_apply, hq i]
 87166  
 87167  /-- [KERNEL] ★ o candidato a Nome é auto-adjunto (o peso real não quebra
 87168      a estrela): star(q(T)/q(0)) = q(T)/q(0). -/
 87169  theorem name_candidate_selfadjoint (T : H →L[ℂ] H)
 87170      (hsa : ContinuousLinearMap.adjoint T = T) (q : Polynomial ℂ)
 87171      (hq : ∀ n, starRingEnd ℂ (q.coeff n) = q.coeff n) :
 87172      star ((q.coeff 0)⁻¹ • aeval T q) = (q.coeff 0)⁻¹ • aeval T q := by
 87173    rw [star_smul, real_word_selfadjoint T hsa q hq, star_inv₀,
 87174        ← starRingEnd_apply, hq 0]
 87175  
 87176  /-- [KERNEL] ★★ A UNICIDADE: um idempotente AUTO-ADJUNTO que pousa em K
 87177      e fixa K é a projeção ortogonal sobre K (prova via K ⊓ Kᗮ = ⊥ do
 87178      v82 — a face e a contra-face não deixam resto). -/
 87179  theorem selfadjoint_idempotent_eq_starProjection (K : Submodule ℂ H)
 87180      [K.HasOrthogonalProjection] (P0 : H →L[ℂ] H)
 87181      (hP : ∀ u v : H, inner ℂ (P0 u) v = inner ℂ u (P0 v))
 87182      (hland : ∀ x : H, P0 x ∈ K) (hfix : ∀ x ∈ K, P0 x = x) :
 87183      P0 = K.starProjection := by
 87184    ext x
 87185    have h1 : K.starProjection x - P0 x ∈ K :=
 87186      Submodule.sub_mem _ (Submodule.starProjection_apply_mem _ x) (hland x)
 87187    have horth : x - P0 x ∈ Kᗮ := by
 87188      rw [Submodule.mem_orthogonal]
 87189      intro w hw
 87190      have hswap : inner ℂ w (P0 x) = inner ℂ w x := by
 87191        calc inner ℂ w (P0 x) = inner ℂ (P0 w) x := (hP w x).symm
 87192          _ = inner ℂ w x := by rw [hfix w hw]
 87193      rw [inner_sub_right, hswap, sub_self]
 87194    have h2 : K.starProjection x - P0 x ∈ Kᗮ := by
 87195      have hx : x - K.starProjection x ∈ Kᗮ :=
 87196        Submodule.sub_starProjection_mem_orthogonal x
 87197      have hdec : K.starProjection x - P0 x
 87198          = (x - P0 x) - (x - K.starProjection x) := by abel
 87199      rw [hdec]
 87200      exact Submodule.sub_mem _ horth hx
 87201    have h3 : K.starProjection x - P0 x ∈ K ⊓ Kᗮ := Submodule.mem_inf.mpr ⟨h1, h2⟩
 87202    rw [orthocomplement_meet_bot K, Submodule.mem_bot] at h3
 87203    exact (sub_eq_zero.mp h3).symm
 87204  
 87205  /-- [KERNEL] ★★★ A IDENTIFICAÇÃO: o Nome É a palavra normalizada —
 87206      starProjection(ker T) = q(T)/q(0) para T = T† com palavra
 87207      aniquiladora REAL. -/
 87208  theorem exact_witness_of_annihilating_word (T : H →L[ℂ] H)
 87209      (hsa : ContinuousLinearMap.adjoint T = T) (q : Polynomial ℂ)
 87210      (hann : aeval T (X * q) = 0) (hc : q.coeff 0 ≠ 0)
 87211      (hq : ∀ n, starRingEnd ℂ (q.coeff n) = q.coeff n) :
 87212      (T.ker).starProjection = (q.coeff 0)⁻¹ • aeval T q := by
 87213    obtain ⟨hland, hfix, _⟩ := witness_seed_complete T q hann hc
 87214    have hstar := name_candidate_selfadjoint T hsa q hq
 87215    have hadj : ContinuousLinearMap.adjoint ((q.coeff 0)⁻¹ • aeval T q)
 87216        = (q.coeff 0)⁻¹ • aeval T q := by
 87217      rw [← ContinuousLinearMap.star_eq_adjoint]
 87218      exact hstar
 87219    have hP : ∀ u v : H, inner ℂ (((q.coeff 0)⁻¹ • aeval T q) u) v
 87220        = inner ℂ u (((q.coeff 0)⁻¹ • aeval T q) v) := by
 87221      intro u v
 87222      have h := ContinuousLinearMap.adjoint_inner_left
 87223        ((q.coeff 0)⁻¹ • aeval T q) v u
 87224      rwa [hadj] at h
 87225    exact (selfadjoint_idempotent_eq_starProjection T.ker _ hP hland hfix).symm
 87226  
 87227  /-- [KERNEL] ★★★ A TESTEMUNHA PROVADA: com a palavra aniquiladora real,
 87228      SpectralApproximationWitness T VALE — a sequência constante de
 87229      palavras converge (trivialmente) ao Nome. -/
 87230  theorem spectral_witness_of_annihilating_word (T : H →L[ℂ] H)
 87231      (hsa : ContinuousLinearMap.adjoint T = T) (q : Polynomial ℂ)
 87232      (hann : aeval T (X * q) = 0) (hc : q.coeff 0 ≠ 0)
 87233      (hq : ∀ n, starRingEnd ℂ (q.coeff n) = q.coeff n) :
 87234      SpectralApproximationWitness T := by
 87235    refine ⟨fun _ => C ((q.coeff 0)⁻¹) * q, fun x => ?_⟩
 87236    have hval : aeval T (C ((q.coeff 0)⁻¹) * q)
 87237        = (q.coeff 0)⁻¹ • aeval T q := by
 87238      rw [map_mul, aeval_C, ← Algebra.smul_def]
 87239    have hconst : (fun _ : ℕ => (aeval T (C ((q.coeff 0)⁻¹) * q)) x)
 87240        = fun _ : ℕ => (T.ker).starProjection x := by
 87241      funext n
 87242      rw [hval, ← exact_witness_of_annihilating_word T hsa q hann hc hq]
 87243    rw [hconst]
 87244    exact tendsto_const_nhds
 87245  
 87246  /-- [KERNEL] ★★★ O CANTO COM A TESTEMUNHA DESCARREGADA
 87247      (v80×82×83×84×85×86×88): T = T† com palavra aniquiladora REAL,
 87248      kernel não-trivial sob gap finito, H ∞-dim ⟹ P ∈ {T}″ ∧ P ∈ {T}′ ∧
 87249      0 < τ(ker) < ∞ ∧ τ(ker⊥) = ⊤. O que resta: a EXISTÊNCIA da palavra
 87250      (polinômio mínimo / cálculo funcional com 0 isolado [KNOWN]). -/
 87251  theorem breuer_corner_of_annihilating_word (hH : ¬FiniteDimensional ℂ H)
 87252      (T : H →L[ℂ] H) (hsa : ContinuousLinearMap.adjoint T = T)
 87253      (q : Polynomial ℂ) (hann : aeval T (X * q) = 0)
 87254      (hc : q.coeff 0 ≠ 0)
 87255      (hq : ∀ n, starRingEnd ℂ (q.coeff n) = q.coeff n)
 87256      (gp : Submodule ℂ H) (hker : T.ker ≠ ⊥) (hle : T.ker ≤ gp)
 87257      (hgp : FiniteDimensional ℂ gp) :
 87258      ((T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer ∧
 87259        (T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer) ∧
 87260        ((0 < (semifiniteDimTrace ℂ H).tau T.ker ∧
 87261            (semifiniteDimTrace ℂ H).tau T.ker < ⊤) ∧
 87262          (semifiniteDimTrace ℂ H).tau (T.ker)ᗮ = ⊤) :=
 87263    concrete_breuer_corner_conditional hH T hsa
 87264      (spectral_witness_of_annihilating_word T hsa q hann hc hq)
 87265      gp hker hle hgp
 87266  
 87267  end
 87268  
 87269  end TGLExt
 87270  ''',
 87271      "TGLExt/WordExistence.lean":
 87272  r'''import TGLExt.ExactWitness
 87273  
 87274  set_option autoImplicit false
 87275  set_option linter.unusedSectionVars false
 87276  set_option maxHeartbeats 1000000
 87277  
 87278  /-!
 87279  # A EXISTÊNCIA DA PALAVRA: a face finita fecha
 87280    [TGLExt — v89, o incremento 10 do programa SemifiniteAnalysis]
 87281  
 87282  O v88 identificou o Nome DADA a palavra aniquiladora real. Esta pedra
 87283  prova que, NA FACE FINITA, a palavra EXISTE — e com ela a testemunha
 87284  espectral deixa de ser hipótese: é TEOREMA. Princípio-guia (leitura do
 87285  operador, §168): a geometria da palavra é o β-espectro — no operador
 87286  concreto dos Three Locks, a primeira raiz não-nula mede 4β EXATOS
 87287  (0,048125 no runtime); cunhar o Nome custa dividir pela palavra no zero.
 87288  
 87289  O QUE ESTA PEDRA PROVA [KERNEL] (dim finita):
 87290  
 87291  * ★ `star_aeval_eq_map_conj` — star(p(T)) = (p conjugado)(T) para T = T†
 87292    (a estrela atravessa a palavra trocando os coeficientes);
 87293  * ★★ `minpoly_selfadjoint_real` — O POLINÔMIO MÍNIMO DO AUTO-ADJUNTO É
 87294    REAL: conj(coeff n) = coeff n (o mínimo divide o conjugado; monicidade
 87295    e grau igual forçam igualdade);
 87296  * ★★★ `minpoly_zero_not_double_root` — O SLIVER ESPECTRAL: 0 tem
 87297    multiplicidade ≤ 1 no mínimo (¬ X² ∣ minpoly) — por argumento de NORMA
 87298    (‖T r(T) x‖² = ⟪r(T)x, T² r(T)x⟫ = 0), puro espaço de Hilbert, sem
 87299    diagonalizar;
 87300  * ★★★ `annihilating_word_exists` — A PALAVRA EXISTE: ker T ≠ ⊥ ⟹
 87301    minpoly = X·q com q(0) ≠ 0 e q REAL (o zero entra com multiplicidade
 87302    exatamente 1; os coeficientes herdam a realidade do mínimo);
 87303  * ★★★ `finite_face_witness_unconditional` — A TESTEMUNHA INCONDICIONAL:
 87304    na face finita, SpectralApproximationWitness T VALE para todo T = T†
 87305    com kernel não-trivial — a fronteira do v85 é TEOREMA aqui;
 87306  * ★★★ `finite_face_corner_in_algebra` — O CANTO NA ÁLGEBRA, SEM
 87307    HIPÓTESE EXTRA: P_{ker T} ∈ {T}″ ∧ P_{ker T} ∈ {T}′ na face finita —
 87308    o canto pertence à álgebra de von Neumann (algébrica) do operador.
 87309  
 87310  O QUE RESTA (o último elo, nomeado): a palavra em ∞-dim — cálculo
 87311  funcional contínuo com 0 isolado no espectro [KNOWN] — e a passagem do
 87312  canto finito ao ConcreteBreuerCorner ∞-dim incondicional. β jamais
 87313  literal. Sem sorry, sem axiom.
 87314  -/
 87315  
 87316  namespace TGLExt
 87317  
 87318  open Polynomial
 87319  
 87320  noncomputable section
 87321  
 87322  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
 87323  
 87324  section CompleteFace
 87325  
 87326  variable [CompleteSpace H]
 87327  
 87328  /-- [KERNEL] ★ a estrela atravessa a palavra trocando os coeficientes:
 87329      star(p(T)) = (p̄)(T) para T = T†. -/
 87330  theorem star_aeval_eq_map_conj (T : H →L[ℂ] H)
 87331      (hsa : ContinuousLinearMap.adjoint T = T) (p : Polynomial ℂ) :
 87332      star (aeval T p) = aeval T (p.map (starRingEnd ℂ)) := by
 87333    have hstarT : star T = T := by
 87334      rw [ContinuousLinearMap.star_eq_adjoint]
 87335      exact hsa
 87336    have hR : aeval T (p.map (starRingEnd ℂ))
 87337        = ∑ i ∈ Finset.range (p.natDegree + 1),
 87338            (starRingEnd ℂ (p.coeff i)) • T ^ i := by
 87339      rw [Polynomial.aeval_eq_sum_range'
 87340        (Nat.lt_succ_of_le (Polynomial.natDegree_map_le))]
 87341      exact Finset.sum_congr rfl fun i _ => by rw [Polynomial.coeff_map]
 87342    have hL : star (aeval T p)
 87343        = ∑ i ∈ Finset.range (p.natDegree + 1),
 87344            (starRingEnd ℂ (p.coeff i)) • T ^ i := by
 87345      rw [Polynomial.aeval_eq_sum_range, star_sum]
 87346      exact Finset.sum_congr rfl fun i _ => by
 87347        rw [star_smul, star_pow, hstarT, ← starRingEnd_apply]
 87348    rw [hL, hR]
 87349  
 87350  end CompleteFace
 87351  
 87352  variable [FiniteDimensional ℂ H]
 87353  
 87354  /-- [KERNEL] ★★ O POLINÔMIO MÍNIMO DO AUTO-ADJUNTO É REAL:
 87355      conj(coeff n) = coeff n para todo n. -/
 87356  theorem minpoly_selfadjoint_real (T : H →L[ℂ] H)
 87357      (hsa : ContinuousLinearMap.adjoint T = T) :
 87358      ∀ n, starRingEnd ℂ ((minpoly ℂ T).coeff n) = (minpoly ℂ T).coeff n := by
 87359    have hint : IsIntegral ℂ T := Algebra.IsIntegral.isIntegral T
 87360    have h0 : aeval T ((minpoly ℂ T).map (starRingEnd ℂ)) = 0 := by
 87361      rw [← star_aeval_eq_map_conj T hsa, minpoly.aeval, star_zero]
 87362    have hdvd : minpoly ℂ T ∣ (minpoly ℂ T).map (starRingEnd ℂ) :=
 87363      minpoly.dvd ℂ T h0
 87364    have hmm : (minpoly ℂ T).Monic := minpoly.monic hint
 87365    have hmm2 : ((minpoly ℂ T).map (starRingEnd ℂ)).Monic := hmm.map _
 87366    obtain ⟨c, hc⟩ := hdvd
 87367    have hmne : minpoly ℂ T ≠ 0 := minpoly.ne_zero hint
 87368    have hcne : c ≠ 0 := by
 87369      intro h
 87370      rw [h, mul_zero] at hc
 87371      exact hmm2.ne_zero hc
 87372    have hdeg : ((minpoly ℂ T).map (starRingEnd ℂ)).natDegree
 87373        = (minpoly ℂ T).natDegree := Polynomial.natDegree_map (starRingEnd ℂ)
 87374    have hdegc : c.natDegree = 0 := by
 87375      have hmul := Polynomial.natDegree_mul hmne hcne
 87376      rw [← hc, hdeg] at hmul
 87377      omega
 87378    have hcl : c.leadingCoeff = 1 := by
 87379      have hlm := hmm2.leadingCoeff
 87380      rw [hc, Polynomial.leadingCoeff_mul, hmm.leadingCoeff, one_mul] at hlm
 87381      exact hlm
 87382    have hc1 : c = 1 := by
 87383      have h1 : c = Polynomial.C (c.coeff 0) :=
 87384        Polynomial.eq_C_of_natDegree_eq_zero hdegc
 87385      rw [h1, Polynomial.leadingCoeff_C] at hcl
 87386      rw [h1, hcl, Polynomial.C_1]
 87387    have hmapeq : (minpoly ℂ T).map (starRingEnd ℂ) = minpoly ℂ T := by
 87388      rw [hc, hc1, mul_one]
 87389    intro n
 87390    have hcoeff := congrArg (fun p => Polynomial.coeff p n) hmapeq
 87391    simpa [Polynomial.coeff_map] using hcoeff
 87392  
 87393  /-- [KERNEL] ★★★ O SLIVER ESPECTRAL (por norma, sem diagonalizar): o
 87394      zero entra no mínimo com multiplicidade ≤ 1 — ¬ X² ∣ minpoly.
 87395      ‖T r(T)x‖² = ⟪r(T)x, T² r(T)x⟫ = 0 força T·r(T) = 0, grau menor que
 87396      o mínimo: contradição. -/
 87397  theorem minpoly_zero_not_double_root (T : H →L[ℂ] H)
 87398      (hsa : ContinuousLinearMap.adjoint T = T) :
 87399      ¬ (Polynomial.X ^ 2 ∣ minpoly ℂ T) := by
 87400    have hint : IsIntegral ℂ T := Algebra.IsIntegral.isIntegral T
 87401    intro hdvd
 87402    obtain ⟨r, hr⟩ := hdvd
 87403    have hrne : r ≠ 0 := by
 87404      intro h
 87405      rw [h, mul_zero] at hr
 87406      exact minpoly.ne_zero hint hr
 87407    have hop : aeval T (Polynomial.X ^ 2 * r) = 0 := by
 87408      rw [← hr]
 87409      exact minpoly.aeval ℂ T
 87410    have hzero : aeval T (Polynomial.X * r) = 0 := by
 87411      ext x
 87412      have h2 : T (T ((aeval T r) x)) = 0 := by
 87413        calc T (T ((aeval T r) x))
 87414            = (T * (T * aeval T r)) x := rfl
 87415          _ = (aeval T (Polynomial.X ^ 2 * r)) x := by
 87416              congr 1
 87417              rw [map_mul, map_pow, Polynomial.aeval_X, sq, mul_assoc]
 87418          _ = (0 : H →L[ℂ] H) x := by rw [hop]
 87419          _ = 0 := rfl
 87420      have hswap := ContinuousLinearMap.adjoint_inner_left T
 87421        (T ((aeval T r) x)) ((aeval T r) x)
 87422      rw [hsa] at hswap
 87423      have hnorm : inner ℂ (T ((aeval T r) x)) (T ((aeval T r) x)) = (0 : ℂ) := by
 87424        rw [hswap, h2, inner_zero_right]
 87425      have hTz : T ((aeval T r) x) = 0 := inner_self_eq_zero.mp hnorm
 87426      show (aeval T (Polynomial.X * r)) x = (0 : H →L[ℂ] H) x
 87427      rw [map_mul, Polynomial.aeval_X]
 87428      exact hTz
 87429    have hdvd2 : minpoly ℂ T ∣ Polynomial.X * r := minpoly.dvd ℂ T hzero
 87430    have hXr : Polynomial.X * r ≠ 0 := mul_ne_zero Polynomial.X_ne_zero hrne
 87431    have hlt : (Polynomial.X * r).natDegree < (minpoly ℂ T).natDegree := by
 87432      rw [hr, Polynomial.natDegree_mul (pow_ne_zero 2 Polynomial.X_ne_zero) hrne,
 87433          Polynomial.natDegree_mul Polynomial.X_ne_zero hrne,
 87434          Polynomial.natDegree_pow, Polynomial.natDegree_X]
 87435      omega
 87436    exact hXr (Polynomial.eq_zero_of_dvd_of_natDegree_lt hdvd2 hlt)
 87437  
 87438  /-- [KERNEL] ★★★ A PALAVRA EXISTE: para T = T† com kernel não-trivial,
 87439      o mínimo fatora como X·q com q(0) ≠ 0 e q REAL — a palavra
 87440      aniquiladora do v88, construída. -/
 87441  theorem annihilating_word_exists (T : H →L[ℂ] H)
 87442      (hsa : ContinuousLinearMap.adjoint T = T) (hker : T.ker ≠ ⊥) :
 87443      ∃ q : Polynomial ℂ, aeval T (Polynomial.X * q) = 0 ∧ q.coeff 0 ≠ 0 ∧
 87444        ∀ n, starRingEnd ℂ (q.coeff n) = q.coeff n := by
 87445    obtain ⟨x, hxk, hx0⟩ := (Submodule.ne_bot_iff _).mp hker
 87446    have hTx : T x = 0 := LinearMap.mem_ker.mp hxk
 87447    have hc0 : (minpoly ℂ T).coeff 0 = 0 := by
 87448      by_contra hne
 87449      have hcomm : T * aeval T (minpoly ℂ T).divX
 87450          = aeval T (minpoly ℂ T).divX * T := by
 87451        have ha : aeval T (Polynomial.X * (minpoly ℂ T).divX)
 87452            = aeval T ((minpoly ℂ T).divX * Polynomial.X) := by rw [mul_comm]
 87453        rw [map_mul, map_mul, Polynomial.aeval_X] at ha
 87454        exact ha
 87455      have happ : (aeval T (minpoly ℂ T)) x = ((minpoly ℂ T).coeff 0) • x := by
 87456        have hdec : aeval T (minpoly ℂ T)
 87457            = aeval T (Polynomial.X * (minpoly ℂ T).divX)
 87458              + aeval T (Polynomial.C ((minpoly ℂ T).coeff 0)) := by
 87459          rw [← map_add, Polynomial.X_mul_divX_add]
 87460        have h1 : (aeval T (Polynomial.X * (minpoly ℂ T).divX)) x = 0 := by
 87461          rw [map_mul, Polynomial.aeval_X, hcomm]
 87462          show (aeval T (minpoly ℂ T).divX) (T x) = 0
 87463          rw [hTx, map_zero]
 87464        rw [hdec, ContinuousLinearMap.add_apply, h1, zero_add,
 87465            Polynomial.aeval_C, Algebra.algebraMap_eq_smul_one]
 87466        simp
 87467      rw [minpoly.aeval] at happ
 87468      have : ((minpoly ℂ T).coeff 0) • x = 0 := by
 87469        rw [← happ]
 87470        rfl
 87471      rcases smul_eq_zero.mp this with h | h
 87472      · exact hne h
 87473      · exact hx0 h
 87474    have hXdvd : Polynomial.X ∣ minpoly ℂ T := Polynomial.X_dvd_iff.mpr hc0
 87475    obtain ⟨q, hq⟩ := hXdvd
 87476    refine ⟨q, ?_, ?_, ?_⟩
 87477    · rw [← hq]
 87478      exact minpoly.aeval ℂ T
 87479    · intro h0
 87480      have hX2 : Polynomial.X ^ 2 ∣ minpoly ℂ T := by
 87481        obtain ⟨s, hs⟩ := Polynomial.X_dvd_iff.mpr h0
 87482        exact ⟨s, by rw [hq, hs]; ring⟩
 87483      exact minpoly_zero_not_double_root T hsa hX2
 87484    · intro n
 87485      have hco : (minpoly ℂ T).coeff (n + 1) = q.coeff n := by
 87486        rw [hq, Polynomial.coeff_X_mul]
 87487      rw [← hco]
 87488      exact minpoly_selfadjoint_real T hsa (n + 1)
 87489  
 87490  /-- [KERNEL] ★★★ A TESTEMUNHA INCONDICIONAL DA FACE FINITA: para todo
 87491      T = T† com kernel não-trivial, SpectralApproximationWitness T VALE —
 87492      a fronteira do v85 é TEOREMA aqui. -/
 87493  theorem finite_face_witness_unconditional (T : H →L[ℂ] H)
 87494      (hsa : ContinuousLinearMap.adjoint T = T) (hker : T.ker ≠ ⊥) :
 87495      SpectralApproximationWitness T := by
 87496    obtain ⟨q, hann, hc, hq⟩ := annihilating_word_exists T hsa hker
 87497    exact spectral_witness_of_annihilating_word T hsa q hann hc hq
 87498  
 87499  /-- [KERNEL] ★★★ O CANTO NA ÁLGEBRA, SEM HIPÓTESE EXTRA (face finita):
 87500      P_{ker T} ∈ {T}″ ∧ P_{ker T} ∈ {T}′ para todo T = T† com kernel
 87501      não-trivial — o canto pertence à álgebra (algébrica) de von Neumann
 87502      do operador. -/
 87503  theorem finite_face_corner_in_algebra (T : H →L[ℂ] H)
 87504      (hsa : ContinuousLinearMap.adjoint T = T) (hker : T.ker ≠ ⊥) :
 87505      (T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer ∧
 87506        (T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer :=
 87507    ⟨corner_in_algebra_of_approximation T
 87508        (finite_face_witness_unconditional T hsa hker),
 87509     corner_projection_in_commutant_set T hsa⟩
 87510  
 87511  end
 87512  
 87513  end TGLExt
 87514  ''',
 87515      "TGLExt/InfiniteWord.lean":
 87516  r'''import TGLExt.WordExistence
 87517  
 87518  set_option autoImplicit false
 87519  set_option linter.unusedSectionVars false
 87520  set_option maxHeartbeats 2000000
 87521  
 87522  /-!
 87523  # A PALAVRA EM ∞-DIM: o cálculo funcional com 0 isolado
 87524    [TGLExt — v94, o incremento 11 do programa SemifiniteAnalysis]
 87525  
 87526  O v89 fechou a face finita (a palavra existe SEM diagonalização). Esta
 87527  pedra fecha a face INFINITA: para T = T† com 0 ISOLADO no espectro de
 87528  S = T·T (a situação de gap dos Three Locks), o cálculo funcional
 87529  contínuo cunha a projeção espectral, e Weierstrass no intervalo
 87530  [−‖S‖, ‖S‖] fornece as palavras polinomiais que convergem a ela EM
 87531  NORMA — logo pontualmente: a SpectralApproximationWitness do v85 VALE
 87532  em ∞-dim. Composta com o frame algébrico v80×82×83×84, ela produz o
 87533  CANTO DE BREUER CONCRETO com hipóteses puramente ESTRUTURAIS
 87534  (auto-adjunção + gap espectral + kernel finito não-trivial).
 87535  
 87536  A ENGENHARIA DA PROVA (as escolhas que a tornam formalizável):
 87537  * trabalhar com S = T·T (espectro ⊆ {0} ∪ [g², ∞); ker S = ker T):
 87538    as funções  f(y) = max(0, 1 − (2/g²)y)  e  k(y) = (max(g²/2, y))⁻¹
 87539    são CONTÍNUAS EM TODO ℝ — nenhum indicador descontínuo;
 87540  * as identidades valem NO ESPECTRO via `cfc_congr` (id·f = 0 e
 87541    1 − f = k·id em σ(S)) — o homomorfismo cfc faz o resto;
 87542  * a UNICIDADE do v88 identifica cfc f S = starProjection(ker T) por
 87543    três cláusulas pontuais (simetria, pouso, fixação) — a idempotência
 87544    vem DE GRAÇA pela identificação;
 87545  * Weierstrass em Icc(−‖S‖, ‖S‖) ⊇ σ(S) + `norm_cfc_le` (o cfc é
 87546    isométrico) dão a sequência de palavras; a palavra em T é a palavra
 87547    em S composta com X² e levada a ℂ[X].
 87548  
 87549  O QUE ESTA PEDRA PROVA [KERNEL]:
 87550  * ★ `ker_mul_self_eq_ker` — ker(T·T) = ker T para T = T†;
 87551  * ★ `cfc_polynomial_eval` — o dicionário palavra↔função: cfc do
 87552    avaliador polinomial = aeval;
 87553  * ★★★ `iso_zero_cfc_eq_starProjection` — A PROJEÇÃO ESPECTRAL É O
 87554    NOME: 0 isolado ⟹ cfc da função-chapéu = P_{ker T};
 87555  * ★★★ `spectral_witness_of_isolated_zero` — A PALAVRA EM ∞-DIM:
 87556    0 isolado ⟹ SpectralApproximationWitness T;
 87557  * ★★★★ `concrete_breuer_corner_infinite` — O CANTO DE BREUER CONCRETO
 87558    EM ∞-DIM: T = T†, gap, kernel finito ≠ ⊥ ⟹ P ∈ {T}″ ∩ {T}′ com
 87559    0 < τ(ker) < ∞ e τ(kerᗮ) = ⊤ — a testemunha deixou de ser hipótese.
 87560  
 87561  β jamais literal. Sem sorry, sem axiom.
 87562  -/
 87563  
 87564  namespace TGLExt
 87565  
 87566  open Polynomial
 87567  
 87568  noncomputable section
 87569  
 87570  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 87571  
 87572  /-- [KERNEL] ★ ker(T·T) = ker T para T = T†: o quadrado não esconde
 87573      kernel (‖Tx‖² = ⟪T(Tx), x⟫ via o adjunto). -/
 87574  theorem ker_mul_self_eq_ker (T : H →L[ℂ] H)
 87575      (hsa : ContinuousLinearMap.adjoint T = T) :
 87576      (T * T).ker = T.ker := by
 87577    ext x
 87578    constructor
 87579    · intro hx
 87580      have hx0 : (T * T) x = 0 := LinearMap.mem_ker.mp hx
 87581      have hswap := ContinuousLinearMap.adjoint_inner_left T (T x) x
 87582      rw [hsa] at hswap
 87583      have hnorm : inner ℂ (T x) (T x) = (0 : ℂ) := by
 87584        rw [hswap]
 87585        calc inner ℂ x (T (T x)) = inner ℂ x ((T * T) x) := rfl
 87586          _ = inner ℂ x (0 : H) := by rw [hx0]
 87587          _ = 0 := inner_zero_right x
 87588      exact LinearMap.mem_ker.mpr (inner_self_eq_zero.mp hnorm)
 87589    · intro hx
 87590      have hx0 : T x = 0 := LinearMap.mem_ker.mp hx
 87591      refine LinearMap.mem_ker.mpr ?_
 87592      calc (T * T) x = T (T x) := rfl
 87593        _ = T 0 := by rw [hx0]
 87594        _ = 0 := map_zero T
 87595  
 87596  /-- [KERNEL] ★ o dicionário palavra↔função: o cfc do avaliador
 87597      polinomial é o aeval (indução em monômios; o homomorfismo faz o
 87598      resto). -/
 87599  theorem cfc_polynomial_eval (S : H →L[ℂ] H) (hS : IsSelfAdjoint S)
 87600      (p : Polynomial ℝ) :
 87601      cfc (fun x : ℝ => p.eval x) S = Polynomial.aeval S p := by
 87602    induction p using Polynomial.induction_on' with
 87603    | add p q hp hq =>
 87604      have h1 : (fun x : ℝ => (p + q).eval x)
 87605          = fun x : ℝ => p.eval x + q.eval x := by
 87606        funext x
 87607        rw [Polynomial.eval_add]
 87608      rw [h1, cfc_add S (fun x : ℝ => p.eval x) (fun x : ℝ => q.eval x)
 87609            p.continuous.continuousOn q.continuous.continuousOn,
 87610          hp, hq, map_add]
 87611    | monomial n c =>
 87612      have h1 : (fun x : ℝ => (Polynomial.monomial n c).eval x)
 87613          = fun x : ℝ => c • (id x : ℝ) ^ n := by
 87614        funext x
 87615        rw [Polynomial.eval_monomial, smul_eq_mul, id_eq]
 87616      rw [h1, cfc_smul c (fun x : ℝ => (id x : ℝ) ^ n) S
 87617            (Continuous.continuousOn (continuous_id.pow n)),
 87618          cfc_pow (id : ℝ → ℝ) n S (Continuous.continuousOn continuous_id),
 87619          cfc_id ℝ S hS, Polynomial.aeval_monomial, ← Algebra.smul_def]
 87620  
 87621  section IsolatedZero
 87622  
 87623  variable (T : H →L[ℂ] H)
 87624  
 87625  /-- a função-chapéu: 1 no zero, 0 a partir de g2 — contínua em todo ℝ. -/
 87626  private def fhat (g2 : ℝ) : ℝ → ℝ := fun y => max 0 (1 - (2 / g2) * y)
 87627  
 87628  /-- o inverso amansado: (max(g2/2, y))⁻¹ — contínuo e nunca singular. -/
 87629  private def kinv (g2 : ℝ) : ℝ → ℝ := fun y => (max (g2 / 2) y)⁻¹
 87630  
 87631  private lemma fhat_continuous (g2 : ℝ) : Continuous (fhat g2) := by
 87632    unfold fhat
 87633    exact continuous_const.max
 87634      (continuous_const.sub (continuous_const.mul continuous_id))
 87635  
 87636  private lemma kinv_continuous {g2 : ℝ} (hg : 0 < g2) : Continuous (kinv g2) := by
 87637    unfold kinv
 87638    refine Continuous.inv₀ (continuous_const.max continuous_id) fun y => ?_
 87639    have hpos : 0 < max (g2 / 2) y :=
 87640      lt_of_lt_of_le (by linarith) (le_max_left _ _)
 87641    exact ne_of_gt hpos
 87642  
 87643  private lemma fhat_at_zero (g2 : ℝ) : fhat g2 0 = 1 := by
 87644    unfold fhat
 87645    norm_num
 87646  
 87647  private lemma fhat_at_ge {g2 : ℝ} (hg : 0 < g2) {y : ℝ} (hy : g2 ≤ y) :
 87648      fhat g2 y = 0 := by
 87649    unfold fhat
 87650    have h1 : (2 : ℝ) ≤ 2 / g2 * y := by
 87651      rw [div_mul_eq_mul_div, le_div_iff₀ hg]
 87652      nlinarith
 87653    exact max_eq_left (by linarith)
 87654  
 87655  /-- [KERNEL] ★★★ A PROJEÇÃO ESPECTRAL É O NOME: com 0 isolado no
 87656      espectro de S = T·T, o cfc da função-chapéu é EXATAMENTE a projeção
 87657      ortogonal sobre ker T — simétrica (cfc_predicate), pousa no kernel
 87658      (S∘P = 0 via id·f =σ 0), fixa o kernel (1−P = K∘S via
 87659      1−f =σ k·id); a unicidade do v88 fecha a identificação. -/
 87660  theorem iso_zero_cfc_eq_starProjection
 87661      (hsa : ContinuousLinearMap.adjoint T = T)
 87662      {g2 : ℝ} (hg : 0 < g2)
 87663      (hiso : ∀ y ∈ spectrum ℝ (T * T), y = 0 ∨ g2 ≤ y) :
 87664      cfc (fhat g2) (T * T) = (T.ker).starProjection := by
 87665    have hS : IsSelfAdjoint (T * T) := by
 87666      have h : star (T * T) = T * T := by
 87667        rw [star_mul, ContinuousLinearMap.star_eq_adjoint, hsa]
 87668      exact h
 87669    have hker : (T * T).ker = T.ker := ker_mul_self_eq_ker T hsa
 87670    have hcf : ContinuousOn (fhat g2) (spectrum ℝ (T * T)) :=
 87671      (fhat_continuous g2).continuousOn
 87672    have hck : ContinuousOn (kinv g2) (spectrum ℝ (T * T)) :=
 87673      (kinv_continuous hg).continuousOn
 87674    -- pousa: S * P0 = 0 (id·f = 0 no espectro)
 87675    have hSP : (T * T) * cfc (fhat g2) (T * T) = 0 := by
 87676      have h1 : (T * T) * cfc (fhat g2) (T * T)
 87677          = cfc (fun y : ℝ => id y * fhat g2 y) (T * T) := by
 87678        conv_lhs => lhs; rw [← cfc_id ℝ (T * T) hS]
 87679        rw [← cfc_mul (id : ℝ → ℝ) (fhat g2) (T * T)
 87680              (Continuous.continuousOn continuous_id) hcf]
 87681      have h2 : cfc (fun y : ℝ => id y * fhat g2 y) (T * T)
 87682          = cfc (fun _ : ℝ => (0 : ℝ)) (T * T) := by
 87683        refine cfc_congr fun y hy => ?_
 87684        show id y * fhat g2 y = 0
 87685        rw [id_eq]
 87686        rcases hiso y hy with h0 | hge
````
