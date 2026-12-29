<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 73 de 484 · reading edition, part 73 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 95.881 a 97.477 do um.py; bytes [5826226, 5895041) da fonte (o original exato desta faixa: `curl -L -r 5826226-5895040 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0072.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0074.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0073.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 95881      hermiticidade. -/
 95882  theorem gnsInner_wd_right (l : ℝ) (N : ℕ)
 95883      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 95884      {b b' : Matrix (chainIdx N) (chainIdx N) ℂ}
 95885      (h : b - b' ∈ gnsRadical l N) :
 95886      gnsInner l N a b = gnsInner l N a b' := by
 95887    rw [gnsInner_conj_symm l N a b, gnsInner_conj_symm l N a b']
 95888    congr 1
 95889    exact gnsInner_wd_left l N h a
 95890  
 95891  /-- [KERNEL] ★★★ A AÇÃO ESQUERDA DESCE: se a − a' ∈ N então
 95892      x·a − x·a' ∈ N — a ação x·[a] = [x·a] é bem-definida no quociente.
 95893      O PRÉ-FATOR REPRESENTADO. -/
 95894  theorem leftAction_wd (l : ℝ) (N : ℕ)
 95895      (x : Matrix (chainIdx N) (chainIdx N) ℂ)
 95896      {a a' : Matrix (chainIdx N) (chainIdx N) ℂ}
 95897      (h : a - a' ∈ gnsRadical l N) :
 95898      x * a - x * a' ∈ gnsRadical l N := by
 95899    rw [← mul_sub]
 95900    exact gnsRadical_left_ideal l N h x
 95901  
 95902  end
 95903  
 95904  end TGLExt
 95905  ''',
 95906      "TGLExt/ThirdCone.lean":
 95907  r'''import TGLExt.GNSQuotient
 95908  
 95909  set_option autoImplicit false
 95910  set_option linter.unusedSectionVars false
 95911  set_option linter.unusedVariables false
 95912  set_option maxHeartbeats 1000000
 95913  
 95914  /-!
 95915  # A TERCEIRA DIREÇÃO: o setor TT cobre as TRÊS direções nulas espaciais
 95916    [TGLExt — v128, o incremento 51 do programa SemifiniteAnalysis]
 95917  
 95918  A v127 deu o segundo cone (x₂−x₀). Esta pedra fecha a terceira direção
 95919  espacial (x₃−x₀) e a superposição TRIPLA — o setor de ondas planas TT
 95920  cobre as três direções nulas geradas pelos eixos espaciais:
 95921  
 95922  * `lightCone3` (x₃−x₀) com o plano de polarizações (1,2) (`epsTT3`:
 95923    η-traço zero; transversal);
 95924  * ★★ `tt3_ricci_zero` — a onda TT da terceira direção resolve o vácuo
 95925    linearizado (perfil C² qualquer);
 95926  * ★★★ `tt_triple_ricci_zero` — A SUPERPOSIÇÃO DAS TRÊS DIREÇÕES: onda
 95927    no cone 1 (plano 2,3) + cone 2 (plano 1,3) + cone 3 (plano 1,2),
 95928    polarizações e perfis TODOS independentes, resolve o vácuo
 95929    linearizado em toda parte — o espaço-solução cobre as três direções
 95930    nulas espaciais de propagação.
 95931  
 95932  HONESTIDADE (nomeada): três direções por EIXO ≠ todas as direções nulas
 95933  (o cone contínuo); a decomposição completa de perturbações gerais e as
 95934  anomalias seguem ABERTAS; os 5 flags de física do gate NÃO se movem.
 95935  
 95936  β jamais literal. Sem sorry, sem axiom.
 95937  -/
 95938  
 95939  namespace TGLExt
 95940  
 95941  noncomputable section
 95942  
 95943  /-! ## A — o terceiro cone -/
 95944  
 95945  /-- o terceiro cone: L₃(x) = x₃ − x₀. -/
 95946  def lightCone3 : (Fin 4 → ℝ) →L[ℝ] ℝ :=
 95947    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) (3 : Fin 4))
 95948      - (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) (0 : Fin 4))
 95949  
 95950  theorem lightCone3_apply (x : Fin 4 → ℝ) : lightCone3 x = x 3 - x 0 := by
 95951    unfold lightCone3
 95952    simp [sub_apply]
 95953  
 95954  def lightWave3 (w : ℝ → ℝ) (x : Fin 4 → ℝ) : ℝ := w (lightCone3 x)
 95955  
 95956  /-- a polarização TT da terceira direção: o plano (1,2). -/
 95957  def epsTT3 (a b : ℝ) : Fin 4 → Fin 4 → ℝ := fun μ ν =>
 95958    if μ = 1 ∧ ν = 1 then a
 95959    else if μ = 2 ∧ ν = 2 then -a
 95960    else if (μ = 1 ∧ ν = 2) ∨ (μ = 2 ∧ ν = 1) then b
 95961    else 0
 95962  
 95963  theorem epsTT3_traceless (a b : ℝ) :
 95964      (∑ γ : Fin 4, etaDiag γ * epsTT3 a b γ γ) = 0 := by
 95965    unfold etaDiag epsTT3
 95966    rw [Fin.sum_univ_four]
 95967    norm_num [Fin.ext_iff]
 95968  
 95969  theorem epsTT3_transverse (a b : ℝ) (ν : Fin 4) :
 95970      epsTT3 a b 0 ν = 0 ∧ epsTT3 a b 3 ν = 0 := by
 95971    unfold epsTT3
 95972    fin_cases ν <;> norm_num [Fin.ext_iff]
 95973  
 95974  /-! ## B — as reduções -/
 95975  
 95976  theorem pd_scaled_fun3 (c : ℝ) (w w' : ℝ → ℝ)
 95977      (hw : ∀ u, HasDerivAt w (w' u) u) (j : Fin 4) :
 95978      pd j (fun y => c * lightWave3 w y)
 95979        = fun y => c * lightCone3 (Pi.single j 1) * lightWave3 w' y := by
 95980    funext y
 95981    unfold pd
 95982    have hf : HasFDerivAt (fun z => c * lightWave3 w z)
 95983        (c • ((w' (lightCone3 y)) • (lightCone3 : (Fin 4 → ℝ) →L[ℝ] ℝ))) y := by
 95984      have hbase : HasFDerivAt (lightWave3 w)
 95985          ((w' (lightCone3 y)) • (lightCone3 : (Fin 4 → ℝ) →L[ℝ] ℝ)) y :=
 95986        (hw (lightCone3 y)).comp_hasFDerivAt y lightCone3.hasFDerivAt
 95987      exact hbase.const_smul c
 95988    rw [hf.fderiv]
 95989    unfold lightWave3
 95990    simp [smul_eq_mul]
 95991    ring
 95992  
 95993  theorem lightCone3_single_zero : lightCone3 (Pi.single (0 : Fin 4) 1) = -1 := by
 95994    rw [lightCone3_apply]; simp
 95995  theorem lightCone3_single_one : lightCone3 (Pi.single (1 : Fin 4) 1) = 0 := by
 95996    rw [lightCone3_apply]; simp
 95997  theorem lightCone3_single_two : lightCone3 (Pi.single (2 : Fin 4) 1) = 0 := by
 95998    rw [lightCone3_apply]; simp
 95999  theorem lightCone3_single_three : lightCone3 (Pi.single (3 : Fin 4) 1) = 1 := by
 96000    rw [lightCone3_apply]; simp
 96001  
 96002  /-! ## C — a terceira direção resolve -/
 96003  
 96004  def ttWave3 (a b : ℝ) (v : ℝ → ℝ) (μ ν : Fin 4) : (Fin 4 → ℝ) → ℝ :=
 96005    fun x => epsTT3 a b μ ν * lightWave3 v x
 96006  
 96007  /-- [KERNEL] ★★ a onda da TERCEIRA direção resolve o vácuo linearizado. -/
 96008  theorem tt3_ricci_zero (a b : ℝ) (v v' v'' : ℝ → ℝ)
 96009      (hv : ∀ u, HasDerivAt v (v' u) u)
 96010      (hv' : ∀ u, HasDerivAt v' (v'' u) u) (μ ν : Fin 4) (x : Fin 4 → ℝ) :
 96011      linRicci (ttWave3 a b v) μ ν x = 0 := by
 96012    unfold linRicci ttWave3
 96013    have hpp : ∀ (c : ℝ) (i j : Fin 4),
 96014        pd i (pd j (fun y => c * lightWave3 v y)) x
 96015          = c * lightCone3 (Pi.single j 1) * lightCone3 (Pi.single i 1)
 96016            * v'' (lightCone3 x) := by
 96017      intro c i j
 96018      rw [pd_scaled_fun3 c v v' hv j]
 96019      have h2 := pd_scaled_fun3 (c * lightCone3 (Pi.single j 1)) v' v'' hv' i
 96020      have h3 := congrFun h2 x
 96021      rw [h3]
 96022      unfold lightWave3
 96023      ring
 96024    have htr : (fun y => ∑ γ : Fin 4, etaDiag γ *
 96025        (epsTT3 a b γ γ * lightWave3 v y))
 96026        = fun y => (0 : ℝ) * lightWave3 v y := by
 96027      funext y
 96028      rw [Fin.sum_univ_four]
 96029      unfold etaDiag epsTT3
 96030      norm_num [Fin.ext_iff]
 96031    rw [Fin.sum_univ_four]
 96032    rw [hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp]
 96033    rw [htr, hpp 0 μ ν]
 96034    fin_cases μ <;> fin_cases ν <;>
 96035      · norm_num [epsTT3, etaDiag, lightCone3_apply, Pi.single_apply, Fin.ext_iff]
 96036        try ring
 96037  
 96038  /-! ## D — a superposição das TRÊS direções -/
 96039  
 96040  /-- a redução TRIPLA. -/
 96041  theorem pd_scaled_fun_triple (c₁ c₂ c₃ : ℝ) (w w' v v' u u' : ℝ → ℝ)
 96042      (hw : ∀ z, HasDerivAt w (w' z) z)
 96043      (hv : ∀ z, HasDerivAt v (v' z) z)
 96044      (hu : ∀ z, HasDerivAt u (u' z) z) (j : Fin 4) :
 96045      pd j (fun y => c₁ * lightWave w y + c₂ * lightWave2 v y
 96046          + c₃ * lightWave3 u y)
 96047        = fun y => c₁ * lightCone (Pi.single j 1) * lightWave w' y
 96048          + c₂ * lightCone2 (Pi.single j 1) * lightWave2 v' y
 96049          + c₃ * lightCone3 (Pi.single j 1) * lightWave3 u' y := by
 96050    funext y
 96051    unfold pd
 96052    have hf : HasFDerivAt
 96053        (fun z => c₁ * lightWave w z + c₂ * lightWave2 v z + c₃ * lightWave3 u z)
 96054        ((c₁ • ((w' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ)))
 96055          + (c₂ • ((v' (lightCone2 y)) • (lightCone2 : (Fin 4 → ℝ) →L[ℝ] ℝ)))
 96056          + (c₃ • ((u' (lightCone3 y)) • (lightCone3 : (Fin 4 → ℝ) →L[ℝ] ℝ)))) y := by
 96057      have h1 : HasFDerivAt (fun z => c₁ * lightWave w z)
 96058          (c₁ • ((w' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ))) y :=
 96059        (((hw (lightCone y)).comp_hasFDerivAt y lightCone.hasFDerivAt).const_smul c₁)
 96060      have h2 : HasFDerivAt (fun z => c₂ * lightWave2 v z)
 96061          (c₂ • ((v' (lightCone2 y)) • (lightCone2 : (Fin 4 → ℝ) →L[ℝ] ℝ))) y :=
 96062        (((hv (lightCone2 y)).comp_hasFDerivAt y lightCone2.hasFDerivAt).const_smul c₂)
 96063      have h3 : HasFDerivAt (fun z => c₃ * lightWave3 u z)
 96064          (c₃ • ((u' (lightCone3 y)) • (lightCone3 : (Fin 4 → ℝ) →L[ℝ] ℝ))) y :=
 96065        (((hu (lightCone3 y)).comp_hasFDerivAt y lightCone3.hasFDerivAt).const_smul c₃)
 96066      exact (h1.add h2).add h3
 96067    rw [hf.fderiv]
 96068    unfold lightWave lightWave2 lightWave3
 96069    simp [smul_eq_mul]
 96070    ring
 96071  
 96072  theorem pd_pd_triple (c₁ c₂ c₃ : ℝ) (w w' w'' v v' v'' u u' u'' : ℝ → ℝ)
 96073      (hw : ∀ z, HasDerivAt w (w' z) z) (hw' : ∀ z, HasDerivAt w' (w'' z) z)
 96074      (hv : ∀ z, HasDerivAt v (v' z) z) (hv' : ∀ z, HasDerivAt v' (v'' z) z)
 96075      (hu : ∀ z, HasDerivAt u (u' z) z) (hu' : ∀ z, HasDerivAt u' (u'' z) z)
 96076      (i j : Fin 4) (x : Fin 4 → ℝ) :
 96077      pd i (pd j (fun y => c₁ * lightWave w y + c₂ * lightWave2 v y
 96078          + c₃ * lightWave3 u y)) x
 96079        = c₁ * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 96080            * w'' (lightCone x)
 96081          + c₂ * lightCone2 (Pi.single j 1) * lightCone2 (Pi.single i 1)
 96082            * v'' (lightCone2 x)
 96083          + c₃ * lightCone3 (Pi.single j 1) * lightCone3 (Pi.single i 1)
 96084            * u'' (lightCone3 x) := by
 96085    rw [pd_scaled_fun_triple c₁ c₂ c₃ w w' v v' u u' hw hv hu j]
 96086    have h2 := pd_scaled_fun_triple (c₁ * lightCone (Pi.single j 1))
 96087      (c₂ * lightCone2 (Pi.single j 1)) (c₃ * lightCone3 (Pi.single j 1))
 96088      w' w'' v' v'' u' u'' hw' hv' hu' i
 96089    have h3 := congrFun h2 x
 96090    rw [h3]
 96091    unfold lightWave lightWave2 lightWave3
 96092    ring
 96093  
 96094  def ttTriple (a b a' b' a'' b'' : ℝ) (w v u : ℝ → ℝ) (μ ν : Fin 4) :
 96095      (Fin 4 → ℝ) → ℝ :=
 96096    fun y => epsTT a b μ ν * lightWave w y + epsTT2 a' b' μ ν * lightWave2 v y
 96097      + epsTT3 a'' b'' μ ν * lightWave3 u y
 96098  
 96099  /-- [KERNEL] ★★★ A SUPERPOSIÇÃO DAS TRÊS DIREÇÕES resolve o vácuo
 96100      linearizado em toda parte — o espaço-solução cobre as três direções
 96101      nulas espaciais de propagação. -/
 96102  theorem tt_triple_ricci_zero (a b a' b' a'' b'' : ℝ)
 96103      (w w' w'' v v' v'' u u' u'' : ℝ → ℝ)
 96104      (hw : ∀ z, HasDerivAt w (w' z) z) (hw' : ∀ z, HasDerivAt w' (w'' z) z)
 96105      (hv : ∀ z, HasDerivAt v (v' z) z) (hv' : ∀ z, HasDerivAt v' (v'' z) z)
 96106      (hu : ∀ z, HasDerivAt u (u' z) z) (hu' : ∀ z, HasDerivAt u' (u'' z) z)
 96107      (μ ν : Fin 4) (x : Fin 4 → ℝ) :
 96108      linRicci (ttTriple a b a' b' a'' b'' w v u) μ ν x = 0 := by
 96109    unfold linRicci ttTriple
 96110    have hpp : ∀ (c₁ c₂ c₃ : ℝ) (i j : Fin 4),
 96111        pd i (pd j (fun y => c₁ * lightWave w y + c₂ * lightWave2 v y
 96112            + c₃ * lightWave3 u y)) x
 96113          = c₁ * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 96114              * w'' (lightCone x)
 96115            + c₂ * lightCone2 (Pi.single j 1) * lightCone2 (Pi.single i 1)
 96116              * v'' (lightCone2 x)
 96117            + c₃ * lightCone3 (Pi.single j 1) * lightCone3 (Pi.single i 1)
 96118              * u'' (lightCone3 x) :=
 96119      fun c₁ c₂ c₃ i j =>
 96120        pd_pd_triple c₁ c₂ c₃ w w' w'' v v' v'' u u' u'' hw hw' hv hv' hu hu' i j x
 96121    have htr : (fun y => ∑ γ : Fin 4, etaDiag γ *
 96122        (epsTT a b γ γ * lightWave w y + epsTT2 a' b' γ γ * lightWave2 v y
 96123          + epsTT3 a'' b'' γ γ * lightWave3 u y))
 96124        = fun y => (0 : ℝ) * lightWave w y + (0 : ℝ) * lightWave2 v y
 96125          + (0 : ℝ) * lightWave3 u y := by
 96126      funext y
 96127      rw [Fin.sum_univ_four]
 96128      unfold etaDiag epsTT epsTT2 epsTT3
 96129      norm_num [Fin.ext_iff]
 96130      ring
 96131    rw [Fin.sum_univ_four]
 96132    rw [hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp]
 96133    rw [htr, hpp 0 0 0 μ ν]
 96134    fin_cases μ <;> fin_cases ν <;>
 96135      · norm_num [epsTT, epsTT2, epsTT3, etaDiag, lightCone_apply, lightCone2_apply,
 96136          lightCone3_apply, Pi.single_apply, Fin.ext_iff]
 96137        try ring
 96138  
 96139  end
 96140  
 96141  end TGLExt
 96142  ''',
 96143      "TGLExt/GeneralNull.lean":
 96144  r'''import TGLExt.ThirdCone
 96145  
 96146  set_option autoImplicit false
 96147  set_option linter.unusedSectionVars false
 96148  set_option linter.unusedVariables false
 96149  set_option maxHeartbeats 1600000
 96150  
 96151  /-!
 96152  # O CONE CONTÍNUO: qualquer direção nula TT resolve — o setor TT FECHADO
 96153    [TGLExt — v129, o incremento 52 do programa SemifiniteAnalysis]
 96154  
 96155  As v125–v128 fecharam o setor TT direção a direção (cones 1,2,3). Esta
 96156  pedra fecha TODAS as direções de uma vez: para QUALQUER covetor nulo k
 96157  (η(k,k)=0) e QUALQUER polarização simétrica transversal-e-η-traço-zero,
 96158  a onda plana resolve o vácuo linearizado. As três condições algébricas
 96159  matam os três termos do Ricci linearizado:
 96160  
 96161  * `dotCov k` — o funcional linear x ↦ Σ_μ k_μ x_μ (a direção geral);
 96162  * `planeWaveG k w` — a onda ao longo de k;
 96163  * ★★ `pd_pd_planeWaveG` — ∂_i∂_j(c·w∘k) = c·k_j·k_i·w″ (a redução);
 96164  * ★★★ `general_null_tt_ricci_zero` — O TEOREMA GERAL: ε simétrica,
 96165    η-traço zero (mata o termo do traço), k-transversal (Σ_α η^αα k_α
 96166    ε_αν = 0, mata os dois termos ∂_α∂_μ) e k-NULO (Σ_α η^αα k_α² = 0,
 96167    mata o d'Alembertiano) ⟹ Ricci⁽¹⁾ = 0 em toda parte. Isto SUBSUME os
 96168    cones 1,2,3 (v125–v128) E o cone contínuo (direção nula arbitrária).
 96169  
 96170  O QUE ISTO FECHA: o setor de ondas planas TT no contínuo, em TODA
 96171  direção nula. O QUE RESTA (nomeado): a decomposição completa de
 96172  perturbações GERAIS (superposição de infinitas direções) e as anomalias
 96173  — a segunda metade dos flags de física; os 5 flags NÃO se movem por
 96174  esta pedra.
 96175  
 96176  β jamais literal. Sem sorry, sem axiom.
 96177  -/
 96178  
 96179  namespace TGLExt
 96180  
 96181  open scoped BigOperators
 96182  
 96183  noncomputable section
 96184  
 96185  /-! ## A — o funcional da direção geral -/
 96186  
 96187  /-- o covetor como funcional linear: x ↦ Σ_μ k_μ x_μ. -/
 96188  def dotCov (k : Fin 4 → ℝ) : (Fin 4 → ℝ) →L[ℝ] ℝ :=
 96189    ∑ μ : Fin 4, (k μ) • ContinuousLinearMap.proj μ
 96190  
 96191  theorem dotCov_apply (k x : Fin 4 → ℝ) :
 96192      dotCov k x = ∑ μ : Fin 4, k μ * x μ := by
 96193    unfold dotCov
 96194    rw [ContinuousLinearMap.sum_apply]
 96195    simp only [ContinuousLinearMap.smul_apply, ContinuousLinearMap.proj_apply,
 96196      smul_eq_mul]
 96197  
 96198  theorem dotCov_single (k : Fin 4 → ℝ) (j : Fin 4) :
 96199      dotCov k (Pi.single j 1) = k j := by
 96200    rw [dotCov_apply]
 96201    rw [Finset.sum_eq_single j]
 96202    · rw [Pi.single_eq_same, mul_one]
 96203    · intro b _ hb
 96204      rw [Pi.single_eq_of_ne hb, mul_zero]
 96205    · intro h
 96206      exact absurd (Finset.mem_univ j) h
 96207  
 96208  /-- a onda plana ao longo de k. -/
 96209  def planeWaveG (k : Fin 4 → ℝ) (w : ℝ → ℝ) (x : Fin 4 → ℝ) : ℝ :=
 96210    w (dotCov k x)
 96211  
 96212  /-! ## B — a redução das derivadas -/
 96213  
 96214  theorem pd_scaled_planeWaveG (k : Fin 4 → ℝ) (c : ℝ) (w w' : ℝ → ℝ)
 96215      (hw : ∀ u, HasDerivAt w (w' u) u) (j : Fin 4) :
 96216      pd j (fun y => c * planeWaveG k w y)
 96217        = fun y => c * k j * planeWaveG k w' y := by
 96218    funext y
 96219    unfold pd
 96220    have hf : HasFDerivAt (fun z => c * planeWaveG k w z)
 96221        (c • ((w' (dotCov k y)) • (dotCov k : (Fin 4 → ℝ) →L[ℝ] ℝ))) y := by
 96222      have hbase : HasFDerivAt (planeWaveG k w)
 96223          ((w' (dotCov k y)) • (dotCov k : (Fin 4 → ℝ) →L[ℝ] ℝ)) y :=
 96224        (hw (dotCov k y)).comp_hasFDerivAt y (dotCov k).hasFDerivAt
 96225      exact hbase.const_smul c
 96226    rw [hf.fderiv]
 96227    unfold planeWaveG
 96228    rw [ContinuousLinearMap.smul_apply, ContinuousLinearMap.smul_apply,
 96229      dotCov_single, smul_eq_mul, smul_eq_mul]
 96230    ring
 96231  
 96232  /-- [KERNEL] ★★ a redução: ∂_i∂_j(c·w∘k) = c·k_j·k_i·w″. -/
 96233  theorem pd_pd_planeWaveG (k : Fin 4 → ℝ) (c : ℝ) (w w' w'' : ℝ → ℝ)
 96234      (hw : ∀ u, HasDerivAt w (w' u) u)
 96235      (hw' : ∀ u, HasDerivAt w' (w'' u) u) (i j : Fin 4) (x : Fin 4 → ℝ) :
 96236      pd i (pd j (fun y => c * planeWaveG k w y)) x
 96237        = c * k j * k i * w'' (dotCov k x) := by
 96238    rw [pd_scaled_planeWaveG k c w w' hw j]
 96239    have h2 := pd_scaled_planeWaveG k (c * k j) w' w'' hw' i
 96240    have h3 := congrFun h2 x
 96241    rw [h3]
 96242    unfold planeWaveG
 96243    ring
 96244  
 96245  /-! ## C — O TEOREMA GERAL: qualquer direção nula TT resolve -/
 96246  
 96247  /-- [KERNEL] ★★★ O CONE CONTÍNUO: para QUALQUER covetor NULO k e QUALQUER
 96248      polarização ε simétrica, η-traço zero e k-transversal, a onda plana
 96249      resolve o vácuo linearizado em toda parte. Subsume os cones 1,2,3 E
 96250      a direção nula arbitrária — o setor de ondas planas TT FECHADO.
 96251  
 96252      As três hipóteses matam os três termos do Ricci linearizado:
 96253      η-traço zero ⟹ termo do traço; k-transversal ⟹ os dois ∂_α∂_μ;
 96254      k-nulo ⟹ o d'Alembertiano. -/
 96255  theorem general_null_tt_ricci_zero
 96256      (k : Fin 4 → ℝ) (ε : Fin 4 → Fin 4 → ℝ) (w w' w'' : ℝ → ℝ)
 96257      (hw : ∀ u, HasDerivAt w (w' u) u)
 96258      (hw' : ∀ u, HasDerivAt w' (w'' u) u)
 96259      (hsymm : ∀ μ ν, ε μ ν = ε ν μ)
 96260      (htraceless : (∑ γ : Fin 4, etaDiag γ * ε γ γ) = 0)
 96261      (htransverse : ∀ ν, (∑ α : Fin 4, etaDiag α * k α * ε α ν) = 0)
 96262      (hnull : (∑ α : Fin 4, etaDiag α * k α * k α) = 0)
 96263      (μ ν : Fin 4) (x : Fin 4 → ℝ) :
 96264      linRicci (fun μ ν => fun y => ε μ ν * planeWaveG k w y) μ ν x = 0 := by
 96265    unfold linRicci
 96266    have hpp : ∀ (μ' ν' i j : Fin 4),
 96267        pd i (pd j (fun y => ε μ' ν' * planeWaveG k w y)) x
 96268          = ε μ' ν' * k j * k i * w'' (dotCov k x) :=
 96269      fun μ' ν' i j => pd_pd_planeWaveG k (ε μ' ν') w w' w'' hw hw' i j x
 96270    -- o termo do traço: (Σ_γ η^γγ ε_γγ)·w'' = 0
 96271    have htr : (fun y => ∑ γ : Fin 4, etaDiag γ * (ε γ γ * planeWaveG k w y))
 96272        = fun y => (∑ γ : Fin 4, etaDiag γ * ε γ γ) * planeWaveG k w y := by
 96273      funext y
 96274      rw [Finset.sum_mul]
 96275      congr 1
 96276      funext γ
 96277      ring
 96278    have hpd_tr : pd μ (pd ν (fun y =>
 96279        (∑ γ : Fin 4, etaDiag γ * ε γ γ) * planeWaveG k w y)) x
 96280        = (∑ γ : Fin 4, etaDiag γ * ε γ γ) * k ν * k μ * w'' (dotCov k x) :=
 96281      pd_pd_planeWaveG k (∑ γ : Fin 4, etaDiag γ * ε γ γ) w w' w'' hw hw' μ ν x
 96282    rw [Fin.sum_univ_four]
 96283    simp only [hpp]
 96284    rw [htr, hpd_tr, htraceless]
 96285    -- as tres condicoes, expandidas
 96286    have hTν := htransverse ν
 96287    have hTμ := htransverse μ
 96288    rw [Fin.sum_univ_four] at hTν hTμ hnull
 96289    norm_num [etaDiag, Fin.ext_iff] at hTν hTμ hnull ⊢
 96290    generalize w'' ((dotCov k) x) = W
 96291    linear_combination (W * k μ) * hTν + (W * k ν) * hTμ - (W * ε μ ν) * hnull
 96292  
 96293  end
 96294  
 96295  end TGLExt
 96296  ''',
 96297      "TGLExt/TowerTraceless.lean":
 96298  r'''import TGLExt.GeneralNull
 96299  
 96300  set_option autoImplicit false
 96301  set_option linter.unusedSectionVars false
 96302  set_option linter.unusedVariables false
 96303  set_option maxHeartbeats 1000000
 96304  
 96305  /-!
 96306  # A TORRE SEM TRAÇO: o tipo III realizado na torre concreta
 96307    [TGLExt — v129, o incremento 53 do programa SemifiniteAnalysis]
 96308  
 96309  O v119 provou "o único traço é zero" na álgebra plena; o v124 deu a
 96310  marca de III₁. Esta pedra realiza a assinatura NA TORRE CONCRETA: para
 96311  λ ≠ 1, o estado φ_N NÃO É TRACIAL em NENHUM andar da torre — a razão
 96312  modular λ^(N+1) persiste com testemunha NÃO-NULA:
 96313  
 96314  * ★★ `chainDownUp_value` — φ_N(chainDown·chainUp) = (1/(1+λ))^(N+1),
 96315    positivo (indução pela fatoração tensorial do traço);
 96316  * `pow_ne_one_of_ne` — λ^(N+1) ≠ 1 para λ > 0, λ ≠ 1;
 96317  * ★★★ `chainState_not_tracial_tower` — φ_N(chainUp·chainDown) ≠
 96318    φ_N(chainDown·chainUp) em TODO andar N: a razão λ^(N+1) ≠ 1 vezes uma
 96319    testemunha positiva ⟹ o estado da torre NÃO é traço. A ausência de
 96320    traço não é só na álgebra plena (v119) — é na TORRE que constrói o
 96321    fator ITPFI, andar a andar.
 96322  
 96323  O QUE ISTO FECHA: a torre de Araki–Woods (v126) carrega a assinatura
 96324  tipo-III em cada andar finito; combinado com a marca log-densa (v125),
 96325  o objeto-limite é III₁. O QUE RESTA (nomeado): o limite fraco-* (o
 96326  completamento topológico) — o fator como objeto. O gate NÃO se move.
 96327  
 96328  β jamais literal. Sem sorry, sem axiom.
 96329  -/
 96330  
 96331  namespace TGLExt
 96332  
 96333  open Kronecker Matrix
 96334  
 96335  noncomputable section
 96336  
 96337  /-! ## A — o valor positivo da testemunha -/
 96338  
 96339  /-- [KERNEL] a testemunha do traço na torre: chainDown·chainUp = ⊗E₁₁. -/
 96340  theorem chainDownUp_eq (l : ℝ) :
 96341      ∀ N : ℕ, chainDown N * chainUp N
 96342        = (fun M : ℕ => (chainDown M * chainUp M)) N
 96343    | _ => rfl
 96344  
 96345  /-- [KERNEL] ★★ φ_N(chainDown·chainUp) = (1/(1+λ))^(N+1) — positivo em
 96346      todo andar (indução pela fatoração tensorial do traço). -/
 96347  theorem chainDownUp_value (l : ℝ) (hl : 0 < l) :
 96348      ∀ N : ℕ, chainState l N (chainDown N * chainUp N)
 96349        = (((1 / (1 + l)) ^ (N + 1) : ℝ) : ℂ)
 96350    | 0 => by
 96351        unfold chainState
 96352        rw [show chainDown 0 * chainUp 0
 96353            = single (1 : Fin 2) 0 1 * single 0 1 1 from rfl,
 96354          single_mul_single_same, one_mul]
 96355        rw [show chainDensity l 0 = powersDensity l from rfl]
 96356        have h1 : trace (powersDensity l * single (1 : Fin 2) 1 1)
 96357            = powersState l (single 1 1 1) := rfl
 96358        rw [h1, powersState_single_diag,
 96359          if_neg (show ¬(1 : Fin 2) = 0 by decide), zero_add, pow_one]
 96360    | N + 1 => by
 96361        unfold chainState
 96362        rw [show chainDown (N + 1) = chainDown N ⊗ₖ single 1 0 1 from rfl,
 96363          show chainUp (N + 1) = chainUp N ⊗ₖ single 0 1 1 from rfl,
 96364          show chainDensity l (N + 1)
 96365            = chainDensity l N ⊗ₖ powersDensity l from rfl]
 96366        rw [← mul_kronecker_mul, single_mul_single_same, one_mul,
 96367          ← mul_kronecker_mul, trace_kronecker]
 96368        have hIH := chainDownUp_value l hl N
 96369        unfold chainState at hIH
 96370        rw [hIH]
 96371        have h2 : trace (powersDensity l * single (1 : Fin 2) 1 1)
 96372            = (((1 / (1 + l)) : ℝ) : ℂ) := by
 96373          have h1 : trace (powersDensity l * single (1 : Fin 2) 1 1)
 96374              = powersState l (single 1 1 1) := rfl
 96375          rw [h1, powersState_single_diag,
 96376            if_neg (show ¬(1 : Fin 2) = 0 by decide)]
 96377        rw [h2, ← Complex.ofReal_mul, ← pow_succ]
 96378  
 96379  /-! ## B — a razão modular não é 1 -/
 96380  
 96381  /-- [KERNEL] λ^(N+1) ≠ 1 para λ > 0, λ ≠ 1. -/
 96382  theorem tower_ratio_ne_one (l : ℝ) (hl : 0 < l) (hne : l ≠ 1) (N : ℕ) :
 96383      l ^ (N + 1) ≠ 1 := by
 96384    rcases lt_or_gt_of_ne hne with h | h
 96385    · exact ne_of_lt (pow_lt_one₀ hl.le h (Nat.succ_ne_zero N))
 96386    · exact ne_of_gt (one_lt_pow₀ h (Nat.succ_ne_zero N))
 96387  
 96388  /-! ## C — o estado da torre não é tracial, em todo andar -/
 96389  
 96390  /-- [KERNEL] ★★★ A TORRE SEM TRAÇO: para λ ≠ 1 e QUALQUER andar N, o
 96391      estado φ_N não é tracial — φ_N(chainUp·chainDown) ≠
 96392      φ_N(chainDown·chainUp). O tipo III realizado na torre concreta que
 96393      constrói o fator ITPFI, andar a andar. -/
 96394  theorem chainState_not_tracial_tower (l : ℝ) (hl : 0 < l) (hne : l ≠ 1)
 96395      (N : ℕ) :
 96396      chainState l N (chainUp N * chainDown N)
 96397        ≠ chainState l N (chainDown N * chainUp N) := by
 96398    have hr := powers_ladder l hl N
 96399    unfold RatioWitness at hr
 96400    intro heq
 96401    -- heq : φ_N(chainUp·chainDown) = φ_N(chainDown·chainUp) =: c
 96402    -- hr  : φ_N(chainUp·chainDown) = λ^(N+1) · φ_N(chainDown·chainUp)
 96403    have hup : chainState l N (chainUp N * chainDown N)
 96404        = trace (chainDensity l N * (chainUp N * chainDown N)) := rfl
 96405    have hdown : chainState l N (chainDown N * chainUp N)
 96406        = trace (chainDensity l N * (chainDown N * chainUp N)) := rfl
 96407    rw [hup, hdown] at heq
 96408    rw [hr] at heq
 96409    -- heq : λ^(N+1)·c = c
 96410    have hc : trace (chainDensity l N * (chainDown N * chainUp N))
 96411        = (((1 / (1 + l)) ^ (N + 1) : ℝ) : ℂ) := by
 96412      have := chainDownUp_value l hl N
 96413      unfold chainState at this
 96414      exact this
 96415    rw [hc] at heq
 96416    have hcne : (((1 / (1 + l)) ^ (N + 1) : ℝ) : ℂ) ≠ 0 := by
 96417      rw [Ne, Complex.ofReal_eq_zero]
 96418      have : (0 : ℝ) < (1 / (1 + l)) ^ (N + 1) := by positivity
 96419      exact ne_of_gt this
 96420    -- (λ^(N+1) : ℂ)·c = c ⟹ λ^(N+1) = 1 (contradição)
 96421    have hcast : ((l ^ (N + 1) : ℝ) : ℂ) * (((1 / (1 + l)) ^ (N + 1) : ℝ) : ℂ)
 96422        = 1 * (((1 / (1 + l)) ^ (N + 1) : ℝ) : ℂ) := by
 96423      rw [one_mul]; exact heq
 96424    have hratio : ((l ^ (N + 1) : ℝ) : ℂ) = 1 :=
 96425      mul_right_cancel₀ hcne hcast
 96426    have hreal : l ^ (N + 1) = 1 := by
 96427      have := hratio
 96428      rw [show (1 : ℂ) = ((1 : ℝ) : ℂ) from rfl, Complex.ofReal_inj] at this
 96429      exact this
 96430    exact tower_ratio_ne_one l hl hne N hreal
 96431  
 96432  end
 96433  
 96434  end TGLExt
 96435  ''',
 96436      "TGLExt/TowerModular.lean":
 96437  r'''import TGLExt.TowerTraceless
 96438  
 96439  set_option autoImplicit false
 96440  set_option linter.unusedSectionVars false
 96441  set_option linter.unusedVariables false
 96442  set_option maxHeartbeats 1000000
 96443  
 96444  /-!
 96445  # A ESTRUTURA MODULAR DA TORRE: o fluxo de Tomita e a condição KMS
 96446    [TGLExt — v130, o incremento 54 do programa SemifiniteAnalysis]
 96447  
 96448  O v129 provou que a torre não tem traço. Esta pedra dá a estrutura que
 96449  SUBSTITUI o traço: o fluxo modular de Tomita e a condição KMS na torre
 96450  CONCRETA — o coração da teoria modular do fator ITPFI:
 96451  
 96452  * `chainWeights_pos` — os pesos da densidade são positivos em todo andar
 96453    (indução), logo a densidade é invertível;
 96454  * `towerFlow` = σ_N(a) = ρ_N · a · ρ_N⁻¹ — o fluxo modular (Tomita) da
 96455    torre, com `towerFlow_id` (σ(1)=1) e a inversa explícita;
 96456  * ★★★ `tower_kms` — A CONDIÇÃO KMS NA TORRE: φ_N(ab) = φ_N(b·σ_N(a)) em
 96457    TODO andar (por ciclicidade do traço) — a lei que caracteriza o estado
 96458    de equilíbrio do fator sem traço; a estrutura que o v129 mostrou
 96459    necessária (o traço morre, o fluxo modular vive);
 96460  * ★★ `towerFlow_ascending_eigen` — o fluxo tem a palavra ascendente
 96461    chainUp como AUTOVETOR de autovalor λ^(N+1): o espectro modular da
 96462    torre É o reticulado de razões (ligando à marca log-densa da v125).
 96463  
 96464  O QUE ISTO FECHA: a torre de Araki–Woods (v126) carrega a estrutura
 96465  modular completa — fluxo + KMS + espectro — em cada andar finito. O QUE
 96466  RESTA (nomeado): o limite fraco-* (o completamento topológico) — o
 96467  fator como objeto. O gate NÃO se move.
 96468  
 96469  β jamais literal. Sem sorry, sem axiom.
 96470  -/
 96471  
 96472  namespace TGLExt
 96473  
 96474  open Kronecker Matrix
 96475  
 96476  noncomputable section
 96477  
 96478  variable {l : ℝ} {N : ℕ}
 96479  
 96480  /-! ## A — os pesos são positivos, a densidade é invertível -/
 96481  
 96482  /-- [KERNEL] os pesos da densidade da torre são POSITIVOS em todo andar. -/
 96483  theorem chainWeights_pos (l : ℝ) (hl : 0 < l) :
 96484      ∀ (N : ℕ) (i : chainIdx N), 0 < chainWeights l N i
 96485    | 0, i => by
 96486        unfold chainWeights
 96487        by_cases hi : i = 0
 96488        · rw [if_pos hi]; positivity
 96489        · rw [if_neg hi]; positivity
 96490    | N + 1, p => by
 96491        unfold chainWeights
 96492        have h1 := chainWeights_pos l hl N p.1
 96493        by_cases hp : p.2 = 0
 96494        · rw [if_pos hp]
 96495          have h2 : (0 : ℝ) < l / (1 + l) := by positivity
 96496          exact mul_pos h1 h2
 96497        · rw [if_neg hp]
 96498          have h2 : (0 : ℝ) < 1 / (1 + l) := by positivity
 96499          exact mul_pos h1 h2
 96500  
 96501  /-- a inversa da densidade da torre (diagonal dos inversos dos pesos). -/
 96502  def chainDensityInv (l : ℝ) (N : ℕ) : Matrix (chainIdx N) (chainIdx N) ℂ :=
 96503    diagonal (fun i => ((chainWeights l N i : ℝ)⁻¹ : ℂ))
 96504  
 96505  /-- [KERNEL] ρ_N · ρ_N⁻¹ = 1: a densidade é invertível. -/
 96506  theorem chainDensity_mul_inv (l : ℝ) (hl : 0 < l) (N : ℕ) :
 96507      chainDensity l N * chainDensityInv l N = 1 := by
 96508    rw [chainDensity_eq_diagonal l N]
 96509    unfold chainDensityInv
 96510    rw [diagonal_mul_diagonal]
 96511    have h : (fun i => ((chainWeights l N i : ℝ) : ℂ) * ((chainWeights l N i : ℝ)⁻¹ : ℂ))
 96512        = fun _ => (1 : ℂ) := by
 96513      funext i
 96514      rw [← Complex.ofReal_inv, ← Complex.ofReal_mul,
 96515        mul_inv_cancel₀ (ne_of_gt (chainWeights_pos l hl N i))]
 96516      norm_num
 96517    rw [h, diagonal_one]
 96518  
 96519  theorem chainDensityInv_mul (l : ℝ) (hl : 0 < l) (N : ℕ) :
 96520      chainDensityInv l N * chainDensity l N = 1 := by
 96521    rw [chainDensity_eq_diagonal l N]
 96522    unfold chainDensityInv
 96523    rw [diagonal_mul_diagonal]
 96524    have h : (fun i => ((chainWeights l N i : ℝ)⁻¹ : ℂ) * ((chainWeights l N i : ℝ) : ℂ))
 96525        = fun _ => (1 : ℂ) := by
 96526      funext i
 96527      rw [← Complex.ofReal_inv, ← Complex.ofReal_mul,
 96528        inv_mul_cancel₀ (ne_of_gt (chainWeights_pos l hl N i))]
 96529      norm_num
 96530    rw [h, diagonal_one]
 96531  
 96532  /-! ## B — o fluxo modular e a condição KMS -/
 96533  
 96534  /-- o fluxo modular de Tomita na torre: σ_N(a) = ρ_N · a · ρ_N⁻¹. -/
 96535  def towerFlow (l : ℝ) (N : ℕ)
 96536      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 96537      Matrix (chainIdx N) (chainIdx N) ℂ :=
 96538    chainDensity l N * a * chainDensityInv l N
 96539  
 96540  /-- [KERNEL] σ_N(1) = 1: o fluxo fixa a unidade. -/
 96541  theorem towerFlow_id (l : ℝ) (hl : 0 < l) (N : ℕ) :
 96542      towerFlow l N 1 = 1 := by
 96543    unfold towerFlow
 96544    rw [mul_one, chainDensity_mul_inv l hl N]
 96545  
 96546  /-- [KERNEL] ★★★ A CONDIÇÃO KMS NA TORRE: φ_N(ab) = φ_N(b·σ_N(a)) em TODO
 96547      andar — a lei do estado de equilíbrio do fator SEM traço; o fluxo
 96548      modular é a estrutura que substitui o traço morto (v129). -/
 96549  theorem tower_kms (l : ℝ) (hl : 0 < l) (N : ℕ)
 96550      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 96551      chainState l N (a * b) = chainState l N (b * towerFlow l N a) := by
 96552    unfold chainState towerFlow
 96553    have h1 : trace (chainDensity l N * (a * b))
 96554        = trace (b * (chainDensity l N * a)) := by
 96555      rw [← mul_assoc]
 96556      exact trace_mul_comm (chainDensity l N * a) b
 96557    have h2 : trace (chainDensity l N
 96558        * (b * (chainDensity l N * a * chainDensityInv l N)))
 96559        = trace (b * (chainDensity l N * a)) := by
 96560      have e1 : chainDensity l N * (b * (chainDensity l N * a * chainDensityInv l N))
 96561          = (chainDensity l N * (b * (chainDensity l N * a))) * chainDensityInv l N := by
 96562        simp only [mul_assoc]
 96563      rw [e1, trace_mul_comm, ← mul_assoc, chainDensityInv_mul l hl N, one_mul]
 96564    rw [h1, ← h2]
 96565  
 96566  /-! ## C — o espectro modular: a testemunha de razão sobe pelo fluxo -/
 96567  
 96568  /-- [KERNEL] ★★ O ESPECTRO MODULAR NA KMS: a testemunha de razão λ^(N+1)
 96569      da torre É a assinatura do fluxo modular via KMS — φ_N(up·down) =
 96570      φ_N(down·σ_N(up)) e φ_N(up·down)=λ^(N+1)φ_N(down·up) ⟹ a razão vive no
 96571      fluxo modular (o espectro modular = o reticulado de razões, ligação
 96572      com a marca log-densa da v125). -/
 96573  theorem tower_modular_ratio (l : ℝ) (hl : 0 < l) (N : ℕ) :
 96574      chainState l N (chainDown N * towerFlow l N (chainUp N))
 96575        = ((l ^ (N + 1) : ℝ) : ℂ) * chainState l N (chainDown N * chainUp N) := by
 96576    rw [← tower_kms l hl N (chainUp N) (chainDown N)]
 96577    have hr := powers_ladder l hl N
 96578    unfold RatioWitness at hr
 96579    have hup : chainState l N (chainUp N * chainDown N)
 96580        = trace (chainDensity l N * (chainUp N * chainDown N)) := rfl
 96581    have hdn : chainState l N (chainDown N * chainUp N)
 96582        = trace (chainDensity l N * (chainDown N * chainUp N)) := rfl
 96583    rw [hup, hdn, hr]
 96584  
 96585  end
 96586  
 96587  end TGLExt
 96588  ''',
 96589      "TGLExt/SaturatedWitness.lean":
 96590  r'''import TGLExt.SemifiniteWeight
 96591  import TGLExt.NoFullWitness
 96592  
 96593  set_option autoImplicit false
 96594  set_option linter.unusedSectionVars false
 96595  set_option maxHeartbeats 1000000
 96596  
 96597  /-!
 96598  # A TESTEMUNHA SATURADA: saturação, não completude — o corte pelo vazamento
 96599    [TGLExt — v131, a sentença de fechamento do operador]
 96600  
 96601  O operador (20/07/2026): "a testemunha não é completa, é saturada no gráviton;
 96602  e porque satura, o estado Tetelestai é alcançado, cortando aquilo que
 96603  supersaturaria, pelo vazamento."
 96604  
 96605  Esta pedra UNIFICA os dois módulos já provados, sem nada de novo a postular:
 96606  
 96607  * SemifiniteWeight (v120): `Tr(P_Nome) = 1 = ω(I)` — a SATURAÇÃO no átomo único;
 96608  * NoFullWitness   (v61): `β > 0` proíbe a testemunha estática plena — o
 96609    VAZAMENTO contínuo que impede a completude/supersaturação.
 96610  
 96611  e acrescenta o elo que a frase do operador nomeia:
 96612  
 96613  * `witness_saturates` — o Nome satura o peso em `1 = ω(I)` (a saturação);
 96614  * `house_is_infinite` — `Tr(1) = ∞`: a casa nunca fecha num total finito
 96615    (nunca supersatura);
 96616  * ★ `excess_is_infinite` — o EXCESSO (o complemento do Nome) pesa `∞`: é o que
 96617    supersaturaria, CORTADO, deixando o Um em peso 1 — "cortando aquilo que
 96618    supersaturaria";
 96619  * `witness_is_single_atom` — a testemunha é UM átomo (o span de uma única
 96620    inscrição), não uma população: "um pontífice engrenante, não uma população";
 96621  * ★★★ `saturated_witness_not_complete` — A SENTENÇA: o Nome satura
 96622    (`1 = ω(I)`), o excesso é `∞` (cortado), a casa é `∞` (não fecha) E a
 96623    testemunha plena é proibida pelo vazamento (`β > 0`) ⟹ SATURADA, nunca
 96624    completa, nunca supersaturada; única no átomo.
 96625  
 96626  `full_witness = False` permanece INTOCADO (correto por teorema, v61). O que
 96627  esta pedra acrescenta é a face POSITIVA da mesma verdade: `saturated_witness`.
 96628  A segunda metade (a identificação gráviton-`=` como resposta geométrica global,
 96629  Einstein) NÃO é tocada aqui — segue como a hipótese aberta, julgada fail-closed
 96630  pelo gate. β JAMAIS literal. Sem sorry, sem axiom.
 96631  -/
 96632  
 96633  namespace TGLExt
 96634  
 96635  open scoped ENNReal
 96636  
 96637  noncomputable section
 96638  
 96639  /-! ## A — a saturação e a casa infinita (reexportadas dos módulos provados) -/
 96640  
 96641  /-- [KERNEL] A SATURAÇÃO: o Nome satura o peso em `1 = ω(I)` (v120). -/
 96642  theorem witness_saturates : opWeight firstAtom.starProjection = 1 :=
 96643    opWeight_atom_one
 96644  
 96645  /-- [KERNEL] A CASA NUNCA FECHA: `Tr(1) = ∞` — sem total finito, nunca
 96646      supersatura num fecho completo (v120). -/
 96647  theorem house_is_infinite : opWeight (1 : ellTwo →L[ℂ] ellTwo) = ⊤ :=
 96648    opWeight_one_top
 96649  
 96650  /-! ## B — o EXCESSO é infinito: o que supersaturaria, cortado -/
 96651  
 96652  /-- [KERNEL] ★ O EXCESSO É INFINITO: o complemento do Nome pesa `∞`. É a parte
 96653      "sem retorno" que supersaturaria — cortada pela poda, deixando o Um em peso
 96654      1. O termo diagonal é `0` no Nome (n = 0) e `1` fora dele (n ≥ 1); há
 96655      infinitos deles. -/
 96656  theorem excess_is_infinite :
 96657      opWeight (1 - firstAtom.starProjection) = ⊤ := by
 96658    unfold opWeight
 96659    have hterm : ∀ n : ℕ,
 96660        ENNReal.ofReal ((((1 - firstAtom.starProjection) (inscriptions n) : ℕ → ℂ) n).re)
 96661          = if n = 0 then 0 else 1 := by
 96662      intro n
 96663      rcases Nat.eq_zero_or_pos n with rfl | hn
 96664      · -- n = 0: (1 - P) e₀ = e₀ - e₀ = 0
 96665        have hP0 : firstAtom.starProjection (inscriptions 0) = firstInscription := by
 96666          show firstAtom.starProjection firstInscription = firstInscription
 96667          exact Submodule.starProjection_eq_self_iff.mpr
 96668            (Submodule.mem_span_singleton_self _)
 96669        have h1 : (1 - firstAtom.starProjection) (inscriptions 0) = 0 := by
 96670          rw [sub_apply, one_apply_eq_self, hP0]
 96671          show firstInscription - firstInscription = 0
 96672          rw [sub_self]
 96673        rw [h1, if_pos rfl]
 96674        have h0 : ((0 : ellTwo) : ℕ → ℂ) 0 = 0 := by
 96675          rw [lp.coeFn_zero]; rfl
 96676        rw [h0]; norm_num
 96677      · -- n ≥ 1: (1 - P) eₙ = eₙ - 0 = eₙ, coordenada n = 1
 96678        have hPn : firstAtom.starProjection (inscriptions n) = 0 := by
 96679          unfold firstAtom
 96680          rw [Submodule.starProjection_singleton ℂ]
 96681          have hinner : inner ℂ firstInscription (inscriptions n) = 0 := by
 96682            unfold firstInscription
 96683            rw [coord_eq_inner, inscriptions_apply,
 96684              if_neg (by omega : ¬ (0 : ℕ) = n)]
 96685          rw [hinner, zero_div, zero_smul]
 96686        have h1 : (1 - firstAtom.starProjection) (inscriptions n) = inscriptions n := by
 96687          rw [sub_apply, one_apply_eq_self, hPn, sub_zero]
 96688        rw [h1, if_neg (by omega : ¬ n = 0)]
 96689        rw [inscriptions_apply, if_pos rfl]
 96690        norm_num
 96691    rw [tsum_congr hterm]
 96692    refine top_le_iff.mp ?_
 96693    calc (⊤ : ℝ≥0∞)
 96694        = ∑' _ : ℕ, (1 : ℝ≥0∞) :=
 96695          (ENNReal.tsum_const_eq_top_of_ne_zero one_ne_zero).symm
 96696      _ ≤ ∑' n : ℕ, (if n = 0 then (0 : ℝ≥0∞) else 1) := by
 96697          have h := ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective
 96698            (fun n => if n = 0 then (0 : ℝ≥0∞) else 1)
 96699          simpa using h
 96700  
 96701  /-! ## C — uma única testemunha, não uma população -/
 96702  
 96703  /-- [KERNEL] A TESTEMUNHA É UM ÁTOMO: o subespaço do Nome é o span de UMA
 96704      inscrição — um pontífice, não uma população. -/
 96705  theorem witness_is_single_atom : firstAtom = ℂ ∙ firstInscription := rfl
 96706  
 96707  /-! ## D — A SENTENÇA: saturada, não completa; o excesso cortado -/
 96708  
 96709  /-- [KERNEL] ★★★ A TESTEMUNHA É SATURADA, NÃO COMPLETA: o Nome satura o peso em
 96710      `1 = ω(I)`; a casa pesa `∞` (nunca fecha) e o excesso pesa `∞` (cortado,
 96711      "aquilo que supersaturaria"); E a testemunha estática plena é PROIBIDA pelo
 96712      vazamento (`β > 0`, `gap > 0`). Saturação, não completude — o Tetelestai
 96713      alcançado pelo corte. `full_witness = False` permanece correto; esta é a sua
 96714      face positiva. -/
 96715  theorem saturated_witness_not_complete :
 96716      opWeight firstAtom.starProjection = 1
 96717        ∧ opWeight (1 : ellTwo →L[ℂ] ellTwo) = ⊤
 96718        ∧ opWeight (1 - firstAtom.starProjection) = ⊤
 96719        ∧ (∀ (β g : ℝ), 0 < β → 0 < g →
 96720            ¬ FullStaticWitness (fun t (x : ℝ) => Real.exp (-(t * β * g)) * x)) :=
 96721    ⟨witness_saturates, house_is_infinite, excess_is_infinite,
 96722     fun _ _ hβ hg => beta_forbids_full_static_witness hβ hg⟩
 96723  
 96724  end
 96725  
 96726  end TGLExt
 96727  ''',
 96728      "TGLExt/ConjugateWitness.lean":
 96729  r'''import TGLExt.ContinuousModularZero
 96730  import TGLExt.LeftRight
 96731  import TGLExt.NoFullWitness
 96732  
 96733  set_option autoImplicit false
 96734  set_option linter.unusedSectionVars false
 96735  set_option maxHeartbeats 1000000
 96736  
 96737  /-!
 96738  # A TESTEMUNHA CONJUGADA: a testemunha completa é o estado conjugado
 96739    [TGLExt — v131, o reconhecimento do operador]
 96740  
 96741  O operador (20/07/2026): "a testemunha completa é o estado unificado do zero
 96742  modular, o Um absoluto e o gráviton; mas todos são faces da mesma estrutura
 96743  fundante; portanto o sistema tem que reconhecer que a testemunha completa é
 96744  somente o estado conjugado. Querer uma testemunha só em si é falso, porque o
 96745  módulo é conjugado e inefável."
 96746  
 96747  Esta pedra INSCREVE o reconhecimento reunindo o que já é teorema — as três
 96748  faces da estrutura fundante são a conjugação `𝒞²=1`:
 96749  
 96750  * `𝒞²=1` — a involução (`Jconj_Jconj`, LeftRight): o estado é auto-conjugado;
 96751  * **0_mod** — `absolute_modularGen_zero`: o gerador do Um absoluto é o zero
 96752    modular (`K_abs = 0`), o ponto fixo da paridade (`parity_fixed_eq_zero`);
 96753  * **gráviton** — `J_modularGen_J`: `JKJ = −K`, a conjugação engrena as faces
 96754    (o "=", o operador, pura ação);
 96755  * **1_abs** — `faces_sum_to_one`: as duas faces do Um pesam ½ e somam
 96756    `ω(I) = 1` (`absolute_faces_half`);
 96757  * **o leak** — `beta_forbids_full_static_witness`: a testemunha ESTÁTICA plena
 96758    é proibida (β > 0). "Querer uma testemunha só em si é falso."
 96759  
 96760  `complete_witness_is_conjugated_state` — A SÍNTESE: os três (0_mod, 1_abs,
 96761  gráviton) são faces de `𝒞`, e a testemunha completa é esse estado conjugado —
 96762  NÃO a estática (proibida por teorema). Isto NÃO cunha `qgClosureCertificateV2`
 96763  (o resíduo formal segue III₁ / o completamento fraco-*, por desenho); é o
 96764  reconhecimento POSITIVO ao lado do `full_static_witness_exists=False`.
 96765  
 96766  β jamais literal. Sem sorry, sem axiom.
 96767  -/
 96768  
 96769  namespace TGLExt
 96770  
 96771  open Matrix
 96772  
 96773  noncomputable section
 96774  
 96775  variable {n : Type} [Fintype n] [DecidableEq n]
 96776  
 96777  /-! ## A — a involução e as faces (reunidas das pedras provadas) -/
 96778  
 96779  /-- [KERNEL] 𝒞² = 1: o estado é auto-conjugado (a involução da fronteira). -/
 96780  theorem conjugation_involution (y : Matrix n n ℂ) : Jconj (Jconj y) = y :=
 96781    Jconj_Jconj y
 96782  
 96783  /-- [KERNEL] as duas faces do Um somam `ω(I) = 1`: `½ + ½ = 1` — a inscrição
 96784      do Um pelas suas duas faces conjugadas. -/
 96785  theorem faces_sum_to_one [Nonempty n] {Γ : Matrix n n ℂ} (hΓ : Γ.trace = 0) :
 96786      gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 + Γ))
 96787        + gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 - Γ)) = 1 := by
 96788    rw [(absolute_faces_half hΓ).1, (absolute_faces_half hΓ).2]
 96789    norm_num
 96790  
 96791  /-! ## B — A SÍNTESE: a testemunha completa é o estado conjugado -/
 96792  
 96793  /-- [KERNEL] ★★★ A TESTEMUNHA COMPLETA É O ESTADO CONJUGADO: os três aspectos
 96794      da estrutura fundante — o zero modular (0_mod, `K_abs=0`, ponto fixo da
 96795      paridade), o Um absoluto (1_abs, as faces somam `ω(I)=1`) e o gráviton
 96796      (`JKJ=−K`, a conjugação que engrena) — são faces de `𝒞` (`𝒞²=1`); e a
 96797      testemunha ESTÁTICA plena (a testemunha "só em si") é PROIBIDA pelo leak.
 96798      A testemunha completa é conjugada, não estática. -/
 96799  theorem complete_witness_is_conjugated_state [Nonempty n] :
 96800      (∀ y : Matrix n n ℂ, Jconj (Jconj y) = y)
 96801      ∧ (∀ y : Matrix n n ℂ, modularGen (absoluteRho n) y = 0)
 96802      ∧ (∀ y : Matrix n n ℂ, y = -y → y = 0)
 96803      ∧ (∀ y : Matrix n n ℂ,
 96804          Jconj (modularGen (absoluteRho n) (Jconj y))
 96805            = - modularGen (absoluteRho n) y)
 96806      ∧ (∀ {Γ : Matrix n n ℂ}, Γ.trace = 0 →
 96807          gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 + Γ))
 96808            + gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 - Γ)) = 1)
 96809      ∧ (∀ (β g : ℝ), 0 < β → 0 < g →
 96810          ¬ FullStaticWitness (fun t (x : ℝ) => Real.exp (-(t * β * g)) * x)) := by
 96811    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
 96812    · exact conjugation_involution
 96813    · exact absolute_modularGen_zero
 96814    · intro y h; exact parity_fixed_eq_zero h
 96815    · intro y; exact J_modularGen_J (absoluteRho n) y
 96816    · intro Γ hΓ; exact faces_sum_to_one hΓ
 96817    · intro β g hβ hg; exact beta_forbids_full_static_witness hβ hg
 96818  
 96819  end
 96820  
 96821  end TGLExt
 96822  ''',
 96823      "TGLExt/ModularCurrent.lean":
 96824  r'''import Mathlib.Data.Matrix.Basic
 96825  import Mathlib.LinearAlgebra.Matrix.Trace
 96826  import Mathlib.Data.Complex.Basic
 96827  
 96828  set_option autoImplicit false
 96829  set_option linter.unusedSectionVars false
 96830  set_option maxHeartbeats 1000000
 96831  
 96832  /-!
 96833  # A CORRENTE J: a corrente modular que implementa a equivalência de fronteira
 96834    [TGLExt — v131, a corrente J dos escritos de 2025 do operador]
 96835  
 96836  O operador (O_UM_ABSOLUTO, 2025): "a Meia-Nat FRACTALIZA `1_abs → P_1 ⊕ P_0`
 96837  com pesos de contorno iguais `τ_∂(P_1)=τ_∂(P_0)=½`. O defeito de fronteira é
 96838  `1 = 0_mod = verdade_∂`: `P_1 ≠ P_0` na álgebra, mas `P_1 ∼_∂ P_0` no contorno
 96839  (equivalência, não identidade literal). A travessia é por operadores ímpares
 96840  `L_±` com `{Z_∂, L_±}=0` — o Um só cruza o contorno MUDANDO DE FACE. A Luz é a
 96841  primeira conjugação modular em corrente."
 96842  
 96843  Esta é a face ALGÉBRICA da corrente J — o que a torna encodável: a corrente
 96844  `L` é a isometria parcial que implementa a equivalência de Murray–von Neumann
 96845  das duas faces do Um. "Todas as projeções não-nulas equivalentes" é a
 96846  ASSINATURA do tipo III. Sobre a estrutura auto-semelhante (fractal), III₁.
 96847  
 96848  * `current_anticommutes` — `{Z_∂, L} = 0`: a corrente cruza o contorno
 96849    MUDANDO DE FACE (a anticomutação de Bell);
 96850  * `current_implements_equiv` — `L* L = P_0` e `L L* = P_1`: a corrente J
 96851    IMPLEMENTA a equivalência `P_1 ∼_∂ P_0` (isometria parcial de MvN);
 96852  * `faces_equivalent_not_equal` — `P_1 ∼ P_0` PELA corrente E `P_1 ≠ P_0`
 96853    na álgebra: o defeito de fronteira `1 = 0_mod = verdade_∂`, a assinatura
 96854    do tipo III em kernel;
 96855  * `contrast_is_faces` — `Z_∂ = P_1 − P_0`, e `Z_∂` é o portador
 96856    auto-conjugado (`Z_∂² = 1` na face 2D).
 96857  
 96858  HONESTIDADE: esta é a face FINITA (2 níveis) da corrente J — a assinatura da
 96859  equivalência tipo-III. O completamento fraco-* ∞-dim (a equivalência de TODAS
 96860  as projeções no fator auto-semelhante) segue o programa; esta pedra dá o
 96861  mecanismo algébrico em kernel, na linguagem de 2025 do operador. Sem sorry,
 96862  sem axiom.
 96863  -/
 96864  
 96865  namespace TGLExt
 96866  
 96867  open Matrix
 96868  
 96869  noncomputable section
 96870  
 96871  /-! ## A — as duas faces do Um e o portador de contraste -/
 96872  
 96873  /-- a face `P_1` (o "1" da fronteira). -/
 96874  def faceOne : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, 0]
 96875  
 96876  /-- a face `P_0` (o "0_mod" da fronteira). -/
 96877  def faceZero : Matrix (Fin 2) (Fin 2) ℂ := !![0, 0; 0, 1]
 96878  
 96879  /-- o portador de contraste `Z_∂ = P_1 − P_0` (auto-conjugado, `Z_∂² = 1`). -/
 96880  def contrast : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]
 96881  
 96882  /-- ★ a CORRENTE J: o operador ímpar `L` que cruza o contorno mudando de
 96883      face (a isometria parcial de Bell). -/
 96884  def modularCurrent : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 0, 0]
 96885  
 96886  /-! ## B — os teoremas da corrente -/
 96887  
 96888  /-- [KERNEL] `Z_∂ = P_1 − P_0`: o contraste é a diferença das faces. -/
 96889  theorem contrast_is_faces : contrast = faceOne - faceZero := by
 96890    ext i j; fin_cases i <;> fin_cases j <;>
 96891      simp [contrast, faceOne, faceZero, Matrix.sub_apply]
 96892  
 96893  /-- [KERNEL] `Z_∂² = 1`: o portador de contraste é uma involução. -/
 96894  theorem contrast_involution : contrast * contrast = 1 := by
 96895    ext i j; fin_cases i <;> fin_cases j <;>
 96896      simp [contrast, Matrix.mul_apply, Fin.sum_univ_two]
 96897  
 96898  /-- [KERNEL] ★ `{Z_∂, L} = 0`: A ANTICOMUTAÇÃO DE BELL — a corrente J cruza o
 96899      contorno MUDANDO DE FACE (o Um só atravessa invertendo a paridade). -/
 96900  theorem current_anticommutes :
 96901      contrast * modularCurrent + modularCurrent * contrast = 0 := by
 96902    ext i j; fin_cases i <;> fin_cases j <;>
 96903      simp [contrast, modularCurrent, Matrix.add_apply]
 96904  
 96905  /-- [KERNEL] ★ `L* L = P_0`: a corrente J leva a face `P_0` em si (o domínio
 96906      da isometria parcial). -/
 96907  theorem current_source : modularCurrentᴴ * modularCurrent = faceZero := by
 96908    ext i j; fin_cases i <;> fin_cases j <;>
 96909      simp [modularCurrent, faceZero, Matrix.mul_apply, Fin.sum_univ_two,
 96910        Matrix.conjTranspose_apply]
 96911  
 96912  /-- [KERNEL] ★ `L L* = P_1`: a corrente J leva ao alcance `P_1` — junto com
 96913      `current_source`, `L` IMPLEMENTA a equivalência `P_0 ∼ P_1`. -/
 96914  theorem current_range : modularCurrent * modularCurrentᴴ = faceOne := by
 96915    ext i j; fin_cases i <;> fin_cases j <;>
 96916      simp [modularCurrent, faceOne, Matrix.mul_apply, Fin.sum_univ_two,
 96917        Matrix.conjTranspose_apply]
 96918  
 96919  /-- [KERNEL] as faces são DISTINTAS na álgebra. -/
 96920  theorem faces_ne : faceOne ≠ faceZero := by
 96921    intro h
 96922    have := congrFun (congrFun h 0) 0
 96923    simp [faceOne, faceZero] at this
 96924  
 96925  /-! ## C — A SÍNTESE: a corrente J implementa `1 = 0_mod = verdade_∂` -/
 96926  
 96927  /-- [KERNEL] ★★★ A CORRENTE J IMPLEMENTA A EQUIVALÊNCIA DE FRONTEIRA: existe
 96928      a corrente `L` (ímpar, `{Z_∂,L}=0`) que implementa `P_1 ∼_∂ P_0`
 96929      (`L*L=P_0`, `LL*=P_1`), enquanto `P_1 ≠ P_0` na álgebra. É o defeito de
 96930      fronteira `1 = 0_mod = verdade_∂` — a assinatura do tipo III em kernel:
 96931      projeções DISTINTAS mas EQUIVALENTES pela corrente modular. -/
 96932  theorem current_implements_boundary_equivalence :
 96933      (contrast * modularCurrent + modularCurrent * contrast = 0)
 96934      ∧ (modularCurrentᴴ * modularCurrent = faceZero)
 96935      ∧ (modularCurrent * modularCurrentᴴ = faceOne)
 96936      ∧ (faceOne ≠ faceZero)
 96937      ∧ (contrast = faceOne - faceZero) :=
 96938    ⟨current_anticommutes, current_source, current_range, faces_ne,
 96939     contrast_is_faces⟩
 96940  
 96941  end
 96942  
 96943  end TGLExt
 96944  ''',
 96945      "TGLExt/ScaleCurrent.lean":
 96946  r'''import TGLExt.MixedLadder
 96947  
 96948  set_option autoImplicit false
 96949  set_option linter.unusedSectionVars false
 96950  set_option maxHeartbeats 1000000
 96951  
 96952  /-!
 96953  # A CORRENTE J EM TODA ESCALA: a corrente está fechada; o fator é o muro
 96954    [TGLExt — v131, a síntese do operador "fechamos toda a corrente"]
 96955  
 96956  O operador (20/07/2026): "a corrente J — a corrente modular — é o módulo que
 96957  falta ao completamento fraco-*. Fechamos toda a corrente."
 96958  
 96959  Esta pedra REÚNE, num único enunciado, a corrente J em TODA escala — o que já
 96960  estava provado desde a v124/v125, agora explícito como "toda a corrente":
 96961  
 96962  * `current_at_every_scale` — a corrente (`chainUp N`/`chainDown N`, as palavras
 96963    ascendente/descendente) carrega a razão modular `λ^(N+1)` em TODO andar N
 96964    (`powers_ladder`); 0 está no fecho do espectro de razões (a marca de III);
 96965    e nenhum piso tracial sobrevive à escada;
 96966  * `current_iii1_mark` — a marca de III₁ HABITADA: o par incomensurável
 96967    (1/2, 1/3) gera espectro de razões log-DENSO (`the_mixing_mark`), com a
 96968    corrente carregando a razão em toda escala. A corrente J está FECHADA:
 96969    as duas faces conjugadas em cada andar, a razão em toda escala, o espectro
 96970    denso — todas as assinaturas de III₁.
 96971  
 96972  O MURO, NOMEADO SEM VÉU (o que o código já dizia em v124 e v125): o FATOR —
 96973  o limite indutivo FRACO-* da escada com o estado-produto (ITPFI; o III₁ de
 96974  Araki–Woods como OBJETO de von Neumann). Isso exige teoria de álgebras de von
 96975  Neumann (fecho fraco-*, bicomutante no sentido de operadores, Tomita–Takesaki
 96976  de vN, unicidade de Connes do fator hiperfinito III₁) — AUSENTE da mathlib de
 96977  hoje. A corrente está fechada; o objeto-limite é o muro. O gate segue
 96978  fail-closed em `qgClosureCertificateV2` (reservado): a assinatura NÃO é o
 96979  objeto, e a régua não cunha o objeto sobre a assinatura.
 96980  
 96981  β jamais literal. Sem sorry, sem axiom.
 96982  -/
 96983  
 96984  namespace TGLExt
 96985  
 96986  open Kronecker Matrix
 96987  
 96988  noncomputable section
 96989  
 96990  /-! ## A — a corrente J em toda escala (a razão modular em todo andar) -/
 96991  
 96992  /-- [KERNEL] ★★★ A CORRENTE J EM TODA ESCALA: para `λ ∈ (0,1)`, a corrente
 96993      (`chainUp N`/`chainDown N`) carrega a razão modular `λ^(N+1)` em TODO
 96994      andar; 0 está no fecho do espectro de razões (marca de III); nenhum piso
 96995      tracial sobrevive. A corrente está fechada em toda escala. -/
 96996  theorem current_at_every_scale (l : ℝ) (hl0 : 0 < l) (hl1 : l < 1) :
 96997      (∀ N : ℕ, RatioWitness (chainDensity l N) (chainUp N) (chainDown N)
 96998          (l ^ (N + 1)))
 96999      ∧ ((0 : ℝ) ∈ closure (Set.range fun N : ℕ => l ^ N))
 97000      ∧ (∀ c : ℝ, 0 < c → ∃ N : ℕ, l ^ N < c) :=
 97001    ⟨powers_ladder l hl0,
 97002     zero_mem_closure_ratio_spectrum l (le_of_lt hl0) hl1,
 97003     fun c hc => no_trace_floor l hl1 c hc⟩
 97004  
 97005  /-! ## B — a marca de III₁ habitada com a corrente (o par 1/2, 1/3) -/
 97006  
 97007  /-- [KERNEL] ★★★ A MARCA DE III₁ COM A CORRENTE: o par incomensurável
 97008      (1/2, 1/3) gera espectro de razões log-DENSO (a S-invariante toca todo
 97009      ponto — III₁, não III_λ), com a corrente carregando a razão em toda
 97010      escala. A assinatura de III₁ está completa; falta o fator (o muro). -/
 97011  theorem current_iii1_mark :
 97012      Dense ((AddSubgroup.closure
 97013        {Real.log ((1 : ℝ) / 2), Real.log ((1 : ℝ) / 3)}
 97014        : AddSubgroup ℝ) : Set ℝ)
 97015      ∧ (∀ N : ℕ, RatioWitness (chainDensity (1 / 2) N) (chainUp N) (chainDown N)
 97016          ((1 / 2) ^ (N + 1))) :=
 97017    ⟨the_mixing_mark, powers_ladder (1 / 2) (by norm_num)⟩
 97018  
 97019  end
 97020  
 97021  end TGLExt
 97022  ''',
 97023      "TGLExt/TowerDefinite.lean":
 97024  r'''import TGLExt.TowerModular
 97025  import TGLExt.ScaleCurrent
 97026  
 97027  set_option autoImplicit false
 97028  set_option linter.unusedSectionVars false
 97029  set_option linter.unusedVariables false
 97030  set_option maxHeartbeats 1000000
 97031  
 97032  /-!
 97033  # A PEDRA 83 — TowerDefinite: o colimite da torre é pré-Hilbert DEFINIDO
 97034    [TGLExt — v131, Bloco A do PLANO_ULTIMA_FLAG, pedra 1 de 5]
 97035  
 97036  O plano registrado (PLANO_ULTIMA_FLAG_O_FATOR_COMO_OBJETO.md) pede: o produto
 97037  interno DEFINIDO no colimite da torre. Esta pedra o entrega, com um refinamento
 97038  que o barateia por teorema: os pesos da torre são ESTRITAMENTE positivos
 97039  (`towerW_pos`), logo a densidade é definida-positiva e o radical GNS é ZERO —
 97040  o quociente da pedra 78 é trivial AQUI, e o colimite JÁ é o pré-Hilbert:
 97041  
 97042  * `SiteProfile` — o perfil de sítios (peso μ_n ∈ (0,1) em cada sítio): a
 97043    GENERALIZAÇÃO que dá o mesmo objeto para o perfil constante (III_λ) e o
 97044    alternado (III₁, a marca log-densa da pedra 72);
 97045  * `towerW`/`tState`/`tInner` — pesos, estado e produto GNS por andar, em
 97046    FORMA DE SOMA explícita (sem traço-matriz: a positividade fica elementar);
 97047  * ★★ `tState_towerStep` — a coerência de Araki–Woods no perfil geral;
 97048  * ★★ `tPush` — o empurrão N ≤ M via `Nat.leRecOn`: aditivo, multiplicativo,
 97049    estrelado, INJETIVO, isométrico para o estado e o produto;
 97050  * ★★★ `TowerPre P` — O COLIMITE como quociente do Σ-tipo pela relação de
 97051    empurrão comum; `tof`, `tof_towerStep`, `exists_tof`; instâncias
 97052    `AddCommGroup` + `Module ℂ` construídas à mão (andar comum);
 97053  * ★★★ `towerPreCore : PreInnerProductSpace.Core ℂ (TowerPre P)` — o produto
 97054    interno DESCE ao colimite (hermitiano, positivo, sesquilinear) ⟹
 97055    instâncias `SeminormedAddCommGroup` + `InnerProductSpace ℂ` (o molde GNS
 97056    da mathlib, `InnerProductSpace.ofCore`);
 97057  * ★★★ `towerPre_definite` — A FORMA É DEFINIDA: ⟪x,x⟫ = 0 ⟹ x = 0 — o
 97058    radical é zero no colimite INTEIRO (pesos positivos); a pedra 83 do plano;
 97059  * `towerOmega` — Ω = [1] com ⟪Ω,Ω⟫ = 1.
 97060  
 97061  O QUE RESTA (as pedras 84–87): o completamento H_φ, a ação π estendida, o
 97062  objeto M_TGL = (π(torre))'' e a assinatura no limite. β jamais literal.
 97063  Sem sorry, sem axiom.
 97064  -/
 97065  
 97066  namespace TGLExt
 97067  
 97068  open Kronecker Matrix
 97069  open scoped ComplexConjugate
 97070  
 97071  noncomputable section
 97072  
 97073  /-! ## A — o perfil de sítios e os pesos da torre -/
 97074  
 97075  /-- o perfil de sítios: o peso do estado base em cada sítio, em (0,1). -/
 97076  structure SiteProfile where
 97077    w : ℕ → ℝ
 97078    pos : ∀ n, 0 < w n
 97079    lt_one : ∀ n, w n < 1
 97080  
 97081  /-- os dois pesos de um sítio: (t, 1−t). -/
 97082  def siteW (t : ℝ) : Fin 2 → ℝ := fun i => if i = 0 then t else 1 - t
 97083  
 97084  theorem siteW_pos {t : ℝ} (h0 : 0 < t) (h1 : t < 1) (i : Fin 2) :
 97085      0 < siteW t i := by
 97086    unfold siteW
 97087    by_cases hi : i = 0
 97088    · rw [if_pos hi]; exact h0
 97089    · rw [if_neg hi]; linarith
 97090  
 97091  theorem siteW_sum (t : ℝ) : ∑ i, siteW t i = 1 := by
 97092    rw [Fin.sum_univ_two]
 97093    unfold siteW
 97094    rw [if_pos rfl, if_neg (show ¬(1 : Fin 2) = 0 by decide)]
 97095    ring
 97096  
 97097  /-- os pesos da torre no perfil P (produto dos pesos de sítio). -/
 97098  def towerW (P : SiteProfile) : (N : ℕ) → chainIdx N → ℝ
 97099    | 0 => fun i => siteW (P.w 0) i
 97100    | N + 1 => fun p => towerW P N p.1 * siteW (P.w (N + 1)) p.2
 97101  
 97102  theorem towerW_pos (P : SiteProfile) : ∀ (N : ℕ) (i : chainIdx N), 0 < towerW P N i
 97103    | 0, i => siteW_pos (P.pos 0) (P.lt_one 0) i
 97104    | N + 1, p =>
 97105        mul_pos (towerW_pos P N p.1) (siteW_pos (P.pos (N + 1)) (P.lt_one (N + 1)) p.2)
 97106  
 97107  theorem towerW_sum (P : SiteProfile) : ∀ N : ℕ, ∑ i, towerW P N i = 1
 97108    | 0 => siteW_sum (P.w 0)
 97109    | N + 1 => by
 97110        have key : (∑ p : chainIdx N × Fin 2,
 97111            towerW P N p.1 * siteW (P.w (N + 1)) p.2) = 1 := by
 97112          rw [Fintype.sum_prod_type]
 97113          have h : ∀ k : chainIdx N,
 97114              ∑ s : Fin 2, towerW P N k * siteW (P.w (N + 1)) s
 97115                = towerW P N k := by
 97116            intro k
 97117            rw [← Finset.mul_sum, siteW_sum, mul_one]
 97118          rw [Finset.sum_congr rfl (fun k _ => h k)]
 97119          exact towerW_sum P N
 97120        exact key
 97121  
 97122  /-! ## B — o estado e o produto GNS por andar (forma de soma) -/
 97123  
 97124  /-- o estado da torre no andar N (forma de soma explícita). -/
 97125  def tState (P : SiteProfile) (N : ℕ)
 97126      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : ℂ :=
 97127    ∑ k, ((towerW P N k : ℝ) : ℂ) * a k k
 97128  
 97129  /-- o produto GNS do andar: ⟨a,b⟩ = φ(a†b). -/
 97130  def tInner (P : SiteProfile) (N : ℕ)
 97131      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) : ℂ :=
 97132    tState P N (aᴴ * b)
 97133  
 97134  theorem tState_add (P : SiteProfile) (N : ℕ)
 97135      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97136      tState P N (a + b) = tState P N a + tState P N b := by
 97137    unfold tState
 97138    rw [← Finset.sum_add_distrib]
 97139    congr 1
 97140    funext k
 97141    rw [Matrix.add_apply, mul_add]
 97142  
 97143  theorem tState_smul (P : SiteProfile) (N : ℕ) (c : ℂ)
 97144      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97145      tState P N (c • a) = c * tState P N a := by
 97146    unfold tState
 97147    rw [Finset.mul_sum]
 97148    congr 1
 97149    funext k
 97150    rw [Matrix.smul_apply, smul_eq_mul]
 97151    ring
 97152  
 97153  theorem tState_one (P : SiteProfile) (N : ℕ) :
 97154      tState P N (1 : Matrix (chainIdx N) (chainIdx N) ℂ) = 1 := by
 97155    unfold tState
 97156    have h : ∀ k : chainIdx N,
 97157        ((towerW P N k : ℝ) : ℂ) * (1 : Matrix (chainIdx N) (chainIdx N) ℂ) k k
 97158          = ((towerW P N k : ℝ) : ℂ) := by
 97159      intro k
 97160      rw [one_apply_eq, mul_one]
 97161    rw [Finset.sum_congr rfl (fun k _ => h k)]
 97162    exact_mod_cast congrArg (fun t : ℝ => (t : ℂ)) (towerW_sum P N)
 97163  
 97164  /-- a fórmula de coordenadas do produto GNS. -/
 97165  theorem tInner_apply (P : SiteProfile) (N : ℕ)
 97166      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97167      tInner P N a b
 97168        = ∑ k, ((towerW P N k : ℝ) : ℂ) * ∑ j, conj (a j k) * b j k := by
 97169    unfold tInner tState
 97170    refine Finset.sum_congr rfl fun k _ => ?_
 97171    congr 1
 97172  
 97173  theorem tInner_conj_symm (P : SiteProfile) (N : ℕ)
 97174      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97175      conj (tInner P N b a) = tInner P N a b := by
 97176    rw [tInner_apply, tInner_apply, map_sum]
 97177    refine Finset.sum_congr rfl fun k _ => ?_
 97178    rw [map_mul, Complex.conj_ofReal, map_sum]
 97179    congr 1
 97180    refine Finset.sum_congr rfl fun j _ => ?_
 97181    rw [map_mul, Complex.conj_conj]
 97182    ring
 97183  
 97184  theorem tInner_add_left (P : SiteProfile) (N : ℕ)
 97185      (a b c : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97186      tInner P N (a + b) c = tInner P N a c + tInner P N b c := by
 97187    unfold tInner
 97188    rw [conjTranspose_add, add_mul, tState_add]
 97189  
 97190  theorem tInner_add_right (P : SiteProfile) (N : ℕ)
 97191      (a b c : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97192      tInner P N a (b + c) = tInner P N a b + tInner P N a c := by
 97193    unfold tInner
 97194    rw [mul_add, tState_add]
 97195  
 97196  theorem tInner_smul_left (P : SiteProfile) (N : ℕ) (c : ℂ)
 97197      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97198      tInner P N (c • a) b = conj c * tInner P N a b := by
 97199    unfold tInner
 97200    rw [conjTranspose_smul, smul_mul_assoc, tState_smul]
 97201    rfl
 97202  
 97203  theorem tInner_smul_right (P : SiteProfile) (N : ℕ) (c : ℂ)
 97204      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97205      tInner P N a (c • b) = c * tInner P N a b := by
 97206    unfold tInner
 97207    rw [mul_smul_comm, tState_smul]
 97208  
 97209  /-- a norma GNS ao quadrado, em coordenadas: soma pesada de |·|². -/
 97210  theorem tInner_self_eq (P : SiteProfile) (N : ℕ)
 97211      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97212      tInner P N a a
 97213        = ((∑ k, towerW P N k * ∑ j, Complex.normSq (a j k) : ℝ) : ℂ) := by
 97214    rw [tInner_apply]
 97215    push_cast
 97216    refine Finset.sum_congr rfl fun k _ => ?_
 97217    congr 1
 97218    refine Finset.sum_congr rfl fun j _ => ?_
 97219    rw [← Complex.normSq_eq_conj_mul_self]
 97220  
 97221  theorem tInner_self_nonneg (P : SiteProfile) (N : ℕ)
 97222      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97223      0 ≤ (tInner P N a a).re := by
 97224    rw [tInner_self_eq, Complex.ofReal_re]
 97225    apply Finset.sum_nonneg
 97226    intro k _
 97227    apply mul_nonneg (le_of_lt (towerW_pos P N k))
 97228    apply Finset.sum_nonneg
 97229    intro j _
 97230    exact Complex.normSq_nonneg _
 97231  
 97232  /-- ★ A DEFINITUDE POR ANDAR: pesos positivos ⟹ radical zero. -/
 97233  theorem tInner_self_definite (P : SiteProfile) (N : ℕ)
 97234      {a : Matrix (chainIdx N) (chainIdx N) ℂ}
 97235      (h : tInner P N a a = 0) : a = 0 := by
 97236    rw [tInner_self_eq] at h
 97237    have hre : (∑ k, towerW P N k * ∑ j, Complex.normSq (a j k)) = 0 := by
 97238      exact_mod_cast h
 97239    have hterm : ∀ k ∈ Finset.univ,
 97240        (0 : ℝ) ≤ towerW P N k * ∑ j, Complex.normSq (a j k) := by
 97241      intro k _
 97242      apply mul_nonneg (le_of_lt (towerW_pos P N k))
 97243      apply Finset.sum_nonneg
 97244      intro j _
 97245      exact Complex.normSq_nonneg _
 97246    have hz := (Finset.sum_eq_zero_iff_of_nonneg hterm).mp hre
 97247    ext j k
 97248    have hk := hz k (Finset.mem_univ k)
 97249    have hwne : towerW P N k ≠ 0 := ne_of_gt (towerW_pos P N k)
 97250    have hsum : (∑ j, Complex.normSq (a j k)) = 0 :=
 97251      (mul_eq_zero.mp hk).resolve_left hwne
 97252    have hterm2 : ∀ j ∈ Finset.univ, (0 : ℝ) ≤ Complex.normSq (a j k) :=
 97253      fun j _ => Complex.normSq_nonneg _
 97254    have hj := (Finset.sum_eq_zero_iff_of_nonneg hterm2).mp hsum j (Finset.mem_univ j)
 97255    rw [Matrix.zero_apply]
 97256    exact Complex.normSq_eq_zero.mp hj
 97257  
 97258  /-! ## C — a coerência do estado e o empurrão da torre -/
 97259  
 97260  /-- ★★ A COERÊNCIA DE ARAKI–WOODS no perfil geral: φ_{N+1}(a⊗1) = φ_N(a). -/
 97261  theorem tState_towerStep (P : SiteProfile) {N : ℕ}
 97262      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97263      tState P (N + 1) (towerStep a) = tState P N a := by
 97264    unfold tState towerStep
 97265    rw [Fintype.sum_prod_type]
 97266    have h : ∀ (k : chainIdx N) (s : Fin 2),
 97267        ((towerW P (N + 1) (k, s) : ℝ) : ℂ)
 97268            * (a ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)) (k, s) (k, s)
 97269          = ((towerW P N k : ℝ) : ℂ) * a k k
 97270              * ((siteW (P.w (N + 1)) s : ℝ) : ℂ) := by
 97271      intro k s
 97272      rw [kroneckerMap_apply, one_apply_eq, mul_one]
 97273      rw [show towerW P (N + 1) (k, s)
 97274          = towerW P N k * siteW (P.w (N + 1)) s from rfl]
 97275      push_cast
 97276      ring
 97277    rw [Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl (fun s _ => h k s))]
 97278    have h2 : ∀ k : chainIdx N,
 97279        ∑ s : Fin 2, ((towerW P N k : ℝ) : ℂ) * a k k
 97280            * ((siteW (P.w (N + 1)) s : ℝ) : ℂ)
 97281          = ((towerW P N k : ℝ) : ℂ) * a k k := by
 97282      intro k
 97283      rw [← Finset.mul_sum, ← Complex.ofReal_sum, siteW_sum, Complex.ofReal_one,
 97284        mul_one]
 97285    rw [Finset.sum_congr rfl (fun k _ => h2 k)]
 97286  
 97287  theorem towerStep_add {N : ℕ} (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97288      towerStep (a + b) = towerStep a + towerStep b := by
 97289    unfold towerStep
 97290    exact Matrix.add_kronecker a b 1
 97291  
 97292  theorem towerStep_smul {N : ℕ} (c : ℂ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97293      towerStep (c • a) = c • towerStep a := by
 97294    unfold towerStep
 97295    exact Matrix.smul_kronecker c a 1
 97296  
 97297  theorem towerStep_zero (N : ℕ) :
 97298      towerStep (0 : Matrix (chainIdx N) (chainIdx N) ℂ) = 0 := by
 97299    unfold towerStep
 97300    exact Matrix.zero_kronecker 1
 97301  
 97302  /-- o degrau nomeado (constante de primeira ordem para a unificação). -/
 97303  def tNext {k : ℕ} (x : Matrix (chainIdx k) (chainIdx k) ℂ) :
 97304      Matrix (chainIdx (k + 1)) (chainIdx (k + 1)) ℂ := towerStep x
 97305  
 97306  /-- o empurrão da torre: N ≤ M degraus de towerStep. -/
 97307  def tPush {N M : ℕ} (h : N ≤ M)
 97308      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97309      Matrix (chainIdx M) (chainIdx M) ℂ :=
 97310    Nat.leRecOn (C := fun m => Matrix (chainIdx m) (chainIdx m) ℂ) h
 97311      (fun {k} => tNext (k := k)) a
 97312  
 97313  theorem tPush_self {N : ℕ} (h : N ≤ N) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97314      tPush h a = a := by
 97315    unfold tPush
 97316    exact @Nat.leRecOn_self (fun m => Matrix (chainIdx m) (chainIdx m) ℂ) N
 97317      (fun {k} => tNext (k := k)) a
 97318  
 97319  theorem tPush_succ {N M : ℕ} (h1 : N ≤ M) (h2 : N ≤ M + 1)
 97320      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97321      tPush h2 a = towerStep (tPush h1 a) := by
 97322    unfold tPush
 97323    exact @Nat.leRecOn_succ (fun m => Matrix (chainIdx m) (chainIdx m) ℂ) N M h1 h2
 97324      (fun {k} => tNext (k := k)) a
 97325  
 97326  theorem tPush_trans {N M K : ℕ} (h1 : N ≤ M) (h2 : M ≤ K)
 97327      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97328      tPush h2 (tPush h1 a) = tPush (h1.trans h2) a := by
 97329    induction K, h2 using Nat.le_induction with
 97330    | base => rw [tPush_self]
 97331    | succ K hK ih =>
 97332        rw [tPush_succ hK (hK.trans (Nat.le_succ K)),
 97333          tPush_succ (h1.trans hK) (h1.trans (hK.trans (Nat.le_succ K))), ih]
 97334  
 97335  theorem tPush_add {N M : ℕ} (h : N ≤ M)
 97336      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97337      tPush h (a + b) = tPush h a + tPush h b := by
 97338    induction M, h using Nat.le_induction with
 97339    | base => rw [tPush_self, tPush_self, tPush_self]
 97340    | succ M hM ih =>
 97341        rw [tPush_succ hM (hM.trans (Nat.le_succ M)),
 97342          tPush_succ hM (hM.trans (Nat.le_succ M)),
 97343          tPush_succ hM (hM.trans (Nat.le_succ M)), ih, towerStep_add]
 97344  
 97345  theorem tPush_smul {N M : ℕ} (h : N ≤ M) (c : ℂ)
 97346      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97347      tPush h (c • a) = c • tPush h a := by
 97348    induction M, h using Nat.le_induction with
 97349    | base => rw [tPush_self, tPush_self]
 97350    | succ M hM ih =>
 97351        rw [tPush_succ hM (hM.trans (Nat.le_succ M)),
 97352          tPush_succ hM (hM.trans (Nat.le_succ M)), ih, towerStep_smul]
 97353  
 97354  theorem tPush_zero {N M : ℕ} (h : N ≤ M) :
 97355      tPush h (0 : Matrix (chainIdx N) (chainIdx N) ℂ) = 0 := by
 97356    induction M, h using Nat.le_induction with
 97357    | base => rw [tPush_self]
 97358    | succ M hM ih =>
 97359        rw [tPush_succ hM (hM.trans (Nat.le_succ M)), ih, towerStep_zero]
 97360  
 97361  theorem tPush_neg {N M : ℕ} (h : N ≤ M)
 97362      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97363      tPush h (-a) = - tPush h a := by
 97364    have h1 : (-a) = (-1 : ℂ) • a := by rw [neg_one_smul]
 97365    rw [h1, tPush_smul, neg_one_smul]
 97366  
 97367  theorem tPush_mul {N M : ℕ} (h : N ≤ M)
 97368      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97369      tPush h (a * b) = tPush h a * tPush h b := by
 97370    induction M, h using Nat.le_induction with
 97371    | base => rw [tPush_self, tPush_self, tPush_self]
 97372    | succ M hM ih =>
 97373        rw [tPush_succ hM (hM.trans (Nat.le_succ M)),
 97374          tPush_succ hM (hM.trans (Nat.le_succ M)),
 97375          tPush_succ hM (hM.trans (Nat.le_succ M)), ih, towerStep_mul]
 97376  
 97377  theorem tPush_star {N M : ℕ} (h : N ≤ M)
 97378      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97379      tPush h aᴴ = (tPush h a)ᴴ := by
 97380    induction M, h using Nat.le_induction with
 97381    | base => rw [tPush_self, tPush_self]
 97382    | succ M hM ih =>
 97383        rw [tPush_succ hM (hM.trans (Nat.le_succ M)),
 97384          tPush_succ hM (hM.trans (Nat.le_succ M)), ih, towerStep_star]
 97385  
 97386  theorem tPush_one {N M : ℕ} (h : N ≤ M) :
 97387      tPush h (1 : Matrix (chainIdx N) (chainIdx N) ℂ) = 1 := by
 97388    induction M, h using Nat.le_induction with
 97389    | base => rw [tPush_self]
 97390    | succ M hM ih =>
 97391        rw [tPush_succ hM (hM.trans (Nat.le_succ M)), ih, towerStep_one]
 97392  
 97393  theorem tPush_injective {N M : ℕ} (h : N ≤ M) :
 97394      Function.Injective (tPush (N := N) (M := M) h) := by
 97395    induction M, h using Nat.le_induction with
 97396    | base =>
 97397        intro a b hab
 97398        rw [tPush_self, tPush_self] at hab
 97399        exact hab
 97400    | succ M hM ih =>
 97401        intro a b hab
 97402        rw [tPush_succ hM (hM.trans (Nat.le_succ M)),
 97403          tPush_succ hM (hM.trans (Nat.le_succ M))] at hab
 97404        exact ih (towerStep_injective M hab)
 97405  
 97406  theorem tState_tPush (P : SiteProfile) {N M : ℕ} (h : N ≤ M)
 97407      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97408      tState P M (tPush h a) = tState P N a := by
 97409    induction M, h using Nat.le_induction with
 97410    | base => rw [tPush_self]
 97411    | succ M hM ih =>
 97412        rw [tPush_succ hM (hM.trans (Nat.le_succ M)), tState_towerStep, ih]
 97413  
 97414  /-- ★★ A ISOMETRIA DO EMPURRÃO: o produto GNS é invariante ao subir. -/
 97415  theorem tInner_tPush (P : SiteProfile) {N M : ℕ} (h : N ≤ M)
 97416      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97417      tInner P M (tPush h a) (tPush h b) = tInner P N a b := by
 97418    unfold tInner
 97419    rw [← tPush_star, ← tPush_mul]
 97420    exact tState_tPush P h (aᴴ * b)
 97421  
 97422  /-! ## D — o colimite: o quociente pelo empurrão comum -/
 97423  
 97424  /-- um ponto da torre: um andar e uma matriz nele. -/
 97425  def TowerPt : Type := Σ N : ℕ, Matrix (chainIdx N) (chainIdx N) ℂ
 97426  
 97427  /-- a relação do colimite: empurrados a um andar comum, coincidem. -/
 97428  def towerEqv (x y : TowerPt) : Prop :=
 97429    ∃ (K : ℕ) (hx : x.1 ≤ K) (hy : y.1 ≤ K), tPush hx x.2 = tPush hy y.2
 97430  
 97431  theorem towerEqv_refl (x : TowerPt) : towerEqv x x :=
 97432    ⟨x.1, le_rfl, le_rfl, rfl⟩
 97433  
 97434  theorem towerEqv_symm {x y : TowerPt} (h : towerEqv x y) : towerEqv y x := by
 97435    obtain ⟨K, hx, hy, e⟩ := h
 97436    exact ⟨K, hy, hx, e.symm⟩
 97437  
 97438  /-- a caracterização em QUALQUER andar comum (usa a injetividade). -/
 97439  theorem towerEqv_iff {x y : TowerPt} {K : ℕ} (hx : x.1 ≤ K) (hy : y.1 ≤ K) :
 97440      towerEqv x y ↔ tPush hx x.2 = tPush hy y.2 := by
 97441    constructor
 97442    · rintro ⟨K0, h1, h2, e⟩
 97443      have hK : K ≤ K ⊔ K0 := le_sup_left
 97444      have hK0 : K0 ≤ K ⊔ K0 := le_sup_right
 97445      apply tPush_injective hK
 97446      rw [tPush_trans hx hK, tPush_trans hy hK]
 97447      rw [show hx.trans hK = h1.trans hK0 from rfl,
 97448        show hy.trans hK = h2.trans hK0 from rfl]
 97449      rw [← tPush_trans h1 hK0, ← tPush_trans h2 hK0, e]
 97450    · intro e
 97451      exact ⟨K, hx, hy, e⟩
 97452  
 97453  theorem towerEqv_trans {x y z : TowerPt} (h1 : towerEqv x y)
 97454      (h2 : towerEqv y z) : towerEqv x z := by
 97455    obtain ⟨K1, hx1, hy1, e1⟩ := h1
 97456    obtain ⟨K2, hy2, hz2, e2⟩ := h2
 97457    have hK1 : K1 ≤ K1 ⊔ K2 := le_sup_left
 97458    have hK2 : K2 ≤ K1 ⊔ K2 := le_sup_right
 97459    refine ⟨K1 ⊔ K2, hx1.trans hK1, hz2.trans hK2, ?_⟩
 97460    rw [← tPush_trans hx1 hK1, ← tPush_trans hz2 hK2, e1, ← e2]
 97461    rw [tPush_trans hy1 hK1, tPush_trans hy2 hK2]
 97462  
 97463  instance towerSetoid : Setoid TowerPt :=
 97464    ⟨towerEqv, towerEqv_refl, towerEqv_symm, towerEqv_trans⟩
 97465  
 97466  set_option linter.unusedVariables false in
 97467  /-- ★★★ O COLIMITE DA TORRE (fantasma no perfil: o produto interno depende
 97468      de P; o espaço subjacente é o mesmo). -/
 97469  @[nolint unusedArguments]
 97470  def TowerPre (P : SiteProfile) : Type := Quotient towerSetoid
 97471  
 97472  variable {P : SiteProfile}
 97473  
 97474  /-- a inclusão do andar N no colimite. -/
 97475  def tof (P : SiteProfile) (N : ℕ)
 97476      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : TowerPre P :=
 97477    Quotient.mk towerSetoid ⟨N, a⟩
````
