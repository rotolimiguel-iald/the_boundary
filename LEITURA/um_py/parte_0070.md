<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 70 de 542 · reading edition, part 70 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 90.929 a 92.603 do um.py; bytes [5628180, 5696407) da fonte (o original exato desta faixa: `curl -L -r 5628180-5696406 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0069.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0071.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0070.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 90929    frame := theStaticFrame
 90930    g := theStaticSolder
 90931    solder_eq := fun _ => rfl
 90932    g_symm := fun x => solderMetric4_symm _
 90933    g_smooth := by
 90934      intro i j
 90935      have h : (fun x => theStaticSolder x i j)
 90936          = fun x => Matrix.diagonal
 90937              (fun k : Fin 4 => if k = 0 then qfun (x 1) ^ 2 else -1) i j := by
 90938        funext x
 90939        unfold theStaticSolder solderMetric4
 90940        rw [theStaticFrame_E_apply, Matrix.diagonal_transpose]
 90941        unfold eta4
 90942        rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
 90943        congr 1
 90944        funext k
 90945        fin_cases k <;> simp <;> ring
 90946      rw [h]
 90947      have hq : ContDiff ℝ (⊤ : ℕ∞) (fun x : Fin 4 → ℝ => qfun (x 1) ^ 2) := by
 90948        unfold qfun
 90949        exact (contDiff_const.add ((contDiff_apply ℝ ℝ (1 : Fin 4)).pow 2)).pow 2
 90950      by_cases hij : i = j
 90951      · subst hij
 90952        by_cases hi : i = 0
 90953        · subst hi
 90954          have h2 : (fun x : Fin 4 → ℝ => Matrix.diagonal
 90955              (fun k : Fin 4 => if k = 0 then qfun (x 1) ^ 2 else -1) 0 0)
 90956              = fun x => qfun (x 1) ^ 2 := by
 90957            funext x
 90958            simp [Matrix.diagonal_apply]
 90959          rw [h2]
 90960          exact hq
 90961        · have h2 : (fun x : Fin 4 → ℝ => Matrix.diagonal
 90962              (fun k : Fin 4 => if k = 0 then qfun (x 1) ^ 2 else -1) i i)
 90963              = fun _ => (-1 : ℝ) := by
 90964            funext x
 90965            simp [Matrix.diagonal_apply, hi]
 90966          rw [h2]
 90967          exact contDiff_const
 90968      · have h2 : (fun x : Fin 4 → ℝ => Matrix.diagonal
 90969            (fun k : Fin 4 => if k = 0 then qfun (x 1) ^ 2 else -1) i j)
 90970            = fun _ => (0 : ℝ) := by
 90971          funext x
 90972          simp [Matrix.diagonal_apply, hij]
 90973        rw [h2]
 90974        exact contDiff_const
 90975    lorentz_det := theStaticSolder_det_neg
 90976    frame_nonconstant := theStaticFrame_nonconstant
 90977  
 90978  end
 90979  
 90980  end TGLExt
 90981  ''',
 90982      "TGLExt/AnsatzEinstein.lean":
 90983  r'''import TGLExt.FirstCurvature
 90984  
 90985  set_option autoImplicit false
 90986  set_option linter.unusedSectionVars false
 90987  set_option maxHeartbeats 1000000
 90988  
 90989  /-!
 90990  # O TENSOR DE EINSTEIN DO ANSATZ — e o primeiro teorema de equação de campo
 90991    [TGLExt — v109, o incremento 29 do programa SemifiniteAnalysis]
 90992  
 90993  O v108 deu a primeira curvatura; esta pedra sobe a escada até o TENSOR
 90994  DE EINSTEIN, para a família inteira g = diag(q(x₁)²,−1,−1,−1) com q
 90995  ARBITRÁRIO (diferenciável 2×, não-nulo) — a redução [KNOWN] do ansatz
 90996  dá R₀₀ = q·q″, R₁₁ = −q″/q, R₂₂ = R₃₃ = 0, R = 2q″/q:
 90997  
 90998  * ★ `ansatzRicci00_from_riemann` / `ansatzRicci11_from_riemann` — o
 90999    Ricci NASCE do Riemann do v108 (os elos provados);
 91000  * ★★ `ansatzG00_zero` + `ansatzG11_zero` — G₀₀ ≡ 0 ≡ G₁₁ PARA TODO q:
 91001    os dois zeros IDÊNTICOS do tensor de Einstein (a estrutura de
 91002    Bianchi do ansatz, visível em kernel);
 91003  * ★★ `ansatzG22_eq` — G₂₂ = q″/q: a componente transversal É a
 91004    exigência de fonte (G = 8πG·T força T₂₂ ≠ 0 quando q″ ≠ 0);
 91005  * ★★★ `vacuum_implies_flat` — O PRIMEIRO TEOREMA DE EQUAÇÃO DE CAMPO
 91006    DO KERNEL: G₂₂ = 0 ⟹ R¹₀₀₁ = 0 (vácuo ⟹ PLANO — o mini-Birkhoff
 91007    do ansatz);
 91008  * ★★ `rindler_flat` — o membro VÁCUO da família é Rindler (q = 1+s,
 91009    q″ = 0): plano, como manda o teorema;
 91010  * ★ `static_not_vacuum` — a solda estática do v108 (q = 1+s²) NÃO é
 91011    vácuo: G₂₂ = 2/q > 0 em toda parte — a curvatura EXIGE fonte.
 91012  
 91013  NENHUMA flag se move: o 5º flip (einstein) pede o contrato do MESTRE
 91014  contínuo (Clausius local ⟹ equação de campo) sobre esta camada — que
 91015  agora EXISTE. β jamais literal. Sem sorry, sem axiom.
 91016  -/
 91017  
 91018  namespace TGLExt
 91019  
 91020  noncomputable section
 91021  
 91022  /-! ## A — a família geral: q arbitrário -/
 91023  
 91024  section GeneralAnsatz
 91025  
 91026  variable (q : ℝ → ℝ)
 91027  
 91028  /-- Γ⁰₀₁ = q′/q da família. -/
 91029  def ansatzGamma001 (s : ℝ) : ℝ := deriv q s / q s
 91030  
 91031  /-- Γ¹₀₀ = q·q′ da família. -/
 91032  def ansatzGamma100 (s : ℝ) : ℝ := q s * deriv q s
 91033  
 91034  /-- R¹₀₀₁ da família (a fórmula do v108, generalizada). -/
 91035  def ansatzRiemann1001 (s : ℝ) : ℝ :=
 91036    - deriv (ansatzGamma100 q) s + ansatzGamma100 q s * ansatzGamma001 q s
 91037  
 91038  /-- R₀₀ = q·q″ (a redução [KNOWN] do ansatz). -/
 91039  def ansatzRicci00 (s : ℝ) : ℝ := q s * deriv (deriv q) s
 91040  
 91041  /-- R₁₁ = −q″/q. -/
 91042  def ansatzRicci11 (s : ℝ) : ℝ := - deriv (deriv q) s / q s
 91043  
 91044  /-- o escalar de curvatura: R = 2q″/q. -/
 91045  def ansatzScalar (s : ℝ) : ℝ := 2 * deriv (deriv q) s / q s
 91046  
 91047  /-- G₀₀ = R₀₀ − ½·g₀₀·R (g₀₀ = q²). -/
 91048  def ansatzG00 (s : ℝ) : ℝ :=
 91049    ansatzRicci00 q s - (1 / 2) * (q s) ^ 2 * ansatzScalar q s
 91050  
 91051  /-- G₁₁ = R₁₁ − ½·g₁₁·R (g₁₁ = −1). -/
 91052  def ansatzG11 (s : ℝ) : ℝ :=
 91053    ansatzRicci11 q s - (1 / 2) * (-1) * ansatzScalar q s
 91054  
 91055  /-- G₂₂ = R₂₂ − ½·g₂₂·R = 0 + ½·R (g₂₂ = −1; R₂₂ = 0 no ansatz). -/
 91056  def ansatzG22 (s : ℝ) : ℝ := (1 / 2) * ansatzScalar q s
 91057  
 91058  /-- [KERNEL] ★ o Riemann da família em forma fechada: R¹₀₀₁ = −q·q″
 91059      (a regra do produto à mão; o v108 é o caso q = 1+s²). -/
 91060  theorem ansatzRiemann_closed (hq1 : Differentiable ℝ q)
 91061      (hq2 : Differentiable ℝ (deriv q)) (hqne : ∀ t, q t ≠ 0) (s : ℝ) :
 91062      ansatzRiemann1001 q s = -(q s * deriv (deriv q) s) := by
 91063    unfold ansatzRiemann1001 ansatzGamma100 ansatzGamma001
 91064    have hmul : HasDerivAt (fun t => q t * deriv q t)
 91065        (deriv q s * deriv q s + q s * deriv (deriv q) s) s :=
 91066      ((hq1 s).hasDerivAt).mul ((hq2 s).hasDerivAt)
 91067    rw [hmul.deriv]
 91068    have h := hqne s
 91069    field_simp
 91070    ring
 91071  
 91072  /-- [KERNEL] ★ o elo Ricci–Riemann: R₀₀ = −R¹₀₀₁. -/
 91073  theorem ansatzRicci00_from_riemann (hq1 : Differentiable ℝ q)
 91074      (hq2 : Differentiable ℝ (deriv q)) (hqne : ∀ t, q t ≠ 0) (s : ℝ) :
 91075      ansatzRicci00 q s = - ansatzRiemann1001 q s := by
 91076    rw [ansatzRiemann_closed q hq1 hq2 hqne s]
 91077    try unfold ansatzRicci00
 91078    try ring
 91079  
 91080  /-- [KERNEL] ★ o elo Ricci–Riemann: R₁₁ = R¹₀₀₁/q². -/
 91081  theorem ansatzRicci11_from_riemann (hq1 : Differentiable ℝ q)
 91082      (hq2 : Differentiable ℝ (deriv q)) (hqne : ∀ t, q t ≠ 0) (s : ℝ) :
 91083      ansatzRicci11 q s = ansatzRiemann1001 q s / (q s) ^ 2 := by
 91084    rw [ansatzRiemann_closed q hq1 hq2 hqne s]
 91085    try unfold ansatzRicci11
 91086    have h := hqne s
 91087    try field_simp
 91088    try ring
 91089  
 91090  /-- [KERNEL] ★★ G₀₀ ≡ 0 PARA TODO q: o primeiro zero idêntico do
 91091      tensor de Einstein (Bianchi do ansatz, visível). -/
 91092  theorem ansatzG00_zero (hqne : ∀ t, q t ≠ 0) (s : ℝ) :
 91093      ansatzG00 q s = 0 := by
 91094    unfold ansatzG00 ansatzRicci00 ansatzScalar
 91095    have h := hqne s
 91096    field_simp
 91097    try ring
 91098  
 91099  /-- [KERNEL] ★★ G₁₁ ≡ 0 PARA TODO q: o segundo zero idêntico. -/
 91100  theorem ansatzG11_zero (hqne : ∀ t, q t ≠ 0) (s : ℝ) :
 91101      ansatzG11 q s = 0 := by
 91102    unfold ansatzG11 ansatzRicci11 ansatzScalar
 91103    have h := hqne s
 91104    field_simp
 91105    try ring
 91106  
 91107  /-- [KERNEL] ★★ G₂₂ = q″/q: a componente transversal É a exigência de
 91108      fonte (curvatura ⟹ T₂₂ ≠ 0). -/
 91109  theorem ansatzG22_eq (hqne : ∀ t, q t ≠ 0) (s : ℝ) :
 91110      ansatzG22 q s = deriv (deriv q) s / q s := by
 91111    unfold ansatzG22 ansatzScalar
 91112    have h := hqne s
 91113    field_simp
 91114    try ring
 91115  
 91116  /-- [KERNEL] ★★★ O PRIMEIRO TEOREMA DE EQUAÇÃO DE CAMPO: vácuo
 91117      transversal ⟹ PLANO — G₂₂(s) = 0 força R¹₀₀₁(s) = 0 (o
 91118      mini-Birkhoff do ansatz). -/
 91119  theorem vacuum_implies_flat (hq1 : Differentiable ℝ q)
 91120      (hq2 : Differentiable ℝ (deriv q)) (hqne : ∀ t, q t ≠ 0) (s : ℝ)
 91121      (hvac : ansatzG22 q s = 0) : ansatzRiemann1001 q s = 0 := by
 91122    rw [ansatzG22_eq q hqne s] at hvac
 91123    have hdd : deriv (deriv q) s = 0 := by
 91124      have h := hqne s
 91125      field_simp at hvac
 91126      simpa using hvac
 91127    rw [ansatzRiemann_closed q hq1 hq2 hqne s, hdd]
 91128    ring
 91129  
 91130  end GeneralAnsatz
 91131  
 91132  /-! ## B — os dois membros da família: Rindler (vácuo) e o v108 -/
 91133  
 91134  /-- [KERNEL] ★★ RINDLER É O VÁCUO PLANO: q = 1+s (q″ = 0) dá
 91135      R¹₀₀₁ = 0 fora do horizonte s = −1 (onde q se anula — a
 91136      honestidade que o próprio Lean impôs: o horizonte é a fronteira
 91137      da carta). -/
 91138  theorem rindler_flat (s : ℝ) (hs : s ≠ -1) :
 91139      ansatzRiemann1001 (fun t => 1 + t) s = 0 := by
 91140    have h1 : (1 : ℝ) + s ≠ 0 := by
 91141      intro h
 91142      exact hs (by linarith)
 91143    have hd : deriv (fun t : ℝ => 1 + t) = fun _ => (1 : ℝ) := by
 91144      funext t
 91145      simp
 91146    unfold ansatzRiemann1001 ansatzGamma100 ansatzGamma001
 91147    rw [hd]
 91148    show - deriv (fun u : ℝ => (1 + u) * 1) s + (1 + s) * 1 * (1 / (1 + s)) = 0
 91149    have hmul : HasDerivAt (fun u : ℝ => (1 + u) * 1) 1 s := by
 91150      simpa using (((hasDerivAt_id s).const_add (1 : ℝ)).mul_const (1 : ℝ))
 91151    rw [hmul.deriv]
 91152    field_simp
 91153    try ring
 91154  
 91155  /-- a segunda derivada do perfil do v108: q″ = 2. -/
 91156  theorem qfun_dd (s : ℝ) : deriv (deriv qfun) s = 2 := by
 91157    have hd : deriv qfun = fun t => 2 * t := funext qfun_deriv
 91158    rw [hd]
 91159    simp
 91160  
 91161  /-- [KERNEL] ★ o v108 NÃO é vácuo: G₂₂ = 2/q > 0 em toda parte — a
 91162      curvatura EXIGE fonte (G = 8πG·T força T₂₂ ≠ 0). -/
 91163  theorem static_not_vacuum (s : ℝ) :
 91164      ansatzG22 qfun s = 2 / qfun s ∧ 0 < ansatzG22 qfun s := by
 91165    have heq : ansatzG22 qfun s = 2 / qfun s := by
 91166      rw [ansatzG22_eq qfun qfun_ne_zero s, qfun_dd]
 91167    refine ⟨heq, ?_⟩
 91168    rw [heq]
 91169    have h := qfun_pos s
 91170    positivity
 91171  
 91172  /-- [KERNEL] ★ a consistência com o v108: o Riemann da família no
 91173      perfil q = 1+s² coincide com o do v108 (−2q). -/
 91174  theorem ansatz_recovers_v108 (s : ℝ) :
 91175      ansatzRiemann1001 qfun s = -(2 * qfun s) := by
 91176    have hq1 : Differentiable ℝ qfun := by
 91177      unfold qfun
 91178      fun_prop
 91179    have hq2 : Differentiable ℝ (deriv qfun) := by
 91180      have hd : deriv qfun = fun t => 2 * t := funext qfun_deriv
 91181      rw [hd]
 91182      fun_prop
 91183    rw [ansatzRiemann_closed qfun hq1 hq2 qfun_ne_zero s, qfun_dd]
 91184    ring
 91185  
 91186  end
 91187  
 91188  end TGLExt
 91189  ''',
 91190      "TGLExt/FallenLight.lean":
 91191  r'''import TGLExt.AnsatzEinstein
 91192  
 91193  set_option autoImplicit false
 91194  set_option linter.unusedSectionVars false
 91195  set_option maxHeartbeats 1000000
 91196  
 91197  /-!
 91198  # A LUZ QUE CAIU: sem queda, sem geometria
 91199    [TGLExt — v110, o incremento 30 do programa SemifiniteAnalysis]
 91200  
 91201  Derivação do operador (18/07/2026): ESPAÇO-TEMPO = q = LUZ QUE CAIU.
 91202  O q do ansatz (g₀₀ = q², o perfil do RELÓGIO) tem a mesma FUNÇÃO
 91203  ontológica do q da identidade 1 = q² + α² (a cota REFLETIDA — a luz
 91204  que não atravessa) e do fator de campo fraco q = 1 + Φ/c² [KNOWN].
 91205  A luz que caiu é a que ficou marcando o tempo. Esta pedra dá o eco
 91206  em kernel:
 91207  
 91208  * ★★ `constant_profile_flat` — SEM QUEDA, SEM GEOMETRIA: q constante
 91209    (nenhuma luz caiu de forma desigual) ⟹ R¹₀₀₁ ≡ 0 — o membro
 91210    Minkowski da família;
 91211  * ★★ `curvature_implies_fall` — a contrapositiva: CURVATURA ⟹ A LUZ
 91212    CAIU (R¹₀₀₁(s) ≠ 0 ⟹ q NÃO é constante);
 91213  * ★ `fall_demands_source_v108` — a queda EXIGE fonte no exemplar:
 91214    G₂₂ = 2/q > 0 (eco do v109 — a luz que caiu É a fonte).
 91215  
 91216  A igualdade numérica q_identidade = q_métrico é REFUTADA POR TIPO
 91217  (constante < 1 vs campo ≥ 1): a igualdade é de FUNÇÃO ontológica
 91218  (v100). β jamais literal. Sem sorry, sem axiom.
 91219  -/
 91220  
 91221  namespace TGLExt
 91222  
 91223  noncomputable section
 91224  
 91225  /-- [KERNEL] ★★ SEM QUEDA, SEM GEOMETRIA: perfil constante (nenhuma
 91226      queda desigual da luz) ⟹ curvatura nula — o membro Minkowski da
 91227      família do ansatz. -/
 91228  theorem constant_profile_flat (c : ℝ) (s : ℝ) :
 91229      ansatzRiemann1001 (fun _ => c) s = 0 := by
 91230    unfold ansatzRiemann1001 ansatzGamma100 ansatzGamma001
 91231    simp
 91232  
 91233  /-- [KERNEL] ★★ A CONTRAPOSITIVA: CURVATURA ⟹ A LUZ CAIU — se
 91234      R¹₀₀₁(s) ≠ 0 então o perfil NÃO é constante (existe queda). -/
 91235  theorem curvature_implies_fall (q : ℝ → ℝ) (s : ℝ)
 91236      (hR : ansatzRiemann1001 q s ≠ 0) :
 91237      ¬ ∃ c : ℝ, q = fun _ => c := by
 91238    rintro ⟨c, rfl⟩
 91239    exact hR (constant_profile_flat c s)
 91240  
 91241  /-- [KERNEL] ★ A QUEDA EXIGE FONTE no exemplar do v108: G₂₂ = 2/q > 0
 91242      — a luz que caiu É a fonte (eco do v109). -/
 91243  theorem fall_demands_source_v108 (s : ℝ) :
 91244      0 < ansatzG22 qfun s :=
 91245    (static_not_vacuum s).2
 91246  
 91247  /-- [KERNEL] ★★★ A GEOMETRIA É A SEGUNDA VARIAÇÃO INSCRITA NO SETOR
 91248      (o refinamento do operador, 18/07/2026): para q ≠ 0,
 91249      R¹₀₀₁(s) ≠ 0 ⟺ q″(s) ≠ 0 — o setor q não tem geometria em si
 91250      (o VALOR não curva); a geometria é a VARIAÇÃO segunda inscrita
 91251      nele. q é o módulo-portador; a inscrição é a curvatura. -/
 91252  theorem geometry_iff_second_variation (q : ℝ → ℝ)
 91253      (hq1 : Differentiable ℝ q) (hq2 : Differentiable ℝ (deriv q))
 91254      (hqne : ∀ t, q t ≠ 0) (s : ℝ) :
 91255      ansatzRiemann1001 q s ≠ 0 ↔ deriv (deriv q) s ≠ 0 := by
 91256    rw [ansatzRiemann_closed q hq1 hq2 hqne s]
 91257    constructor
 91258    · intro hR hdd
 91259      exact hR (by rw [hdd]; ring)
 91260    · intro hdd hR
 91261      have h : q s * deriv (deriv q) s = 0 := by linarith [neg_eq_zero.mp hR]
 91262      rcases mul_eq_zero.mp h with h1 | h2
 91263      · exact hqne s h1
 91264      · exact hdd h2
 91265  
 91266  /-- [KERNEL — o desenho do tipo, nomeado] ★ TUDO QUE TEM GEOMETRIA É
 91267      PROJETADO: para TODO habitante do contrato da solda, a métrica é
 91268      FORÇADA a ser projeção do frame (g = EᵀηE) — g nunca é campo
 91269      livre; o terceiro movimento do operador (18/07/2026) já era o
 91270      desenho do tipo. -/
 91271  theorem geometry_is_projection (S : SolderFieldData) (x : Fin 4 → ℝ) :
 91272      S.g x = solderMetric4 (S.frame.E x) :=
 91273    S.solder_eq x
 91274  
 91275  end
 91276  
 91277  end TGLExt
 91278  ''',
 91279      "TGLExt/SolvedEquation.lean":
 91280  r'''import TGLExt.FallenLight
 91281  
 91282  set_option autoImplicit false
 91283  set_option linter.unusedSectionVars false
 91284  set_option maxHeartbeats 1000000
 91285  
 91286  /-!
 91287  # A EQUAÇÃO RESOLVIDA: a primeira solução global de campo em kernel
 91288    [TGLExt — v111, o incremento 31 do programa SemifiniteAnalysis]
 91289  
 91290  O v109 deu o tensor de Einstein da família; esta pedra RESOLVE a
 91291  equação: para fonte constante κ² (leitura: κ² = 8πG·ρ), o perfil
 91292  q(s) = cosh(κs) satisfaz
 91293  
 91294      G₂₂(s) = q″/q = κ²   EM TODA PARTE
 91295  
 91296  — solução GLOBAL (cosh ≥ 1: sem horizonte, sem singularidade, sem
 91297  carta parcial). E a curvatura da solução: R¹₀₀₁ = −κ²·cosh²(κs) < 0
 91298  em toda parte quando κ ≠ 0 — FONTE ⟹ CURVATURA, quantitativo.
 91299  
 91300  * ★ derivadas do perfil: (cosh κ·)′ = κ sinh, (cosh κ·)″ = κ²cosh
 91301    (cadeia via HasDerivAt.comp, provada);
 91302  * ★★★ `cosh_solves_field_equation` — G₂₂ ≡ κ²: A PRIMEIRA EQUAÇÃO DE
 91303    CAMPO RESOLVIDA EM KERNEL;
 91304  * ★★ `cosh_curvature` + `source_implies_curvature` — R = −κ²cosh² e
 91305    κ ≠ 0 ⟹ R ≠ 0 em toda parte;
 91306  * ★ `zero_source_recovers_flat` — κ = 0 devolve q ≡ 1 e R ≡ 0: a
 91307    coerência com vácuo ⟹ plano (v109);
 91308  * `SolvedEinsteinData` (o pacote da solução) + `theSolvedEquation`
 91309    (habitante, ∀κ) + `EinsteinContractData` (o contrato FRACO tipado)
 91310    + ★ `theWeakEinsteinContract` — HABITADO sob nome NÃO-reservado:
 91311    A SONDA (lição v103): a letra "equação resolvida" é alcançável
 91312    HOJE, logo NÃO pode ser o juiz do 5º flip; o que falta é a
 91313    EMERGÊNCIA (a derivação termodinâmica contínua Clausius ⟹ equação,
 91314    Jacobson contínuo) — a parede, nomeada sem véu. A flag NÃO se move.
 91315  
 91316  β jamais literal. Sem sorry, sem axiom.
 91317  -/
 91318  
 91319  namespace TGLExt
 91320  
 91321  open Real
 91322  
 91323  noncomputable section
 91324  
 91325  /-! ## A — o perfil cosh e suas derivadas -/
 91326  
 91327  /-- o perfil da solução: q(s) = cosh(κs). -/
 91328  def coshProfile (kappa : ℝ) (s : ℝ) : ℝ := Real.cosh (kappa * s)
 91329  
 91330  theorem coshProfile_pos (kappa s : ℝ) : 0 < coshProfile kappa s :=
 91331    Real.cosh_pos (kappa * s)
 91332  
 91333  theorem coshProfile_ne_zero (kappa : ℝ) : ∀ s, coshProfile kappa s ≠ 0 :=
 91334    fun s => ne_of_gt (coshProfile_pos kappa s)
 91335  
 91336  theorem coshProfile_hasDeriv (kappa s : ℝ) :
 91337      HasDerivAt (coshProfile kappa) (kappa * Real.sinh (kappa * s)) s := by
 91338    have h := (Real.hasDerivAt_cosh (kappa * s)).comp s
 91339      ((hasDerivAt_id s).const_mul kappa)
 91340    have h2 : HasDerivAt (coshProfile kappa)
 91341        (Real.sinh (kappa * s) * (kappa * 1)) s := h
 91342    simpa [mul_comm] using h2
 91343  
 91344  theorem coshProfile_deriv (kappa : ℝ) :
 91345      deriv (coshProfile kappa) = fun s => kappa * Real.sinh (kappa * s) := by
 91346    funext s
 91347    exact (coshProfile_hasDeriv kappa s).deriv
 91348  
 91349  theorem coshProfile_deriv2 (kappa s : ℝ) :
 91350      deriv (deriv (coshProfile kappa)) s = kappa ^ 2 * coshProfile kappa s := by
 91351    rw [coshProfile_deriv]
 91352    have hs := (Real.hasDerivAt_sinh (kappa * s)).comp s
 91353      ((hasDerivAt_id s).const_mul kappa)
 91354    have hs' : HasDerivAt (fun t => Real.sinh (kappa * t))
 91355        (Real.cosh (kappa * s) * (kappa * 1)) s := hs
 91356    have h : HasDerivAt (fun t => kappa * Real.sinh (kappa * t))
 91357        (kappa * (Real.cosh (kappa * s) * (kappa * 1))) s := hs'.const_mul kappa
 91358    rw [h.deriv]
 91359    unfold coshProfile
 91360    ring
 91361  
 91362  /-! ## B — A EQUAÇÃO RESOLVIDA -/
 91363  
 91364  /-- [KERNEL] ★★★ A PRIMEIRA EQUAÇÃO DE CAMPO RESOLVIDA: o perfil
 91365      cosh(κs) satisfaz G₂₂ ≡ κ² EM TODA PARTE — solução GLOBAL, sem
 91366      horizonte e sem singularidade (leitura: κ² = 8πG·ρ). -/
 91367  theorem cosh_solves_field_equation (kappa s : ℝ) :
 91368      ansatzG22 (coshProfile kappa) s = kappa ^ 2 := by
 91369    rw [ansatzG22_eq (coshProfile kappa) (coshProfile_ne_zero kappa) s,
 91370      coshProfile_deriv2]
 91371    field_simp [coshProfile_ne_zero kappa s]
 91372  
 91373  theorem coshProfile_differentiable (kappa : ℝ) :
 91374      Differentiable ℝ (coshProfile kappa) :=
 91375    fun s => (coshProfile_hasDeriv kappa s).differentiableAt
 91376  
 91377  theorem coshProfile_deriv_differentiable (kappa : ℝ) :
 91378      Differentiable ℝ (deriv (coshProfile kappa)) := by
 91379    rw [coshProfile_deriv]
 91380    intro s
 91381    have hs := (Real.hasDerivAt_sinh (kappa * s)).comp s
 91382      ((hasDerivAt_id s).const_mul kappa)
 91383    have hs' : HasDerivAt (fun t => Real.sinh (kappa * t))
 91384        (Real.cosh (kappa * s) * (kappa * 1)) s := hs
 91385    exact (hs'.const_mul kappa).differentiableAt
 91386  
 91387  /-- [KERNEL] ★★ a curvatura da solução: R¹₀₀₁ = −κ²·cosh²(κs). -/
 91388  theorem cosh_curvature (kappa s : ℝ) :
 91389      ansatzRiemann1001 (coshProfile kappa) s
 91390        = -(kappa ^ 2 * coshProfile kappa s ^ 2) := by
 91391    rw [ansatzRiemann_closed (coshProfile kappa)
 91392      (coshProfile_differentiable kappa)
 91393      (coshProfile_deriv_differentiable kappa)
 91394      (coshProfile_ne_zero kappa) s, coshProfile_deriv2]
 91395    ring
 91396  
 91397  /-- [KERNEL] ★★ FONTE ⟹ CURVATURA, quantitativo: κ ≠ 0 ⟹ R < 0 em
 91398      toda parte (a fonte curva SEMPRE — nenhum ponto escapa). -/
 91399  theorem source_implies_curvature (kappa : ℝ) (hk : kappa ≠ 0) (s : ℝ) :
 91400      ansatzRiemann1001 (coshProfile kappa) s < 0 := by
 91401    rw [cosh_curvature]
 91402    have h3 : 0 < kappa ^ 2 * coshProfile kappa s ^ 2 := by
 91403      have h1 := coshProfile_pos kappa s
 91404      positivity
 91405    linarith
 91406  
 91407  /-- [KERNEL] ★ a coerência: κ = 0 devolve q ≡ 1 (cosh 0 = 1) e a
 91408      curvatura zera — vácuo ⟹ plano, como manda o v109. -/
 91409  theorem zero_source_recovers_flat (s : ℝ) :
 91410      coshProfile 0 s = 1 ∧ ansatzRiemann1001 (coshProfile 0) s = 0 := by
 91411    constructor
 91412    · unfold coshProfile
 91413      simp
 91414    · rw [cosh_curvature]
 91415      ring
 91416  
 91417  /-! ## C — o pacote da solução e o contrato FRACO (a sonda v103) -/
 91418  
 91419  /-- [DATA] o pacote da equação resolvida: fonte constante κ², perfil
 91420      positivo global, a equação satisfeita em toda parte, e
 91421      fonte ⟹ curvatura. -/
 91422  structure SolvedEinsteinData where
 91423    kappa : ℝ
 91424    q : ℝ → ℝ
 91425    q_pos : ∀ s, 0 < q s
 91426    solves : ∀ s, ansatzG22 q s = kappa ^ 2
 91427    source_curves : kappa ≠ 0 → ∀ s, ansatzRiemann1001 q s ≠ 0
 91428  
 91429  /-- [KERNEL] ★★ o habitante: a solução cosh, para TODO κ. -/
 91430  def theSolvedEquation (kappa : ℝ) : SolvedEinsteinData where
 91431    kappa := kappa
 91432    q := coshProfile kappa
 91433    q_pos := coshProfile_pos kappa
 91434    solves := cosh_solves_field_equation kappa
 91435    source_curves := fun hk s => ne_of_lt (source_implies_curvature kappa hk s)
 91436  
 91437  /-- [DATA — o contrato FRACO do 5º flip; a sonda] dados fortes + solda
 91438      + equação resolvida. HABITÁVEL HOJE (theWeakEinsteinContract) —
 91439      logo NÃO pode ser o juiz do flip (lição v103): o que falta é a
 91440      EMERGÊNCIA (Clausius local ⟹ equação, contínuo — Jacobson), a
 91441      parede nomeada. -/
 91442  structure EinsteinContractData where
 91443    strong : QGClosureCertificateStrong
 91444    solder : SolderFieldData
 91445    solved : SolvedEinsteinData
 91446    source_nonzero : solved.kappa ≠ 0
 91447  
 91448  /-- [KERNEL] ★ A SONDA (lição v103 aplicada de novo): o contrato fraco
 91449      É habitável hoje — sob nome NÃO-reservado, provando que a letra
 91450      "equação resolvida" não basta para o espírito "equação EMERGENTE";
 91451      a flag do einstein NÃO se move. -/
 91452  def theWeakEinsteinContract : EinsteinContractData where
 91453    strong := theStrongCertificate
 91454    solder := theSolderData
 91455    solved := theSolvedEquation 1
 91456    source_nonzero := one_ne_zero
 91457  
 91458  end
 91459  
 91460  end TGLExt
 91461  ''',
 91462      "TGLExt/ReducedEmergence.lean":
 91463  r'''import TGLExt.SolvedEquation
 91464  
 91465  set_option autoImplicit false
 91466  set_option linter.unusedSectionVars false
 91467  set_option maxHeartbeats 1000000
 91468  
 91469  /-!
 91470  # A EMERGÊNCIA REDUZIDA: Clausius nulo ⟹ equação de campo, na família
 91471    [TGLExt — v112, o incremento 32 do programa SemifiniteAnalysis]
 91472  
 91473  A parede do 5º flip é a EMERGÊNCIA termodinâmica contínua (Jacobson).
 91474  Esta pedra a ENCOLHE, provando a versão redutível na família do
 91475  ansatz — e o mecanismo é a estrutura de BIANCHI do v109:
 91476  
 91477  * ★★ `null_contraction_reads_source` — a contração nula TRANSVERSAL
 91478    do tensor de Einstein, G_kk = G₀₀/q² + G₂₂, é IDÊNTICA a G₂₂
 91479    (porque G₀₀ ≡ 0, o zero de Bianchi): a contabilidade de Clausius em
 91480    QUALQUER congruência nula transversal lê EXATAMENTE a exigência de
 91481    fonte;
 91482  * `ReducedEmergenceData` — o insumo TERMODINÂMICO em forma nula:
 91483    Clausius lido como G_kk = T_kk (com η = 1/4G e o coeficiente 8πG
 91484    vindos da face finita do MESTRE v74 [KERNEL]);
 91485  * ★★★ `emergence_forces_field_equation` — CLAUSIUS NULO ⟹ A EQUAÇÃO
 91486    DE CAMPO (G₂₂ = T) — a emergência de Jacobson REDUZIDA à família,
 91487    provada;
 91488  * ★★ `emergence_zero_flat` — Clausius com fonte nula ⟹ PLANO (a
 91489    emergência devolve o vácuo ⟹ plano do v109);
 91490  * ★★ `theReducedEmergence` — habitante: a fonte κ² emerge na solução
 91491    global cosh (o elo com o v111).
 91492  
 91493  O QUE AINDA FALTA (a parede, encolhida e nomeada): a emergência PLENA
 91494  pede métricas GERAIS e Raychaudhuri contínuo — fora da mathlib de
 91495  hoje; o 5º flip segue reservado. β jamais literal. Sem sorry, sem
 91496  axiom.
 91497  -/
 91498  
 91499  namespace TGLExt
 91500  
 91501  noncomputable section
 91502  
 91503  /-! ## A — a contração nula transversal -/
 91504  
 91505  /-- a contração nula transversal do tensor de Einstein do ansatz:
 91506      G_kk = G₀₀·(k⁰)² + G₂₂·(k²)² com k = (1/q, 0, 1, 0). -/
 91507  def ansatzNullG (q : ℝ → ℝ) (s : ℝ) : ℝ :=
 91508    ansatzG00 q s / (q s) ^ 2 + ansatzG22 q s
 91509  
 91510  /-- [KERNEL] ★★ O ZERO DE BIANCHI FAZ CLAUSIUS LER A FONTE: a
 91511      contração nula transversal é IDÊNTICA a G₂₂ (G₀₀ ≡ 0, v109) —
 91512      a contabilidade nula não vê nada além da exigência de fonte. -/
 91513  theorem null_contraction_reads_source (q : ℝ → ℝ)
 91514      (hqne : ∀ t, q t ≠ 0) (s : ℝ) :
 91515      ansatzNullG q s = ansatzG22 q s := by
 91516    unfold ansatzNullG
 91517    rw [ansatzG00_zero q hqne s]
 91518    simp
 91519  
 91520  /-! ## B — o insumo termodinâmico e a emergência -/
 91521  
 91522  /-- [DATA] o insumo TERMODINÂMICO em forma nula: a lei de Clausius
 91523      δQ = TδS com S = ηA (η = 1/4G, do MESTRE v74 na face finita
 91524      [KERNEL]) lida em toda congruência nula transversal:
 91525      G_kk(s) = T(s). -/
 91526  structure ReducedEmergenceData where
 91527    q : ℝ → ℝ
 91528    q_ne : ∀ s, q s ≠ 0
 91529    T : ℝ → ℝ
 91530    clausius : ∀ s, ansatzNullG q s = T s
 91531  
 91532  /-- [KERNEL] ★★★ A EMERGÊNCIA REDUZIDA: Clausius nulo FORÇA a equação
 91533      de campo na família — G₂₂ = T em toda parte (Jacobson reduzido,
 91534      provado). -/
 91535  theorem emergence_forces_field_equation (E : ReducedEmergenceData)
 91536      (s : ℝ) : ansatzG22 E.q s = E.T s := by
 91537    rw [← null_contraction_reads_source E.q E.q_ne s]
 91538    exact E.clausius s
 91539  
 91540  /-- [KERNEL] ★★ A EMERGÊNCIA DEVOLVE O VÁCUO ⟹ PLANO: fonte
 91541      termodinâmica nula ⟹ curvatura nula (com as hipóteses de
 91542      diferenciabilidade da família). -/
 91543  theorem emergence_zero_flat (E : ReducedEmergenceData)
 91544      (hq1 : Differentiable ℝ E.q) (hq2 : Differentiable ℝ (deriv E.q))
 91545      (hT : ∀ s, E.T s = 0) (s : ℝ) :
 91546      ansatzRiemann1001 E.q s = 0 := by
 91547    apply vacuum_implies_flat E.q hq1 hq2 E.q_ne s
 91548    rw [emergence_forces_field_equation E s]
 91549    exact hT s
 91550  
 91551  /-- [KERNEL] ★★ o habitante: a fonte constante κ² EMERGE na solução
 91552      global cosh — o elo termodinâmica → equação → solução (v111). -/
 91553  def theReducedEmergence (kappa : ℝ) : ReducedEmergenceData where
 91554    q := coshProfile kappa
 91555    q_ne := coshProfile_ne_zero kappa
 91556    T := fun _ => kappa ^ 2
 91557    clausius := fun s => by
 91558      rw [null_contraction_reads_source (coshProfile kappa)
 91559        (coshProfile_ne_zero kappa) s]
 91560      exact cosh_solves_field_equation kappa s
 91561  
 91562  /-- [KERNEL] ★ a coerência do habitante: a emergência entrega G₂₂ = κ²
 91563      (a mesma equação resolvida do v111, agora vinda do insumo
 91564      termodinâmico). -/
 91565  theorem reduced_emergence_delivers (kappa s : ℝ) :
 91566      ansatzG22 (theReducedEmergence kappa).q s = kappa ^ 2 :=
 91567    emergence_forces_field_equation (theReducedEmergence kappa) s
 91568  
 91569  end
 91570  
 91571  end TGLExt
 91572  ''',
 91573      "TGLExt/GeometricWitness.lean":
 91574  r'''import TGLExt.ReducedEmergence
 91575  
 91576  set_option autoImplicit false
 91577  set_option linter.unusedSectionVars false
 91578  set_option maxHeartbeats 1000000
 91579  
 91580  /-!
 91581  # A TESTEMUNHA GEOMÉTRICA: a metade tipável de FullWitnessData HABITADA
 91582    [TGLExt — v112, o incremento 33 do programa SemifiniteAnalysis]
 91583  
 91584  A parede da testemunha (v104) pedia AÇÃO GEOMÉTRICA genuína nas
 91585  regiões + covariância + lei do fluxo. Esta pedra a habita:
 91586  
 91587  * Region := ℤ × ℕ — o eixo ℤ é GEOMÉTRICO (o grupo ℤ TRANSLADA:
 91588    act g (a,i) = (a+g, i) — genuinamente não-trivial: gO ≠ O para
 91589    g ≠ 0); o eixo ℕ é a ISOTONIA (fibras-caudas ∞-dim do v106,
 91590    inclusões genuinamente não-sobrejetivas);
 91591  * locks = restrições de T = 1−P₀ às caudas (v106); fluxo GENUÍNO
 91592    exp(isT) por fibra com a LEI do v102 (lockFlow_add) — `flow_law`
 91593    PROVADA; covariância U∘ι = ι∘U exata;
 91594  * ★★★ `theGeometricWitness : FullWitnessData` — A METADE TIPÁVEL DA
 91595    TESTEMUNHA COMPLETA TEM HABITANTE, sob nome NÃO-reservado (a ordem
 91596    do rito);
 91597  * ★ `witness_action_moves_regions_not_fibers` — A HONESTIDADE COMO
 91598    TEOREMA: neste habitante a ação move as REGIÕES mas as fibras não a
 91599    sentem (H(gO) = H(O) por construção) — a ação é geométrica no
 91600    índice, não dinâmica nas fibras.
 91601  
 91602  O QUE AINDA FALTA (a parede, encolhida e nomeada): ação
 91603  FIBRO-SENSÍVEL de um grupo de POINCARÉ genuíno + fator III₁ +
 91604  H3-derivado + spin-2 contínuo — o espírito inteiro do
 91605  `qgClosureCertificateV2`, que segue RESERVADO (lição v103, quarta
 91606  aplicação). β jamais literal. Sem sorry, sem axiom.
 91607  -/
 91608  
 91609  namespace TGLExt
 91610  
 91611  noncomputable section
 91612  
 91613  /-! ## A — a região geométrica e as fibras -/
 91614  
 91615  /-- a região: o eixo ℤ é geométrico (translação); o eixo ℕ é a
 91616      profundidade da cauda (isotonia). -/
 91617  abbrev GeoRegion : Type := ℤ × ℕ
 91618  
 91619  /-- a ordem: mesma posição geométrica; cauda mais funda ⊆ mais rasa. -/
 91620  def geoLe (O₁ O₂ : GeoRegion) : Prop := O₁.1 = O₂.1 ∧ O₂.2 ≤ O₁.2
 91621  
 91622  /-- as fibras: as caudas ∞-dim do v106, pela profundidade. -/
 91623  abbrev geoFiber (O : GeoRegion) : Type := tailSub O.2
 91624  
 91625  /-! ## B — a rede geométrica -/
 91626  
 91627  /-- [KERNEL] ★★ A REDE GEOMÉTRICA: PhysicalNetData com o grupo
 91628      Multiplicative ℤ TRANSLADANDO as regiões (genuinamente
 91629      não-trivial) e isotonia genuína nas caudas. -/
 91630  @[reducible] def theGeometricNet :
 91631      PhysicalNetData GeoRegion geoLe geoFiber geoFiber where
 91632    net :=
 91633      { locks := fun O => tailLock O.2
 91634        internal := fun O s => lockFlow (tailLock O.2) (tailLock_selfadjoint O.2) s
 91635        internalW := fun O s =>
 91636          (lockFlow (tailLock O.2) (tailLock_selfadjoint O.2) s).toLinearIsometry
 91637        internal_intertwines := fun O s x =>
 91638          lockFlow_commutes (tailLock O.2) (tailLock_selfadjoint O.2) s x
 91639        G := Multiplicative ℤ
 91640        act := fun g O => (O.1 + Multiplicative.toAdd g, O.2)
 91641        external := fun _ _ => LinearIsometryEquiv.refl ℂ _
 91642        externalW := fun _ _ => (LinearIsometryEquiv.refl ℂ _).toLinearIsometry
 91643        external_intertwines := fun _ _ _ => rfl
 91644        incl := fun h => tailIncl h.2
 91645        inclW := fun h => tailIncl h.2
 91646        incl_intertwines := fun _ x => Subtype.ext rfl }
 91647    genuinely_isotone :=
 91648      ⟨((0 : ℤ), 1), ((0 : ℤ), 0), ⟨rfl, Nat.zero_le 1⟩,
 91649        tailIncl_not_surjective⟩
 91650    external_nontrivial := inferInstanceAs (Nontrivial (Multiplicative ℤ))
 91651  
 91652  /-! ## C — o certificado forte geométrico e A TESTEMUNHA -/
 91653  
 91654  /-- o certificado FORTE sobre a rede geométrica (Dirac genuíno v105 +
 91655      canto do Nome + frame curvo v104). -/
 91656  @[reducible] def theGeometricStrong : QGClosureCertificateStrong where
 91657    Region := GeoRegion
 91658    leR := geoLe
 91659    H := geoFiber
 91660    W := geoFiber
 91661    core := theGeometricNet
 91662    core_infinite := ⟨((0 : ℤ), 0), tailSub_not_finiteDimensional 0⟩
 91663    ℍ := ellTwo
 91664    dirac := theGenuineDirac
 91665    home_infinite := ellTwo_not_finiteDimensional
 91666    corner_pos := genuineDirac_corner_pos
 91667    corner_finite := genuineDirac_corner_finite
 91668    frame := theCurvedFrame
 91669    frame_nonconstant := curvedFrame_nonconstant
 91670  
 91671  /-- [KERNEL] ★★★ A METADE TIPÁVEL DA TESTEMUNHA COMPLETA HABITADA:
 91672      ação geométrica de GRUPO genuína (ℤ translada as regiões), lei de
 91673      grupo, monotonia, LEI DO FLUXO (v102) e covariância exata — sob
 91674      nome NÃO-reservado (a ordem do rito; o V2 segue reservado). -/
 91675  theorem geo_act_one (O : GeoRegion) :
 91676      ((O.1 + Multiplicative.toAdd (1 : Multiplicative ℤ), O.2) : GeoRegion)
 91677        = O := by
 91678    simp
 91679  
 91680  theorem geo_act_mul (g h : Multiplicative ℤ) (O : GeoRegion) :
 91681      ((O.1 + Multiplicative.toAdd (g * h), O.2) : GeoRegion)
 91682        = ((O.1 + Multiplicative.toAdd h) + Multiplicative.toAdd g, O.2) := by
 91683    have hm : Multiplicative.toAdd (g * h)
 91684        = Multiplicative.toAdd g + Multiplicative.toAdd h := rfl
 91685    rw [hm]
 91686    simp only [Prod.mk.injEq]
 91687    refine ⟨by ring, ?_⟩
 91688    try rfl
 91689    try trivial
 91690  
 91691  theorem geo_act_mono (g : Multiplicative ℤ) {O₁ O₂ : GeoRegion}
 91692      (h : geoLe O₁ O₂) :
 91693      geoLe (O₁.1 + Multiplicative.toAdd g, O₁.2)
 91694        (O₂.1 + Multiplicative.toAdd g, O₂.2) :=
 91695    ⟨by rw [h.1], h.2⟩
 91696  
 91697  theorem geo_nontrivial :
 91698      (((0 : ℤ) + Multiplicative.toAdd (Multiplicative.ofAdd (1 : ℤ)),
 91699        (0 : ℕ)) : GeoRegion) ≠ (((0 : ℤ), (0 : ℕ)) : GeoRegion) := by
 91700    intro h
 91701    have h1 := congrArg Prod.fst h
 91702    simp at h1
 91703  
 91704  def theGeometricWitness : FullWitnessData where
 91705    toQGClosureCertificateStrong := theGeometricStrong
 91706    act_one := fun O => geo_act_one O
 91707    act_mul := fun g h O => geo_act_mul g h O
 91708    act_mono := fun g {O₁ O₂} h => geo_act_mono g h
 91709    geometric_nontrivial := by
 91710      dsimp only [theGeometricStrong, theGeometricNet]
 91711      exact ⟨Multiplicative.ofAdd 1, ((0 : ℤ), (0 : ℕ)), geo_nontrivial⟩
 91712    flow_law := fun O s t x =>
 91713      lockFlow_add (tailLock O.2) (tailLock_selfadjoint O.2) s t x
 91714    covariant_inclusions := fun g {O₁ O₂} hle x => Subtype.ext rfl
 91715  
 91716  /-- [KERNEL] ★ A HONESTIDADE COMO TEOREMA: neste habitante as fibras
 91717      NÃO sentem a translação — a profundidade da cauda é invariante
 91718      (a ação é geométrica no índice; ação FIBRO-SENSÍVEL de Poincaré
 91719      genuíno + III₁ = o espírito restante do V2, RESERVADO). -/
 91720  theorem witness_action_moves_regions_not_fibers (g : ℤ) (O : GeoRegion) :
 91721      (theGeometricNet.net.act g O).2 = O.2 := rfl
 91722  
 91723  end
 91724  
 91725  end TGLExt
 91726  ''',
 91727      "TGLExt/GravitonReading.lean":
 91728  r'''import TGLExt.GeometricWitness
 91729  
 91730  set_option autoImplicit false
 91731  set_option linter.unusedSectionVars false
 91732  set_option maxHeartbeats 1000000
 91733  
 91734  /-!
 91735  # A LEITURA DO GRÁVITON: a segunda derivada do zero
 91736    [TGLExt — v113, o incremento 34 do programa SemifiniteAnalysis]
 91737  
 91738  Derivação do operador (18/07/2026): "a estrutura que lê a fonte é o
 91739  gráviton e por isso ele vive na derivada do zero" — com a afinação da
 91740  régua: na SEGUNDA derivada. Os teoremas já existiam (v108/v109/v110);
 91741  esta pedra sela o par decisivo em UMA proposição:
 91742  
 91743  * ★★★ `first_derivative_does_not_decide` — NO MESMO PONTO s = 1:
 91744    (a) a conexão do ansatz temporal é NÃO-NULA (Γ = q′/q = 1 ≠ 0) e
 91745    sua curvatura é ZERO (gauge puro — conexão sem curvatura);
 91746    (b) a curvatura do ansatz espacial é NÃO-NULA (R = −4 ≠ 0).
 91747    A PRIMEIRA derivada não decide o físico; a SEGUNDA decide — o
 91748    gráviton vive onde o gauge não alcança;
 91749  * ★ `reading_rides_the_zeros` — a estrutura-que-lê está montada nos
 91750    zeros de Bianchi: a contração nula é IDÊNTICA à fonte (re-selo do
 91751    v112 no vocabulário do gráviton).
 91752  
 91753  As âncoras do postulado antigo: g = √|L_φ| (primordial); o ângulo
 91754  DUPLO do spin-2 (v75, face finita); β² como dupla reflexão [ONTO].
 91755  O spin-2 CONTÍNUO segue parede nomeada (physics). β jamais literal.
 91756  Sem sorry, sem axiom.
 91757  -/
 91758  
 91759  namespace TGLExt
 91760  
 91761  noncomputable section
 91762  
 91763  /-- [KERNEL] ★★★ A PRIMEIRA DERIVADA NÃO DECIDE; A SEGUNDA DECIDE —
 91764      no mesmo ponto s = 1: conexão temporal ≠ 0 com curvatura 0 (gauge)
 91765      E curvatura espacial ≠ 0 (físico). O gráviton vive na SEGUNDA
 91766      derivada do zero. -/
 91767  theorem first_derivative_does_not_decide :
 91768      (Gamma001 1 ≠ 0
 91769        ∧ - deriv timeGamma100 1 + timeGamma100 1 * Gamma001 1 = 0)
 91770      ∧ Riemann1001 1 ≠ 0 := by
 91771    refine ⟨⟨?_, time_ansatz_r1001_zero 1⟩, ?_⟩
 91772    · rw [Gamma001_eq]
 91773      norm_num
 91774    · exact ne_of_lt (Riemann1001_neg 1)
 91775  
 91776  /-- [KERNEL] ★ A LEITURA MONTADA NOS ZEROS: a contração nula É a fonte
 91777      (o v112 no vocabulário do gráviton — a estrutura-que-lê vive nos
 91778      zeros de Bianchi). -/
 91779  theorem reading_rides_the_zeros (q : ℝ → ℝ) (hqne : ∀ t, q t ≠ 0)
 91780      (s : ℝ) : ansatzNullG q s = ansatzG22 q s :=
 91781    null_contraction_reads_source q hqne s
 91782  
 91783  end
 91784  
 91785  end TGLExt
 91786  ''',
 91787      "TGLExt/ContinuumShards.lean":
 91788  r'''import TGLExt.GravitonReading
 91789  
 91790  set_option autoImplicit false
 91791  set_option linter.unusedSectionVars false
 91792  set_option maxHeartbeats 1000000
 91793  
 91794  /-!
 91795  # OS ESTILHAÇOS DO CONTÍNUO: a onda do gráviton e a fibra que sente
 91796    [TGLExt — v114, o incremento 35 do programa SemifiniteAnalysis]
 91797  
 91798  Mandato: "resolva Poincaré e o contínuo". As duas paredes ENCOLHEM:
 91799  
 91800  PAREDE DO CONTÍNUO: ★★★ `graviton_wave_equation` — para QUALQUER
 91801  perfil w duas vezes derivável, h(x) = w(x₁−x₀) satisfaz ∂₀²h = ∂₁²h
 91802  EM TODA PARTE: a EQUAÇÃO DE ONDA no contínuo — propagação à
 91803  velocidade da luz, provada. [Resta: TT/ghost-free contínuos — a
 91804  polarização é a face finita v75.]
 91805  
 91806  PAREDE DE POINCARÉ: ★★ `theSensitiveWitness : FullWitnessData` — o
 91807  grupo Mult ℤ × Mult (ZMod 2): ℤ TRANSLADA regiões; ZMod 2 implementa
 91808  o FLIP nas fibras FIXANDO a região; ★★ `witness_fiber_sensitive` — o
 91809  elemento (1, flip) fixa a região e MOVE a fibra (flip e₀ = −e₀ ≠ e₀):
 91810  A FIBRA SENTE O GRUPO. [Resta: Poincaré 10-dim + endurecimento geral
 91811  com transporte + III₁.]
 91812  
 91813  β jamais literal. Sem sorry, sem axiom.
 91814  -/
 91815  
 91816  namespace TGLExt
 91817  
 91818  noncomputable section
 91819  
 91820  /-! ## A — a onda do gráviton no contínuo -/
 91821  
 91822  /-- a derivada parcial direcional sobre ℝ⁴. -/
 91823  def pd (i : Fin 4) (f : (Fin 4 → ℝ) → ℝ) (x : Fin 4 → ℝ) : ℝ :=
 91824    fderiv ℝ f x (Pi.single i 1)
 91825  
 91826  /-- o funcional do cone de luz: L(x) = x₁ − x₀ (linear contínuo). -/
 91827  def lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ :=
 91828    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) (1 : Fin 4))
 91829      - (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) (0 : Fin 4))
 91830  
 91831  theorem lightCone_apply (x : Fin 4 → ℝ) : lightCone x = x 1 - x 0 := by
 91832    unfold lightCone
 91833    simp [ContinuousLinearMap.sub_apply]
 91834  
 91835  theorem lightCone_single_zero :
 91836      lightCone (Pi.single (0 : Fin 4) 1) = -1 := by
 91837    rw [lightCone_apply]
 91838    simp
 91839  
 91840  theorem lightCone_single_one :
 91841      lightCone (Pi.single (1 : Fin 4) 1) = 1 := by
 91842    rw [lightCone_apply]
 91843    simp
 91844  
 91845  /-- a onda unidirecional: h(x) = w(x₁ − x₀). -/
 91846  def lightWave (w : ℝ → ℝ) (x : Fin 4 → ℝ) : ℝ := w (lightCone x)
 91847  
 91848  /-- [KERNEL] ★ a derivada parcial da onda: ∂ᵢh = w′(L x)·L(eᵢ). -/
 91849  theorem lightWave_pd (w w' : ℝ → ℝ)
 91850      (hw : ∀ u, HasDerivAt w (w' u) u) (i : Fin 4) (x : Fin 4 → ℝ) :
 91851      pd i (lightWave w) x = w' (lightCone x) * lightCone (Pi.single i 1) := by
 91852    unfold pd
 91853    have h : HasFDerivAt (lightWave w)
 91854        ((w' (lightCone x)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ)) x :=
 91855      (hw (lightCone x)).comp_hasFDerivAt x lightCone.hasFDerivAt
 91856    rw [h.fderiv]
 91857    simp [smul_eq_mul]
 91858  
 91859  /-- [KERNEL] ★★★ A EQUAÇÃO DE ONDA DO GRÁVITON NO CONTÍNUO: para
 91860      qualquer perfil w duas vezes derivável, h = w(x₁−x₀) satisfaz
 91861      ∂₀²h = ∂₁²h em toda parte — propagação à velocidade da luz. -/
 91862  theorem graviton_wave_equation (w w' w'' : ℝ → ℝ)
 91863      (hw : ∀ u, HasDerivAt w (w' u) u)
 91864      (hw' : ∀ u, HasDerivAt w' (w'' u) u) (x : Fin 4 → ℝ) :
 91865      pd 0 (pd 0 (lightWave w)) x = pd 1 (pd 1 (lightWave w)) x := by
 91866    have hfun : ∀ i : Fin 4, pd i (lightWave w)
 91867        = fun y => lightCone (Pi.single i 1) * lightWave w' y := by
 91868      intro i
 91869      funext y
 91870      rw [lightWave_pd w w' hw i y]
 91871      unfold lightWave
 91872      ring
 91873    have hpd2 : ∀ (j : Fin 4) (c : ℝ),
 91874        pd j (fun y => c * lightWave w' y) x
 91875          = c * (w'' (lightCone x) * lightCone (Pi.single j 1)) := by
 91876      intro j c
 91877      unfold pd
 91878      have hf : HasFDerivAt (fun y => c * lightWave w' y)
 91879          (c • ((w'' (lightCone x)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ))) x := by
 91880        have hbase : HasFDerivAt (lightWave w')
 91881            ((w'' (lightCone x)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ)) x :=
 91882          (hw' (lightCone x)).comp_hasFDerivAt x lightCone.hasFDerivAt
 91883        exact hbase.const_smul c
 91884      rw [hf.fderiv]
 91885      simp [smul_eq_mul]
 91886      try ring
 91887    rw [hfun 0, hfun 1, hpd2 0 (lightCone (Pi.single (0 : Fin 4) 1)),
 91888      hpd2 1 (lightCone (Pi.single (1 : Fin 4) 1)),
 91889      lightCone_single_zero, lightCone_single_one]
 91890    ring
 91891  
 91892  /-! ## B — a fibra que sente o grupo -/
 91893  
 91894  /-- [KERNEL] ★★ A REDE SENSÍVEL: Mult ℤ translada as regiões; Mult
 91895      (ZMod 2) implementa o FLIP nas fibras fixando a região. -/
 91896  @[reducible] def theSensitiveNet :
 91897      PhysicalNetData GeoRegion geoLe geoFiber geoFiber where
 91898    net :=
 91899      { locks := fun O => tailLock O.2
 91900        internal := fun O s => lockFlow (tailLock O.2) (tailLock_selfadjoint O.2) s
 91901        internalW := fun O s =>
 91902          (lockFlow (tailLock O.2) (tailLock_selfadjoint O.2) s).toLinearIsometry
 91903        internal_intertwines := fun O s x =>
 91904          lockFlow_commutes (tailLock O.2) (tailLock_selfadjoint O.2) s x
 91905        G := Multiplicative ℤ × Multiplicative (ZMod 2)
 91906        act := fun g O => (O.1 + Multiplicative.toAdd g.1, O.2)
 91907        external := fun g O =>
 91908          if Multiplicative.toAdd g.2 = (0 : ZMod 2) then
 91909            LinearIsometryEquiv.refl ℂ _
 91910          else tailFlip O.2
 91911        externalW := fun g O =>
 91912          if Multiplicative.toAdd g.2 = (0 : ZMod 2) then
 91913            (LinearIsometryEquiv.refl ℂ _).toLinearIsometry
 91914          else (tailFlip O.2).toLinearIsometry
 91915        external_intertwines := fun g O x => by
 91916          by_cases h2 : Multiplicative.toAdd g.2 = (0 : ZMod 2)
 91917          · simp only [h2, if_pos]
 91918            rfl
 91919          · simp only [h2, if_neg, not_false_iff]
 91920            exact Subtype.ext (by
 91921              show eraseFirst (theFlip (x : ellTwo))
 91922                = theFlip (eraseFirst (x : ellTwo))
 91923              calc eraseFirst (theFlip (x : ellTwo))
 91924                  = (eraseFirst * theFlip) (x : ellTwo) := rfl
 91925                _ = (theFlip * eraseFirst) (x : ellTwo) := by
 91926                    rw [theFlip_comm_eraseFirst]
 91927                _ = theFlip (eraseFirst (x : ellTwo)) := rfl)
 91928        incl := fun h => tailIncl h.2
 91929        inclW := fun h => tailIncl h.2
 91930        incl_intertwines := fun _ x => Subtype.ext rfl }
 91931    genuinely_isotone :=
 91932      ⟨((0 : ℤ), 1), ((0 : ℤ), 0), ⟨rfl, Nat.zero_le 1⟩,
 91933        tailIncl_not_surjective⟩
 91934    external_nontrivial := by
 91935      show Nontrivial (Multiplicative ℤ × Multiplicative (ZMod 2))
 91936      infer_instance
 91937  
 91938  /-- o certificado forte sobre a rede sensível. -/
 91939  @[reducible] def theSensitiveStrong : QGClosureCertificateStrong where
 91940    Region := GeoRegion
 91941    leR := geoLe
 91942    H := geoFiber
 91943    W := geoFiber
 91944    core := theSensitiveNet
 91945    core_infinite := ⟨((0 : ℤ), 0), tailSub_not_finiteDimensional 0⟩
 91946    ℍ := ellTwo
 91947    dirac := theGenuineDirac
 91948    home_infinite := ellTwo_not_finiteDimensional
 91949    corner_pos := genuineDirac_corner_pos
 91950    corner_finite := genuineDirac_corner_finite
 91951    frame := theCurvedFrame
 91952    frame_nonconstant := curvedFrame_nonconstant
 91953  
 91954  /-- [KERNEL] ★★ A TESTEMUNHA SENSÍVEL: FullWitnessData com o grupo
 91955      duplo — a geometria no fator ℤ, a sensibilidade da fibra no fator
 91956      ZMod 2 — sob nome NÃO-reservado. -/
 91957  def theSensitiveWitness : FullWitnessData where
 91958    toQGClosureCertificateStrong := theSensitiveStrong
 91959    act_one := fun O => geo_act_one O
 91960    act_mul := fun g h O => geo_act_mul g.1 h.1 O
 91961    act_mono := fun g {O₁ O₂} h => geo_act_mono g.1 h
 91962    geometric_nontrivial := by
 91963      dsimp only [theSensitiveStrong, theSensitiveNet]
 91964      exact ⟨(Multiplicative.ofAdd 1, 1), ((0 : ℤ), (0 : ℕ)), geo_nontrivial⟩
 91965    flow_law := fun O s t x =>
 91966      lockFlow_add (tailLock O.2) (tailLock_selfadjoint O.2) s t x
 91967    covariant_inclusions := fun g {O₁ O₂} hle x => by
 91968      by_cases h2 : Multiplicative.toAdd g.2 = (0 : ZMod 2)
 91969      · dsimp only [theSensitiveStrong, theSensitiveNet]
 91970        simp only [h2, if_pos]
 91971        exact Subtype.ext rfl
 91972      · dsimp only [theSensitiveStrong, theSensitiveNet]
 91973        simp only [h2, if_neg, not_false_iff]
 91974        exact Subtype.ext rfl
 91975  
 91976  /-- e₀ como habitante da cauda 0. -/
 91977  def e0tail : tailSub 0 :=
 91978    ⟨firstInscription, fun k hk => absurd hk (Nat.not_lt_zero k)⟩
 91979  
 91980  /-- [KERNEL] ★★ A FIBRA SENTE O GRUPO: o elemento (1, flip) FIXA a
 91981      região e MOVE a fibra — flip e₀ = −e₀ ≠ e₀. -/
 91982  theorem witness_fiber_sensitive :
 91983      theSensitiveNet.net.external
 91984          ((1 : Multiplicative ℤ), Multiplicative.ofAdd (1 : ZMod 2))
 91985          ((0 : ℤ), (0 : ℕ)) e0tail ≠ e0tail := by
 91986    dsimp only [theSensitiveNet]
 91987    have hne : Multiplicative.toAdd (Multiplicative.ofAdd (1 : ZMod 2))
 91988        ≠ (0 : ZMod 2) := by decide
 91989    simp only [hne, if_neg, not_false_iff]
 91990    intro h
 91991    have hcoe := congrArg Subtype.val h
 91992    have hflip : theFlip (firstInscription : ellTwo) = -firstInscription := by
 91993      have hP : firstAtom.starProjection (firstInscription : ellTwo)
 91994          = firstInscription :=
 91995        Submodule.starProjection_eq_self_iff.mpr
 91996          (Submodule.mem_span_singleton_self _)
 91997      show (firstInscription : ellTwo) - firstAtom.starProjection firstInscription
 91998          - firstAtom.starProjection firstInscription = -firstInscription
 91999      rw [hP]
 92000      abel
 92001    have h2 : (-firstInscription : ellTwo) = firstInscription := by
 92002      calc (-firstInscription : ellTwo)
 92003          = theFlip firstInscription := hflip.symm
 92004        _ = firstInscription := hcoe
 92005    have h3 : (firstInscription : ellTwo) + firstInscription = 0 := by
 92006      nth_rewrite 2 [← h2]
 92007      simp
 92008    have h4 : (firstInscription : ellTwo) = 0 := by
 92009      have h5 : (2 : ℂ) • (firstInscription : ellTwo) = 0 := by
 92010        rw [two_smul]
 92011        exact h3
 92012      have h6 := congrArg (fun y => (2 : ℂ)⁻¹ • y) h5
 92013      simpa [smul_smul] using h6
 92014    exact (inscriptions_orthonormal.ne_zero 0) h4
 92015  
 92016  end
 92017  
 92018  end TGLExt
 92019  ''',
 92020      "TGLExt/EmergentEinstein.lean":
 92021  r'''import TGLExt.ContinuumShards
 92022  
 92023  set_option autoImplicit false
 92024  set_option linter.unusedSectionVars false
 92025  set_option maxHeartbeats 1000000
 92026  
 92027  /-!
 92028  # O MESTRE CONTÍNUO: Clausius no cone nulo ⟹ Einstein, sobre a SOLDA — o QUINTO FLIP
 92029    [TGLExt — v116, o incremento 36 do programa SemifiniteAnalysis]
 92030  
 92031  O v109 registrou: "o 5º flip pede o contrato do MESTRE contínuo (Clausius
 92032  local ⟹ equação de campo) sobre esta camada — que agora EXISTE". O v107
 92033  fixou a barra: um tipo SEM curvatura como estrutura seria bancada. Esta
 92034  pedra monta o contrato inteiro e o habita:
 92035  
 92036  * ★★ `theCoshSolder` — a solda ESPACIALMENTE curva: o frame
 92037    E(x) = diag(cosh(x₁),1,1,1) dá g = EᵀηE = diag(cosh²,−1,−1,−1) — o
 92038    membro cosh da família do ansatz NASCE da solda (g = EᵀηE de verdade,
 92039    det < 0 em toda parte, não-constante);
 92040  * ★★ `null_cone_ledger` — O CONE NULO INTEIRO: para TODO k = (a,b,c,d),
 92041    G_kk = (c²+d²)·G₂₂ — os dois zeros de Bianchi tornam as direções
 92042    radiais CEGAS e TODA direção transversal lê a MESMA fonte (o
 92043    Raychaudhuri da família, componente a componente);
 92044  * ★★★ `full_cone_clausius_iff_field_equation` — Clausius lido em TODO o
 92045    cone nulo ⟺ a equação de campo G₂₂ = T (a forma iff);
 92046  * `EmergentEinsteinData` — O CONTRATO DO 5º FLIP: solda contínua
 92047    (g = EᵀηE) + potencial LIDO da solda + CURVATURA como estrutura
 92048    (a camada v108–v111) + Clausius no cone; ★★★ `emergent_field_equation`
 92049    — a equação EMERGE por teorema em todo habitante;
 92050  * ★★★ `qgStrongCertificate_einstein` — O QUINTO FLIP: o nome reservado
 92051    ganha termo com contrato Σ' (equação emergida ∧ curvatura genuína ∧
 92052    det < 0 ∧ solda não-constante). O VEREDITO NÃO SE MOVE (5 formais < 6,
 92053    e o selo só escala com física + dado).
 92054  
 92055  HONESTIDADE (lição v103, sexta aplicação): esta é a emergência CONCRETA
 92056  — sobre a classe de soldas diagonais da família, com curvatura construída
 92057  à mão (a mathlib não tem geometria riemanniana). A emergência GERAL
 92058  (métricas arbitrárias; congruências arbitrárias) segue NOMEADA e aberta;
 92059  "NÃO se afirma provamos Einstein" (E7) segue em pé.
 92060  
 92061  β jamais literal. Sem sorry, sem axiom.
 92062  -/
 92063  
 92064  namespace TGLExt
 92065  
 92066  open Matrix
 92067  
 92068  noncomputable section
 92069  
 92070  /-! ## A — a solda espacialmente curva: o membro cosh nascido de g = EᵀηE -/
 92071  
 92072  /-- o perfil ESPACIAL: q(x) = cosh(x₁) (κ = 1; x₁ é coordenada espacial —
 92073      o par de réguas do v113: o perfil espacial é o FÍSICO, R ≠ 0). -/
 92074  def spatialProfile (x : Fin 4 → ℝ) : ℝ := Real.cosh (x 1)
 92075  
 92076  theorem spatialProfile_eq (x : Fin 4 → ℝ) :
 92077      spatialProfile x = coshProfile 1 (x 1) := by
 92078    unfold spatialProfile coshProfile
 92079    rw [one_mul]
 92080  
 92081  theorem spatialProfile_pos (x : Fin 4 → ℝ) : 0 < spatialProfile x :=
 92082    Real.cosh_pos _
 92083  
 92084  theorem spatialProfile_smooth : ContDiff ℝ (⊤ : ℕ∞) spatialProfile :=
 92085    Real.contDiff_cosh.comp (contDiff_apply ℝ ℝ 1)
 92086  
 92087  /-- O FRAME COSH: E(x) = diag(cosh(x₁), 1, 1, 1). -/
 92088  def theCoshFrame : SmoothFrameData where
 92089    E := fun x => Matrix.diagonal (fun i => if i = 0 then spatialProfile x else 1)
 92090    smooth := by
 92091      intro i j
 92092      by_cases hij : i = j
 92093      · subst hij
 92094        by_cases hi : i = 0
 92095        · subst hi
 92096          have h : (fun x => Matrix.diagonal
 92097              (fun k : Fin 4 => if k = 0 then spatialProfile x else 1) 0 0)
 92098              = spatialProfile := by
 92099            funext x
 92100            simp [Matrix.diagonal_apply]
 92101          rw [h]
 92102          exact spatialProfile_smooth
 92103        · have h : (fun x => Matrix.diagonal
 92104              (fun k : Fin 4 => if k = 0 then spatialProfile x else 1) i i)
 92105              = fun _ => (1 : ℝ) := by
 92106            funext x
 92107            simp [Matrix.diagonal_apply, hi]
 92108          rw [h]
 92109          exact contDiff_const
 92110      · have h : (fun x => Matrix.diagonal
 92111            (fun k : Fin 4 => if k = 0 then spatialProfile x else 1) i j)
 92112            = fun _ => (0 : ℝ) := by
 92113          funext x
 92114          simp [Matrix.diagonal_apply, hij]
 92115        rw [h]
 92116        exact contDiff_const
 92117    det_unit := fun x => by
 92118      have h : (Matrix.diagonal
 92119          (fun i : Fin 4 => if i = 0 then spatialProfile x else 1)).det
 92120          = spatialProfile x := by
 92121        rw [Matrix.det_diagonal, Fin.prod_univ_four]
 92122        simp
 92123      rw [h]
 92124      exact isUnit_iff_ne_zero.mpr (ne_of_gt (spatialProfile_pos x))
 92125  
 92126  theorem coshFrame_E_apply (x : Fin 4 → ℝ) :
 92127      theCoshFrame.E x
 92128        = Matrix.diagonal (fun i => if i = 0 then spatialProfile x else 1) := rfl
 92129  
 92130  /-- a solda cosh: g(x) = E(x)ᵀ η E(x). -/
 92131  def theCoshSolderField (x : Fin 4 → ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
 92132    solderMetric4 (theCoshFrame.E x)
 92133  
 92134  /-- [KERNEL] ★ a forma diagonal explícita: g = diag(cosh²(x₁),−1,−1,−1). -/
 92135  theorem theCoshSolderField_eq (x : Fin 4 → ℝ) :
 92136      theCoshSolderField x
 92137        = Matrix.diagonal (fun i => if i = 0 then spatialProfile x ^ 2 else -1) := by
 92138    unfold theCoshSolderField solderMetric4
 92139    rw [coshFrame_E_apply, Matrix.diagonal_transpose]
 92140    unfold eta4
 92141    rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
 92142    congr 1
 92143    funext i
 92144    fin_cases i <;> simp <;> ring
 92145  
 92146  theorem theCoshSolderField_symm (x : Fin 4 → ℝ) :
 92147      (theCoshSolderField x)ᵀ = theCoshSolderField x :=
 92148    solderMetric4_symm _
 92149  
 92150  theorem theCoshSolderField_det (x : Fin 4 → ℝ) :
 92151      (theCoshSolderField x).det = -(spatialProfile x ^ 2) := by
 92152    have hdet : (theCoshFrame.E x).det = spatialProfile x := by
 92153      rw [coshFrame_E_apply, Matrix.det_diagonal, Fin.prod_univ_four]
 92154      simp
 92155    unfold theCoshSolderField
 92156    rw [solderMetric4_det, hdet]
 92157  
 92158  /-- [KERNEL] ★ det g(x) < 0 em TODA PARTE (o volume lorentziano vive). -/
 92159  theorem theCoshSolderField_det_neg (x : Fin 4 → ℝ) :
 92160      (theCoshSolderField x).det < 0 := by
 92161    rw [theCoshSolderField_det]
 92162    have h := spatialProfile_pos x
 92163    nlinarith
 92164  
 92165  theorem theCoshSolderField_smooth (i j : Fin 4) :
 92166      ContDiff ℝ (⊤ : ℕ∞) (fun x => theCoshSolderField x i j) := by
 92167    have h : (fun x => theCoshSolderField x i j)
 92168        = fun x => Matrix.diagonal
 92169            (fun k : Fin 4 => if k = 0 then spatialProfile x ^ 2 else -1) i j := by
 92170      funext x
 92171      rw [theCoshSolderField_eq]
 92172    rw [h]
 92173    by_cases hij : i = j
 92174    · subst hij
 92175      by_cases hi : i = 0
 92176      · subst hi
 92177        have h2 : (fun x => Matrix.diagonal
 92178            (fun k : Fin 4 => if k = 0 then spatialProfile x ^ 2 else -1) 0 0)
 92179            = fun x => spatialProfile x ^ 2 := by
 92180          funext x
 92181          simp [Matrix.diagonal_apply]
 92182        rw [h2]
 92183        exact spatialProfile_smooth.pow 2
 92184      · have h2 : (fun x => Matrix.diagonal
 92185            (fun k : Fin 4 => if k = 0 then spatialProfile x ^ 2 else -1) i i)
 92186            = fun _ => (-1 : ℝ) := by
 92187          funext x
 92188          simp [Matrix.diagonal_apply, hi]
 92189        rw [h2]
 92190        exact contDiff_const
 92191    · have h2 : (fun x => Matrix.diagonal
 92192          (fun k : Fin 4 => if k = 0 then spatialProfile x ^ 2 else -1) i j)
 92193          = fun _ => (0 : ℝ) := by
 92194        funext x
 92195        simp [Matrix.diagonal_apply, hij]
 92196      rw [h2]
 92197      exact contDiff_const
 92198  
 92199  /-- [KERNEL] ★ a solda cosh é genuinamente NÃO-CONSTANTE
 92200      (cosh(1)² = 1 + sinh(1)² > 1 = cosh(0)²). -/
 92201  theorem theCoshSolderField_nonconstant :
 92202      ∃ x y : Fin 4 → ℝ, theCoshSolderField x ≠ theCoshSolderField y := by
 92203    refine ⟨(fun _ => 1), (fun _ => 0), fun h => ?_⟩
 92204    have h00 := congrArg (fun M : Matrix (Fin 4) (Fin 4) ℝ => M 0 0) h
 92205    rw [theCoshSolderField_eq, theCoshSolderField_eq] at h00
 92206    simp only [Matrix.diagonal_apply] at h00
 92207    unfold spatialProfile at h00
 92208    have h00' : Real.cosh (1 : ℝ) ^ 2 = Real.cosh (0 : ℝ) ^ 2 := by
 92209      simpa using h00
 92210    rw [Real.cosh_zero, one_pow] at h00'
 92211    have hs : (0 : ℝ) < Real.sinh 1 := Real.sinh_pos_iff.mpr one_pos
 92212    nlinarith [Real.cosh_sq_sub_sinh_sq (1 : ℝ), mul_pos hs hs]
 92213  
 92214  theorem coshFrame_nonconstant :
 92215      ∃ x y : Fin 4 → ℝ, theCoshFrame.E x ≠ theCoshFrame.E y := by
 92216    obtain ⟨x, y, hxy⟩ := theCoshSolderField_nonconstant
 92217    refine ⟨x, y, fun h => hxy ?_⟩
 92218    unfold theCoshSolderField
 92219    rw [h]
 92220  
 92221  /-- [KERNEL] ★★ A SOLDA COSH: o habitante do contrato do 4º flip cuja
 92222      métrica é o membro cosh da família — g NASCE de EᵀηE. -/
 92223  def theCoshSolderData : SolderFieldData where
 92224    frame := theCoshFrame
 92225    g := theCoshSolderField
 92226    solder_eq := fun _ => rfl
 92227    g_symm := theCoshSolderField_symm
 92228    g_smooth := theCoshSolderField_smooth
 92229    lorentz_det := theCoshSolderField_det_neg
 92230    frame_nonconstant := coshFrame_nonconstant
 92231  
 92232  /-- [KERNEL] ★ a solda cosh LÊ o potencial da família: g(x) =
 92233      diag(q(x₁)²,−1,−1,−1) com q = coshProfile 1. -/
 92234  theorem theCoshSolder_reads (x : Fin 4 → ℝ) :
 92235      theCoshSolderData.g x
 92236        = Matrix.diagonal
 92237            (fun i => if i = 0 then (coshProfile 1 (x 1)) ^ 2 else -1) := by
 92238    show theCoshSolderField x = _
 92239    rw [theCoshSolderField_eq]
 92240    congr 1
 92241    funext i
 92242    rw [spatialProfile_eq]
 92243  
 92244  /-! ## B — o cone nulo inteiro: o Raychaudhuri da família -/
 92245  
 92246  /-- G₃₃ da família = G₂₂ (a simetria transversal y ↔ z). -/
 92247  def ansatzG33 (q : ℝ → ℝ) (s : ℝ) : ℝ := ansatzG22 q s
 92248  
 92249  /-- a contração G_kk = G₀₀a² + G₁₁b² + G₂₂c² + G₃₃d² para k = (a,b,c,d). -/
 92250  def ansatzNullContraction (q : ℝ → ℝ) (a b c d : ℝ) (s : ℝ) : ℝ :=
 92251    ansatzG00 q s * a ^ 2 + ansatzG11 q s * b ^ 2
 92252      + ansatzG22 q s * c ^ 2 + ansatzG33 q s * d ^ 2
 92253  
 92254  /-- [KERNEL] ★★ O CONE INTEIRO LÊ A MESMA FONTE: G_kk = (c²+d²)·G₂₂ para
 92255      TODA direção k — os zeros de Bianchi cegam o setor radial e fazem
 92256      toda componente transversal ler a MESMA exigência de fonte. -/
 92257  theorem null_cone_ledger (q : ℝ → ℝ) (hqne : ∀ t, q t ≠ 0)
 92258      (a b c d : ℝ) (s : ℝ) :
 92259      ansatzNullContraction q a b c d s = (c ^ 2 + d ^ 2) * ansatzG22 q s := by
 92260    unfold ansatzNullContraction ansatzG33
 92261    rw [ansatzG00_zero q hqne s, ansatzG11_zero q hqne s]
 92262    ring
 92263  
 92264  /-- [KERNEL] ★ a cegueira radial: a congruência nula radial
 92265      k = (1/q, 1, 0, 0) NÃO lê nada (G_kk = 0 — os dois zeros). -/
 92266  theorem radial_null_blind (q : ℝ → ℝ) (hqne : ∀ t, q t ≠ 0) (s : ℝ) :
 92267      ansatzNullContraction q (1 / q s) 1 0 0 s = 0 := by
 92268    rw [null_cone_ledger q hqne _ _ _ _ s]
 92269    ring
 92270  
 92271  /-- [KERNEL] ★★★ CLAUSIUS NO CONE INTEIRO ⟺ A EQUAÇÃO DE CAMPO: a
 92272      contabilidade δQ = TδS lida em TODAS as direções nulas (com o peso
 92273      transversal c²+d² — a área que o feixe carrega) equivale a
 92274      G₂₂ = T em toda parte. A forma iff do Raychaudhuri da família. -/
 92275  theorem full_cone_clausius_iff_field_equation (q : ℝ → ℝ)
 92276      (hqne : ∀ t, q t ≠ 0) (T : ℝ → ℝ) :
 92277      (∀ a b c d s : ℝ, (q s) ^ 2 * a ^ 2 = b ^ 2 + c ^ 2 + d ^ 2 →
 92278          ansatzNullContraction q a b c d s = (c ^ 2 + d ^ 2) * T s)
 92279        ↔ (∀ s, ansatzG22 q s = T s) := by
 92280    constructor
 92281    · intro h s
 92282      have hnull : (q s) ^ 2 * (1 / q s) ^ 2
 92283          = 0 ^ 2 + 1 ^ 2 + 0 ^ 2 := by
 92284        have hq := hqne s
 92285        have h1 : (q s) ^ 2 * (1 / q s) ^ 2 = 1 := by
 92286          field_simp
 92287        rw [h1]
 92288        norm_num
 92289      have h2 := h (1 / q s) 0 1 0 s hnull
 92290      rw [null_cone_ledger q hqne _ _ _ _ s] at h2
 92291      have h3 : (1 : ℝ) * ansatzG22 q s = 1 * T s := by
 92292        calc (1 : ℝ) * ansatzG22 q s
 92293            = ((1 : ℝ) ^ 2 + 0 ^ 2) * ansatzG22 q s := by ring
 92294          _ = ((1 : ℝ) ^ 2 + 0 ^ 2) * T s := h2
 92295          _ = 1 * T s := by ring
 92296      linarith [h3]
 92297    · intro h a b c d s _
 92298      rw [null_cone_ledger q hqne a b c d s, h s]
 92299  
 92300  /-! ## C — o contrato do 5º flip e o habitante -/
 92301  
 92302  /-- [DATA — O CONTRATO DO MESTRE CONTÍNUO] a solda contínua (g = EᵀηE,
 92303      o contrato do 4º flip) cujo potencial LIDO carrega a CURVATURA como
 92304      estrutura (a camada v108–v111) e recebe o insumo de CLAUSIUS no
 92305      cone nulo inteiro. A equação de campo NÃO é um campo do contrato —
 92306      ela EMERGE por teorema (`emergent_field_equation`). -/
 92307  structure EmergentEinsteinData where
 92308    solder : SolderFieldData
 92309    q : ℝ → ℝ
 92310    solder_reads : ∀ x, solder.g x
 92311      = Matrix.diagonal (fun i => if i = 0 then (q (x 1)) ^ 2 else -1)
 92312    q_ne : ∀ s, q s ≠ 0
 92313    q_diff : Differentiable ℝ q
 92314    q_dd : Differentiable ℝ (deriv q)
 92315    T : ℝ → ℝ
 92316    clausius_cone : ∀ a b c d s : ℝ,
 92317      (q s) ^ 2 * a ^ 2 = b ^ 2 + c ^ 2 + d ^ 2 →
 92318      ansatzNullContraction q a b c d s = (c ^ 2 + d ^ 2) * T s
 92319  
 92320  /-- [KERNEL] ★★★ A EQUAÇÃO EMERGE: em todo habitante do contrato, a
 92321      contabilidade de Clausius no cone FORÇA G₂₂ = T em toda parte —
 92322      o mestre contínuo sobre a solda, provado. -/
 92323  theorem emergent_field_equation (e : EmergentEinsteinData) (s : ℝ) :
 92324      ansatzG22 e.q s = e.T s :=
 92325    (full_cone_clausius_iff_field_equation e.q e.q_ne e.T).mp e.clausius_cone s
 92326  
 92327  /-- [KERNEL] ★★ o habitante: a solda cosh com a fonte constante que o
 92328      v111 resolveu (κ = 1; G₂₂ ≡ 1). -/
 92329  def theEmergentEinstein : EmergentEinsteinData where
 92330    solder := theCoshSolderData
 92331    q := coshProfile 1
 92332    solder_reads := theCoshSolder_reads
 92333    q_ne := coshProfile_ne_zero 1
 92334    q_diff := coshProfile_differentiable 1
 92335    q_dd := coshProfile_deriv_differentiable 1
 92336    T := fun _ => 1
 92337    clausius_cone := fun a b c d s _ => by
 92338      rw [null_cone_ledger (coshProfile 1) (coshProfile_ne_zero 1) a b c d s,
 92339        cosh_solves_field_equation 1 s]
 92340      norm_num
 92341  
 92342  /-- [KERNEL] ★ a coerência: a equação emergida do habitante É a equação
 92343      resolvida do v111 (G₂₂ = 1 = κ² com κ = 1). -/
 92344  theorem emergent_recovers_solved (s : ℝ) :
 92345      ansatzG22 theEmergentEinstein.q s = 1 := by
 92346    have h := emergent_field_equation theEmergentEinstein s
 92347    exact h
 92348  
 92349  /-- [KERNEL] ★ o habitante é genuinamente CURVO: R¹₀₀₁ < 0 em toda
 92350      parte (v111: fonte ⟹ curvatura, sem exceção de ponto). -/
 92351  theorem emergent_genuinely_curved :
 92352      ∃ s : ℝ, ansatzRiemann1001 theEmergentEinstein.q s ≠ 0 :=
 92353    ⟨0, ne_of_lt (source_implies_curvature 1 one_ne_zero 0)⟩
 92354  
 92355  /-- [KERNEL] ★★★ O QUINTO FLIP: o nome reservado do gate ganha termo —
 92356      o contrato do mestre contínuo habitado com a equação EMERGIDA,
 92357      curvatura genuína, volume lorentziano vivo e solda não-constante.
 92358      O VEREDITO NÃO SE MOVE: 5 formais < 6, e o selo só escala com a
 92359      física e com o dado (a emergência GERAL segue nomeada e aberta). -/
 92360  def qgStrongCertificate_einstein :
 92361      Σ' (e : EmergentEinsteinData),
 92362        (∀ s, ansatzG22 e.q s = e.T s)
 92363          ∧ (∃ s, ansatzRiemann1001 e.q s ≠ 0)
 92364          ∧ (∀ x, (e.solder.g x).det < 0)
 92365          ∧ (∃ x y : Fin 4 → ℝ, e.solder.g x ≠ e.solder.g y) :=
 92366    ⟨theEmergentEinstein,
 92367      emergent_field_equation theEmergentEinstein,
 92368      emergent_genuinely_curved,
 92369      theCoshSolderField_det_neg,
 92370      theCoshSolderField_nonconstant⟩
 92371  
 92372  end
 92373  
 92374  end TGLExt
 92375  ''',
 92376      "TGLExt/PoincareGroup.lean":
 92377  r'''import TGLExt.EmergentEinstein
 92378  
 92379  set_option autoImplicit false
 92380  set_option linter.unusedSectionVars false
 92381  set_option maxHeartbeats 1000000
 92382  
 92383  /-!
 92384  # O GRUPO DE POINCARÉ À MÃO: as dez direções em kernel
 92385    [TGLExt — v116, o incremento 37 do programa SemifiniteAnalysis]
 92386  
 92387  A parede da testemunha (v104/v112/v114) pede um grupo de POINCARÉ
 92388  genuíno agindo fibro-sensivelmente. A mathlib NÃO tem o grupo de
 92389  Lorentz — esta pedra o constrói À MÃO, pela relação definidora:
 92390  
 92391  * `LorentzGrp` = {Λ : M₄(ℝ) // Λᵀ η Λ = η} com instância de GRUPO
 92392    provada à mão (★ a inversa é η Λᵀ η — `mul_eq_one_comm` fecha o
 92393    lado direito; associatividade herdada das matrizes);
 92394  * ★ `lorentz_det_sq` — det Λ = ±1 (o quadrado é 1);
 92395  * ★★ `theBoost` — o boost hiperbólico B(χ) no plano (0,1), com
 92396    ★★★ `boost_add` — B(χ₁)·B(χ₂) = B(χ₁+χ₂): a ENGRENAGEM HIPERBÓLICA
 92397    do v113 elevada a LEI DE GRUPO em kernel (cosh_add/sinh_add), e
 92398    ★ `boost_ne_one` — χ ≠ 0 ⟹ B(χ) ≠ 1 (o subgrupo a um parâmetro é
 92399    genuíno);
 92400  * ★ `theParity` — a paridade P = diag(1,−1,1,1) com det = −1 (o
 92401    representante do setor desconexo — a direção que o flip do v114
 92402    antecipou);
 92403  * `PoincareGroup` = ℝ⁴ ⋊ O(1,3) com instância de GRUPO à mão
 92404    (translações + Lorentz: as DEZ direções);
 92405  * ★★ `poincare_faithful` — a ação afim em ℝ⁴ é FIEL: quem fixa todos
 92406    os pontos é a identidade — nenhuma das dez direções é cega.
 92407  
 92408  A pedra seguinte (PoincareWitness) põe este grupo para agir na REDE.
 92409  β jamais literal. Sem sorry, sem axiom.
 92410  -/
 92411  
 92412  namespace TGLExt
 92413  
 92414  open Matrix
 92415  
 92416  noncomputable section
 92417  
 92418  /-! ## A — o grupo de Lorentz pela relação definidora -/
 92419  
 92420  /-- a relação definidora: Λ preserva η. -/
 92421  def IsLorentz (A : Matrix (Fin 4) (Fin 4) ℝ) : Prop :=
 92422    Aᵀ * eta4 * A = eta4
 92423  
 92424  /-- O GRUPO DE LORENTZ O(1,3), à mão. -/
 92425  def LorentzGrp : Type :=
 92426    {A : Matrix (Fin 4) (Fin 4) ℝ // IsLorentz A}
 92427  
 92428  theorem eta4_mul_self : eta4 * eta4 = 1 := by
 92429    unfold eta4
 92430    rw [Matrix.diagonal_mul_diagonal]
 92431    have h : (Matrix.diagonal
 92432          (fun i => (![1, -1, -1, -1] : Fin 4 → ℝ) i * ![1, -1, -1, -1] i))
 92433        = Matrix.diagonal (1 : Fin 4 → ℝ) := by
 92434      congr 1
 92435      funext i
 92436      fin_cases i <;> norm_num
 92437    rw [h]
 92438    exact Matrix.diagonal_one
 92439  
 92440  theorem eta4_swallow (M : Matrix (Fin 4) (Fin 4) ℝ) :
 92441      eta4 * (eta4 * M) = M := by
 92442    rw [← Matrix.mul_assoc, eta4_mul_self, Matrix.one_mul]
 92443  
 92444  theorem isLorentz_one : IsLorentz 1 := by
 92445    unfold IsLorentz
 92446    rw [Matrix.transpose_one, Matrix.one_mul, Matrix.mul_one]
 92447  
 92448  theorem isLorentz_mul {A B : Matrix (Fin 4) (Fin 4) ℝ}
 92449      (hA : IsLorentz A) (hB : IsLorentz B) : IsLorentz (A * B) := by
 92450    unfold IsLorentz at *
 92451    rw [Matrix.transpose_mul]
 92452    calc Bᵀ * Aᵀ * eta4 * (A * B)
 92453        = Bᵀ * (Aᵀ * eta4 * A) * B := by
 92454          simp only [Matrix.mul_assoc]
 92455      _ = Bᵀ * eta4 * B := by rw [hA]
 92456      _ = eta4 := hB
 92457  
 92458  /-- a inversa de Lorentz: η Λᵀ η. -/
 92459  def lorentzInv (A : Matrix (Fin 4) (Fin 4) ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
 92460    eta4 * Aᵀ * eta4
 92461  
 92462  theorem lorentzInv_mul {A : Matrix (Fin 4) (Fin 4) ℝ}
 92463      (hA : IsLorentz A) : lorentzInv A * A = 1 := by
 92464    unfold lorentzInv
 92465    calc eta4 * Aᵀ * eta4 * A
 92466        = eta4 * (Aᵀ * eta4 * A) := by simp only [Matrix.mul_assoc]
 92467      _ = eta4 * eta4 := by rw [hA]
 92468      _ = 1 := eta4_mul_self
 92469  
 92470  theorem mul_lorentzInv {A : Matrix (Fin 4) (Fin 4) ℝ}
 92471      (hA : IsLorentz A) : A * lorentzInv A = 1 :=
 92472    mul_eq_one_comm.mp (lorentzInv_mul hA)
 92473  
 92474  /-- [KERNEL] ★ o outro lado da relação: Λ η Λᵀ = η (via a inversa). -/
 92475  theorem isLorentz_other_side {A : Matrix (Fin 4) (Fin 4) ℝ}
 92476      (hA : IsLorentz A) : A * eta4 * Aᵀ = eta4 := by
 92477    have h1 : A * lorentzInv A = 1 := mul_lorentzInv hA
 92478    unfold lorentzInv at h1
 92479    have h2 : A * (eta4 * Aᵀ * eta4) * eta4 = eta4 := by
 92480      rw [h1, Matrix.one_mul]
 92481    calc A * eta4 * Aᵀ
 92482        = A * (eta4 * Aᵀ * eta4) * eta4 := by
 92483          simp only [Matrix.mul_assoc, eta4_mul_self, Matrix.mul_one]
 92484      _ = eta4 := h2
 92485  
 92486  theorem isLorentz_inv {A : Matrix (Fin 4) (Fin 4) ℝ}
 92487      (hA : IsLorentz A) : IsLorentz (lorentzInv A) := by
 92488    unfold IsLorentz lorentzInv
 92489    have htr : (eta4 * Aᵀ * eta4)ᵀ = eta4 * A * eta4 := by
 92490      rw [Matrix.transpose_mul, Matrix.transpose_mul,
 92491        Matrix.transpose_transpose, eta4_symm]
 92492      simp only [Matrix.mul_assoc]
 92493    rw [htr]
 92494    have hmid : A * eta4 * Aᵀ = eta4 := isLorentz_other_side hA
 92495    calc eta4 * A * eta4 * eta4 * (eta4 * Aᵀ * eta4)
 92496        = eta4 * (A * eta4 * Aᵀ) * eta4 := by
 92497          simp only [Matrix.mul_assoc]
 92498          rw [eta4_swallow]
 92499      _ = eta4 * eta4 * eta4 := by rw [hmid]
 92500      _ = eta4 := by rw [eta4_mul_self, Matrix.one_mul]
 92501  
 92502  instance : One LorentzGrp := ⟨⟨1, isLorentz_one⟩⟩
 92503  instance : Mul LorentzGrp :=
 92504    ⟨fun A B => ⟨A.1 * B.1, isLorentz_mul A.2 B.2⟩⟩
 92505  instance : Inv LorentzGrp :=
 92506    ⟨fun A => ⟨lorentzInv A.1, isLorentz_inv A.2⟩⟩
 92507  
 92508  /-- [KERNEL] ★★ O(1,3) é um GRUPO — provado à mão. -/
 92509  instance : Group LorentzGrp where
 92510    mul_assoc a b c := Subtype.ext (Matrix.mul_assoc _ _ _)
 92511    one_mul a := Subtype.ext (Matrix.one_mul _)
 92512    mul_one a := Subtype.ext (Matrix.mul_one _)
 92513    inv_mul_cancel a := Subtype.ext (lorentzInv_mul a.2)
 92514  
 92515  theorem lorentzGrp_mul_val (A B : LorentzGrp) :
 92516      (A * B).1 = A.1 * B.1 := rfl
 92517  
 92518  theorem lorentzGrp_one_val : (1 : LorentzGrp).1 = 1 := rfl
 92519  
 92520  /-- [KERNEL] ★ det Λ = ±1: o quadrado do determinante é 1. -/
 92521  theorem lorentz_det_sq (A : LorentzGrp) : A.1.det ^ 2 = 1 := by
 92522    have h := congrArg Matrix.det A.2
 92523    rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, eta4_det] at h
 92524    nlinarith [h]
 92525  
 92526  /-! ## B — o boost: a engrenagem hiperbólica como lei de grupo -/
 92527  
 92528  /-- a matriz do boost no plano (0,1). -/
 92529  def boostMat (χ : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
 92530    Matrix.of ![![Real.cosh χ, Real.sinh χ, 0, 0],
 92531                ![Real.sinh χ, Real.cosh χ, 0, 0],
 92532                ![0, 0, 1, 0],
 92533                ![0, 0, 0, 1]]
 92534  
 92535  theorem boostMat_isLorentz (χ : ℝ) : IsLorentz (boostMat χ) := by
 92536    unfold IsLorentz boostMat eta4
 92537    ext i j
 92538    fin_cases i <;> fin_cases j <;>
 92539      simp [Matrix.mul_apply, Fin.sum_univ_four, Matrix.diagonal_apply,
 92540        Matrix.transpose_apply] <;>
 92541      nlinarith [Real.cosh_sq_sub_sinh_sq χ]
 92542  
 92543  /-- O BOOST como elemento do grupo. -/
 92544  def theBoost (χ : ℝ) : LorentzGrp := ⟨boostMat χ, boostMat_isLorentz χ⟩
 92545  
 92546  /-- [KERNEL] ★★★ A ENGRENAGEM HIPERBÓLICA É LEI DE GRUPO:
 92547      B(χ₁)·B(χ₂) = B(χ₁+χ₂) — a rapidez ADICIONA (cosh_add/sinh_add);
 92548      o postulado de leitura do v113 virou teorema de composição. -/
 92549  theorem theBoost_add (χ₁ χ₂ : ℝ) :
 92550      theBoost χ₁ * theBoost χ₂ = theBoost (χ₁ + χ₂) := by
 92551    apply Subtype.ext
 92552    show boostMat χ₁ * boostMat χ₂ = boostMat (χ₁ + χ₂)
 92553    unfold boostMat
 92554    ext i j
 92555    fin_cases i <;> fin_cases j <;>
 92556      simp [Matrix.mul_apply, Fin.sum_univ_four, Real.cosh_add,
 92557        Real.sinh_add] <;>
 92558      ring
 92559  
 92560  /-- [KERNEL] ★ o subgrupo a um parâmetro é GENUÍNO: χ ≠ 0 ⟹ B(χ) ≠ 1
 92561      (a entrada (0,1) é sinh χ ≠ 0). -/
 92562  theorem boost_ne_one (χ : ℝ) (hχ : χ ≠ 0) : theBoost χ ≠ 1 := by
 92563    intro h
 92564    have h01 := congrArg (fun A : LorentzGrp => A.1 0 1) h
 92565    have hb : (theBoost χ).1 0 1 = Real.sinh χ := by
 92566      unfold theBoost boostMat
 92567      simp
 92568    have ho : (1 : LorentzGrp).1 0 1 = 0 := by
 92569      rw [lorentzGrp_one_val]
 92570      simp
 92571    rw [hb, ho] at h01
 92572    exact (Real.sinh_ne_zero.mpr hχ) h01
 92573  
 92574  /-! ## C — a paridade: o setor desconexo -/
 92575  
 92576  /-- o vetor da paridade espacial-1: (1,−1,1,1). -/
 92577  def parityVec : Fin 4 → ℝ := fun i => if i = 1 then -1 else 1
 92578  
 92579  /-- a matriz da paridade espacial-1: P = diag(1,−1,1,1). -/
 92580  def parityMat : Matrix (Fin 4) (Fin 4) ℝ :=
 92581    Matrix.diagonal parityVec
 92582  
 92583  theorem parityMat_isLorentz : IsLorentz parityMat := by
 92584    unfold IsLorentz parityMat eta4
 92585    rw [Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal,
 92586      Matrix.diagonal_mul_diagonal]
 92587    congr 1
 92588    funext i
 92589    fin_cases i <;> simp [parityVec]
 92590  
 92591  /-- A PARIDADE como elemento do grupo. -/
 92592  def theParity : LorentzGrp := ⟨parityMat, parityMat_isLorentz⟩
 92593  
 92594  /-- [KERNEL] ★ det P = −1: a paridade mora no setor DESCONEXO. -/
 92595  theorem parity_det : theParity.1.det = -1 := by
 92596    show parityMat.det = -1
 92597    unfold parityMat
 92598    rw [Matrix.det_diagonal, Fin.prod_univ_four]
 92599    simp [parityVec]
 92600  
 92601  /-- [KERNEL] ★ a paridade não é a identidade (entrada (1,1)). -/
 92602  theorem parity_ne_one : theParity ≠ 1 := by
 92603    intro h
````
