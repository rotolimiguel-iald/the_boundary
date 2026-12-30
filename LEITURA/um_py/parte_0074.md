<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 74 de 542 · reading edition, part 74 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 97.478 a 99.041 do um.py; bytes [5902200, 5971191) da fonte (o original exato desta faixa: `curl -L -r 5902200-5971190 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0073.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0075.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0074.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 97478  
 97479  theorem tof_towerStep (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97480      tof P (N + 1) (towerStep a) = tof P N a := by
 97481    apply Quotient.sound
 97482    refine ⟨N + 1, le_rfl, Nat.le_succ N, ?_⟩
 97483    rw [tPush_self, tPush_succ le_rfl (Nat.le_succ N), tPush_self]
 97484  
 97485  theorem tof_tPush {N M : ℕ} (h : N ≤ M)
 97486      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97487      tof P M (tPush h a) = tof P N a := by
 97488    apply Quotient.sound
 97489    exact ⟨M, le_rfl, h, by rw [tPush_self]⟩
 97490  
 97491  theorem exists_tof (x : TowerPre P) :
 97492      ∃ (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ), tof P N a = x := by
 97493    obtain ⟨⟨N, a⟩, rfl⟩ := Quotient.exists_rep x
 97494    exact ⟨N, a, rfl⟩
 97495  
 97496  theorem tof_eq_iff {N M : ℕ} {K : ℕ} (hN : N ≤ K) (hM : M ≤ K)
 97497      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 97498      (b : Matrix (chainIdx M) (chainIdx M) ℂ) :
 97499      tof P N a = tof P M b ↔ tPush hN a = tPush hM b := by
 97500    constructor
 97501    · intro h
 97502      exact (towerEqv_iff hN hM).mp (Quotient.exact h)
 97503    · intro h
 97504      exact Quotient.sound ((towerEqv_iff hN hM).mpr h)
 97505  
 97506  /-! ## E — as operações do colimite -/
 97507  
 97508  instance : Add (TowerPre P) :=
 97509    ⟨Quotient.map₂
 97510      (fun x y => ⟨x.1 ⊔ y.1, tPush le_sup_left x.2 + tPush le_sup_right y.2⟩)
 97511      (by
 97512        rintro x x' hx y y' hy
 97513        have hK : (x.1 ⊔ y.1) ≤ (x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1) := le_sup_left
 97514        have hK' : (x'.1 ⊔ y'.1) ≤ (x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1) := le_sup_right
 97515        have ex := (towerEqv_iff (x := x) (y := x')
 97516          (K := (x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1))
 97517          (le_sup_left.trans hK) (le_sup_left.trans hK')).mp hx
 97518        have ey := (towerEqv_iff (x := y) (y := y')
 97519          (K := (x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1))
 97520          (le_sup_right.trans hK) (le_sup_right.trans hK')).mp hy
 97521        refine (towerEqv_iff hK hK').mpr ?_
 97522        show tPush hK (tPush le_sup_left x.2 + tPush le_sup_right y.2)
 97523          = tPush hK' (tPush le_sup_left x'.2 + tPush le_sup_right y'.2)
 97524        rw [tPush_add, tPush_add, tPush_trans, tPush_trans, tPush_trans,
 97525          tPush_trans, ex, ey])⟩
 97526  
 97527  instance : Neg (TowerPre P) :=
 97528    ⟨Quotient.map (fun x => ⟨x.1, -x.2⟩)
 97529      (by
 97530        rintro x x' hx
 97531        obtain ⟨K, h1, h2, e⟩ := hx
 97532        exact ⟨K, h1, h2, by rw [tPush_neg, tPush_neg, e]⟩)⟩
 97533  
 97534  instance : Zero (TowerPre P) := ⟨tof P 0 0⟩
 97535  
 97536  instance : SMul ℂ (TowerPre P) :=
 97537    ⟨fun c => Quotient.map (fun x => ⟨x.1, c • x.2⟩)
 97538      (by
 97539        rintro x x' hx
 97540        obtain ⟨K, h1, h2, e⟩ := hx
 97541        exact ⟨K, h1, h2, by rw [tPush_smul, tPush_smul, e]⟩)⟩
 97542  
 97543  theorem tof_add_hetero (N M : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 97544      (b : Matrix (chainIdx M) (chainIdx M) ℂ) :
 97545      tof P N a + tof P M b
 97546        = tof P (N ⊔ M) (tPush le_sup_left a + tPush le_sup_right b) := rfl
 97547  
 97548  theorem tof_neg (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97549      - tof P N a = tof P N (-a) := rfl
 97550  
 97551  theorem tof_smul (c : ℂ) (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97552      c • tof P N a = tof P N (c • a) := rfl
 97553  
 97554  theorem tof_zero (N : ℕ) : tof P N 0 = (0 : TowerPre P) := by
 97555    show tof P N 0 = tof P 0 0
 97556    rw [tof_eq_iff (le_refl N) (Nat.zero_le N)]
 97557    rw [tPush_zero, tPush_zero]
 97558  
 97559  /-- a soma em QUALQUER andar comum. -/
 97560  theorem tof_add_at {N M K : ℕ} (hN : N ≤ K) (hM : M ≤ K)
 97561      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 97562      (b : Matrix (chainIdx M) (chainIdx M) ℂ) :
 97563      tof P N a + tof P M b = tof P K (tPush hN a + tPush hM b) := by
 97564    rw [tof_add_hetero]
 97565    have hs : N ⊔ M ≤ (N ⊔ M) ⊔ K := le_sup_left
 97566    have hk : K ≤ (N ⊔ M) ⊔ K := le_sup_right
 97567    rw [tof_eq_iff hs hk]
 97568    rw [tPush_add, tPush_add, tPush_trans, tPush_trans, tPush_trans, tPush_trans]
 97569  
 97570  theorem tof_add_same (N : ℕ) (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97571      tof P N a + tof P N b = tof P N (a + b) := by
 97572    rw [tof_add_at (le_refl N) (le_refl N), tPush_self, tPush_self]
 97573  
 97574  instance : AddCommGroup (TowerPre P) where
 97575    add := (· + ·)
 97576    add_assoc := by
 97577      intro x y z
 97578      obtain ⟨Nx, a, rfl⟩ := exists_tof x
 97579      obtain ⟨Ny, b, rfl⟩ := exists_tof y
 97580      obtain ⟨Nz, c, rfl⟩ := exists_tof z
 97581      have hx : Nx ≤ Nx ⊔ Ny ⊔ Nz := le_sup_left.trans le_sup_left
 97582      have hy : Ny ≤ Nx ⊔ Ny ⊔ Nz := le_sup_right.trans le_sup_left
 97583      have hz : Nz ≤ Nx ⊔ Ny ⊔ Nz := le_sup_right
 97584      have hK : Nx ⊔ Ny ⊔ Nz ≤ Nx ⊔ Ny ⊔ Nz := le_rfl
 97585      rw [tof_add_at hx hy, tof_add_at hK hz, tof_add_at hy hz,
 97586        tof_add_at hx hK, tPush_self, tPush_self, add_assoc]
 97587    zero := 0
 97588    zero_add := by
 97589      intro x
 97590      obtain ⟨N, a, rfl⟩ := exists_tof x
 97591      show (tof P 0 0) + tof P N a = tof P N a
 97592      rw [tof_add_at (Nat.zero_le N) (le_refl N), tPush_zero, tPush_self,
 97593        zero_add]
 97594    add_zero := by
 97595      intro x
 97596      obtain ⟨N, a, rfl⟩ := exists_tof x
 97597      show tof P N a + (tof P 0 0) = tof P N a
 97598      rw [tof_add_at (le_refl N) (Nat.zero_le N), tPush_zero, tPush_self,
 97599        add_zero]
 97600    nsmul := nsmulRec
 97601    neg := Neg.neg
 97602    zsmul := zsmulRec
 97603    neg_add_cancel := by
 97604      intro x
 97605      obtain ⟨N, a, rfl⟩ := exists_tof x
 97606      rw [tof_neg, tof_add_same, neg_add_cancel, tof_zero]
 97607    add_comm := by
 97608      intro x y
 97609      obtain ⟨Nx, a, rfl⟩ := exists_tof x
 97610      obtain ⟨Ny, b, rfl⟩ := exists_tof y
 97611      have hx : Nx ≤ Nx ⊔ Ny := le_sup_left
 97612      have hy : Ny ≤ Nx ⊔ Ny := le_sup_right
 97613      rw [tof_add_at hx hy, tof_add_at hy hx, add_comm]
 97614  
 97615  instance : Module ℂ (TowerPre P) where
 97616    one_smul := by
 97617      intro x
 97618      obtain ⟨N, a, rfl⟩ := exists_tof x
 97619      rw [tof_smul, one_smul]
 97620    mul_smul := by
 97621      intro c d x
 97622      obtain ⟨N, a, rfl⟩ := exists_tof x
 97623      rw [tof_smul, tof_smul, tof_smul, mul_smul]
 97624    smul_zero := by
 97625      intro c
 97626      show c • (tof P 0 0) = tof P 0 0
 97627      rw [tof_smul, smul_zero]
 97628    smul_add := by
 97629      intro c x y
 97630      obtain ⟨Nx, a, rfl⟩ := exists_tof x
 97631      obtain ⟨Ny, b, rfl⟩ := exists_tof y
 97632      have hx : Nx ≤ Nx ⊔ Ny := le_sup_left
 97633      have hy : Ny ≤ Nx ⊔ Ny := le_sup_right
 97634      rw [tof_add_at hx hy, tof_smul, tof_smul, tof_smul, tof_add_at hx hy,
 97635        tPush_smul, tPush_smul, smul_add]
 97636    add_smul := by
 97637      intro c d x
 97638      obtain ⟨N, a, rfl⟩ := exists_tof x
 97639      rw [tof_smul, tof_smul, tof_smul, tof_add_same, add_smul]
 97640    zero_smul := by
 97641      intro x
 97642      obtain ⟨N, a, rfl⟩ := exists_tof x
 97643      rw [tof_smul, zero_smul, tof_zero]
 97644  
 97645  /-! ## F — o produto interno desce ao colimite -/
 97646  
 97647  /-- o produto interno do colimite (andar comum mínimo). -/
 97648  def innerPre (P : SiteProfile) : TowerPre P → TowerPre P → ℂ :=
 97649    Quotient.lift₂
 97650      (fun x y => tInner P (x.1 ⊔ y.1) (tPush le_sup_left x.2)
 97651        (tPush le_sup_right y.2))
 97652      (by
 97653        rintro x y x' y' hx hy
 97654        have h1 : x.1 ≤ (x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1) := le_sup_left.trans le_sup_left
 97655        have h2 : y.1 ≤ (x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1) := le_sup_right.trans le_sup_left
 97656        have h3 : x'.1 ≤ (x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1) := le_sup_left.trans le_sup_right
 97657        have h4 : y'.1 ≤ (x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1) := le_sup_right.trans le_sup_right
 97658        have ex := (towerEqv_iff h1 h3).mp hx
 97659        have ey := (towerEqv_iff h2 h4).mp hy
 97660        calc tInner P (x.1 ⊔ y.1) (tPush le_sup_left x.2) (tPush le_sup_right y.2)
 97661            = tInner P ((x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1))
 97662                (tPush le_sup_left (tPush le_sup_left x.2))
 97663                (tPush le_sup_left (tPush le_sup_right y.2)) :=
 97664              (tInner_tPush P le_sup_left _ _).symm
 97665          _ = tInner P ((x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1)) (tPush h1 x.2)
 97666                (tPush h2 y.2) := by rw [tPush_trans, tPush_trans]
 97667          _ = tInner P ((x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1)) (tPush h3 x'.2)
 97668                (tPush h4 y'.2) := by rw [ex, ey]
 97669          _ = tInner P ((x.1 ⊔ y.1) ⊔ (x'.1 ⊔ y'.1))
 97670                (tPush le_sup_right (tPush le_sup_left x'.2))
 97671                (tPush le_sup_right (tPush le_sup_right y'.2)) := by
 97672              rw [tPush_trans, tPush_trans]
 97673          _ = tInner P (x'.1 ⊔ y'.1) (tPush le_sup_left x'.2)
 97674                (tPush le_sup_right y'.2) := tInner_tPush P le_sup_right _ _)
 97675  
 97676  /-- o produto interno em QUALQUER andar comum. -/
 97677  theorem innerPre_tof_at {N M K : ℕ} (hN : N ≤ K) (hM : M ≤ K)
 97678      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 97679      (b : Matrix (chainIdx M) (chainIdx M) ℂ) :
 97680      innerPre P (tof P N a) (tof P M b)
 97681        = tInner P K (tPush hN a) (tPush hM b) := by
 97682    show tInner P (N ⊔ M) (tPush le_sup_left a) (tPush le_sup_right b)
 97683      = tInner P K (tPush hN a) (tPush hM b)
 97684    calc tInner P (N ⊔ M) (tPush le_sup_left a) (tPush le_sup_right b)
 97685        = tInner P ((N ⊔ M) ⊔ K)
 97686            (tPush le_sup_left (tPush le_sup_left a))
 97687            (tPush le_sup_left (tPush le_sup_right b)) :=
 97688          (tInner_tPush P le_sup_left _ _).symm
 97689      _ = tInner P ((N ⊔ M) ⊔ K)
 97690            (tPush le_sup_right (tPush hN a))
 97691            (tPush le_sup_right (tPush hM b)) := by
 97692          rw [tPush_trans, tPush_trans, tPush_trans, tPush_trans]
 97693      _ = tInner P K (tPush hN a) (tPush hM b) := tInner_tPush P le_sup_right _ _
 97694  
 97695  theorem innerPre_tof_same (N : ℕ)
 97696      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97697      innerPre P (tof P N a) (tof P N b) = tInner P N a b := by
 97698    rw [innerPre_tof_at (le_refl N) (le_refl N), tPush_self, tPush_self]
 97699  
 97700  instance : Inner ℂ (TowerPre P) := ⟨innerPre P⟩
 97701  
 97702  theorem towerPre_inner_def (x y : TowerPre P) :
 97703      (inner ℂ x y : ℂ) = innerPre P x y := rfl
 97704  
 97705  /-- ★★★ O CORE PRÉ-HILBERT DO COLIMITE (o molde GNS da mathlib). -/
 97706  @[reducible] def towerPreCore (P : SiteProfile) :
 97707      PreInnerProductSpace.Core ℂ (TowerPre P) where
 97708    inner := innerPre P
 97709    conj_inner_symm := by
 97710      intro x y
 97711      obtain ⟨N, a, rfl⟩ := exists_tof x
 97712      obtain ⟨M, b, rfl⟩ := exists_tof y
 97713      show conj (innerPre P (tof P M b) (tof P N a))
 97714        = innerPre P (tof P N a) (tof P M b)
 97715      have hN : N ≤ N ⊔ M := le_sup_left
 97716      have hM : M ≤ N ⊔ M := le_sup_right
 97717      rw [innerPre_tof_at hM hN, innerPre_tof_at hN hM, tInner_conj_symm]
 97718    re_inner_nonneg := by
 97719      intro x
 97720      obtain ⟨N, a, rfl⟩ := exists_tof x
 97721      show 0 ≤ (innerPre P (tof P N a) (tof P N a)).re
 97722      rw [innerPre_tof_same]
 97723      exact tInner_self_nonneg P N a
 97724    add_left := by
 97725      intro x y z
 97726      obtain ⟨Nx, a, rfl⟩ := exists_tof x
 97727      obtain ⟨Ny, b, rfl⟩ := exists_tof y
 97728      obtain ⟨Nz, c, rfl⟩ := exists_tof z
 97729      have hx : Nx ≤ Nx ⊔ Ny ⊔ Nz := le_sup_left.trans le_sup_left
 97730      have hy : Ny ≤ Nx ⊔ Ny ⊔ Nz := le_sup_right.trans le_sup_left
 97731      have hz : Nz ≤ Nx ⊔ Ny ⊔ Nz := le_sup_right
 97732      show innerPre P (tof P Nx a + tof P Ny b) (tof P Nz c)
 97733        = innerPre P (tof P Nx a) (tof P Nz c)
 97734          + innerPre P (tof P Ny b) (tof P Nz c)
 97735      rw [tof_add_at hx hy, innerPre_tof_at le_rfl hz, tPush_self,
 97736        innerPre_tof_at hx hz, innerPre_tof_at hy hz, tInner_add_left]
 97737    smul_left := by
 97738      intro x y r
 97739      obtain ⟨N, a, rfl⟩ := exists_tof x
 97740      obtain ⟨M, b, rfl⟩ := exists_tof y
 97741      have hN : N ≤ N ⊔ M := le_sup_left
 97742      have hM : M ≤ N ⊔ M := le_sup_right
 97743      show innerPre P (r • tof P N a) (tof P M b)
 97744        = conj r * innerPre P (tof P N a) (tof P M b)
 97745      rw [tof_smul, innerPre_tof_at hN hM, innerPre_tof_at hN hM, tPush_smul,
 97746        tInner_smul_left]
 97747  
 97748  noncomputable instance : SeminormedAddCommGroup (TowerPre P) :=
 97749    InnerProductSpace.Core.toSeminormedAddCommGroup (c := towerPreCore P)
 97750  
 97751  noncomputable instance : InnerProductSpace ℂ (TowerPre P) :=
 97752    InnerProductSpace.ofCore (towerPreCore P)
 97753  
 97754  /-! ## G — a DEFINITUDE do colimite e o vetor Ω -/
 97755  
 97756  /-- ★★★ A PEDRA 83: A FORMA É DEFINIDA NO COLIMITE INTEIRO — pesos positivos
 97757      em todo andar ⟹ o radical GNS é ZERO. O quociente da pedra 78 é trivial
 97758      aqui: o colimite JÁ é o pré-Hilbert genuíno. -/
 97759  theorem towerPre_definite (x : TowerPre P)
 97760      (h : innerPre P x x = 0) : x = 0 := by
 97761    obtain ⟨N, a, rfl⟩ := exists_tof x
 97762    rw [innerPre_tof_same] at h
 97763    rw [tInner_self_definite P N h, tof_zero]
 97764  
 97765  /-- Ω = [1]: o vetor do Nome no colimite. -/
 97766  def towerOmega (P : SiteProfile) : TowerPre P := tof P 0 1
 97767  
 97768  theorem towerOmega_inner_self :
 97769      innerPre P (towerOmega P) (towerOmega P) = 1 := by
 97770    unfold towerOmega
 97771    rw [innerPre_tof_same]
 97772    unfold tInner
 97773    rw [conjTranspose_one, one_mul, tState_one]
 97774  
 97775  /-- Ω é unitário e o colimite habitado: o pré-Hilbert do fator está pronto
 97776      para o completamento (pedra 84). -/
 97777  theorem towerOmega_norm_sq :
 97778      (innerPre P (towerOmega P) (towerOmega P)).re = 1 := by
 97779    rw [towerOmega_inner_self]
 97780    rfl
 97781  
 97782  end
 97783  
 97784  end TGLExt
 97785  ''',
 97786      "TGLExt/TowerHilbert.lean":
 97787  r'''import TGLExt.TowerDefinite
 97788  import Mathlib.Analysis.InnerProductSpace.Completion
 97789  
 97790  set_option autoImplicit false
 97791  set_option linter.unusedSectionVars false
 97792  set_option maxHeartbeats 1000000
 97793  
 97794  /-!
 97795  # A PEDRA 84 — TowerHilbert: o completamento H_φ — o ESPAÇO do fator existe
 97796    [TGLExt — v131, Bloco A do PLANO_ULTIMA_FLAG, pedra 2 de 5]
 97797  
 97798  A pedra 83 deu o pré-Hilbert do colimite. Esta pedra toma o COMPLETAMENTO:
 97799  
 97800  * `TowerHilbert P := UniformSpace.Completion (TowerPre P)` — H_φ, com as
 97801    instâncias da mathlib: `NormedAddCommGroup` + `InnerProductSpace ℂ` +
 97802    `CompleteSpace` — UM ESPAÇO DE HILBERT GENUÍNO. O completamento fraco
 97803    deixou de ser não-enunciável: ele está AQUI, como termo;
 97804  * `hOmega` — Ω = [1] no completamento; ★ `hOmega_inner_self` — ⟪Ω,Ω⟫ = 1;
 97805    ★ `hOmega_norm` — ‖Ω‖ = 1: o vetor do Nome é unitário em H_φ;
 97806  * ★★ `towerPre_denseRange` — a torre é DENSA em H_φ (por construção do
 97807    completamento): todo vetor do espaço do fator é limite de andares finitos.
 97808  
 97809  O QUE RESTA (pedras 85–87): a ação π estendida a B(H_φ), o objeto
 97810  M_TGL = (π(torre))'' e a assinatura no limite. β jamais literal.
 97811  Sem sorry, sem axiom.
 97812  -/
 97813  
 97814  namespace TGLExt
 97815  
 97816  open UniformSpace
 97817  
 97818  noncomputable section
 97819  
 97820  /-- ★★★ H_φ: o espaço de Hilbert do fator — o completamento do colimite
 97821      da torre. As instâncias (normado, produto interno, completo) vêm da
 97822      mathlib: o espaço EXISTE como termo. -/
 97823  abbrev TowerHilbert (P : SiteProfile) : Type := Completion (TowerPre P)
 97824  
 97825  variable {P : SiteProfile}
 97826  
 97827  /-- Ω em H_φ: a imagem do vetor do Nome. -/
 97828  def hOmega (P : SiteProfile) : TowerHilbert P :=
 97829    (towerOmega P : TowerPre P)
 97830  
 97831  /-- [KERNEL] ★ ⟪Ω,Ω⟫ = 1 em H_φ (o produto interno estende o da torre). -/
 97832  theorem hOmega_inner_self :
 97833      inner ℂ (hOmega P) (hOmega P) = (1 : ℂ) := by
 97834    unfold hOmega
 97835    rw [Completion.inner_coe]
 97836    exact towerOmega_inner_self
 97837  
 97838  /-- [KERNEL] ★ ‖Ω‖ = 1: o vetor do Nome é unitário no espaço do fator. -/
 97839  theorem hOmega_norm : ‖hOmega P‖ = 1 := by
 97840    have h2 : ‖hOmega P‖ ^ 2 = 1 := by
 97841      rw [norm_sq_eq_re_inner (𝕜 := ℂ) (hOmega P), hOmega_inner_self]
 97842      rfl
 97843    have hnn : 0 ≤ ‖hOmega P‖ := norm_nonneg _
 97844    nlinarith [h2, hnn]
 97845  
 97846  /-- [KERNEL] ★★ A TORRE É DENSA EM H_φ: todo vetor do espaço do fator é
 97847      limite de vetores de andar finito — o completamento é do colimite. -/
 97848  theorem towerPre_denseRange :
 97849      DenseRange ((↑) : TowerPre P → TowerHilbert P) :=
 97850    Completion.denseRange_coe
 97851  
 97852  /-- [KERNEL] ★ H_φ é COMPLETO (Hilbert): a instância existe como termo. -/
 97853  theorem towerHilbert_complete : CompleteSpace (TowerHilbert P) :=
 97854    inferInstance
 97855  
 97856  end
 97857  
 97858  end TGLExt
 97859  ''',
 97860      "TGLExt/TowerAction.lean":
 97861  r'''import TGLExt.TowerHilbert
 97862  import Mathlib.Analysis.InnerProductSpace.Adjoint
 97863  import Mathlib.Topology.Algebra.LinearMapCompletion
 97864  
 97865  set_option autoImplicit false
 97866  set_option linter.unusedSectionVars false
 97867  set_option linter.unusedVariables false
 97868  set_option maxHeartbeats 1000000
 97869  
 97870  /-!
 97871  # A PEDRA 85 — TowerAction: a torre AGE em B(H_φ) — π estendida, Ω cíclico
 97872    [TGLExt — v131, Bloco A do PLANO_ULTIMA_FLAG, pedra 3 de 5]
 97873  
 97874  A pedra 84 deu o Hilbert H_φ. Esta pedra dá a REPRESENTAÇÃO: cada elemento
 97875  x da torre age em H_φ como operador LIMITADO, e Ω é CÍCLICO:
 97876  
 97877  * ★★ `lmul_bound_push` — O BOUND UNIFORME DE FROBENIUS: a multiplicação à
 97878    esquerda por x (empurrado a QUALQUER andar) é limitada pela constante
 97879    ‖x‖²_F do andar ORIGINAL — provado por indução de FATIAMENTO
 97880    (`tInner_self_slice`: a norma do andar M+1 é a soma pesada das normas das
 97881    fatias do andar M; `cSlice_towerStep_mul`: a fatia da ação de x⊗1 é a
 97882    ação de x na fatia) — o passo que faz a constante NÃO crescer;
 97883  * ★★ `lmulCLM` — a multiplicação à esquerda como operador CONTÍNUO no
 97884    pré-Hilbert (`LinearMap.mkContinuous`);
 97885  * ★★★ `towerPi` — A REPRESENTAÇÃO: π(x) ∈ B(H_φ) por extensão ao
 97886    completamento (`ContinuousLinearMap.completion`); com
 97887    `towerPi_compat` (π(empurrado) = π — a UNIÃO é dirigida),
 97888    `towerPi_one` (π(1) = 1), `towerPi_mul` (π(xy) = π(x)π(y)),
 97889    ★★★ `towerPi_star` (π(x†) = π(x)* — a representação é ESTRELADA:
 97890    o adjunto de Hilbert realiza a estrela da torre);
 97891  * ★★★ `towerPi_omega` (π(x)Ω = [x]) e `towerPi_orbit_dense` — Ω É CÍCLICO:
 97892    a órbita da torre sobre Ω é DENSA em H_φ — o vetor do Nome gera o espaço.
 97893  
 97894  O QUE RESTA (pedras 86–87): o objeto M_TGL = (π(torre))'' e a assinatura.
 97895  β jamais literal. Sem sorry, sem axiom.
 97896  -/
 97897  
 97898  namespace TGLExt
 97899  
 97900  open Kronecker Matrix UniformSpace
 97901  open scoped ComplexConjugate
 97902  
 97903  noncomputable section
 97904  
 97905  variable {P : SiteProfile}
 97906  
 97907  /-! ## A — a norma de Frobenius e a desigualdade de Cauchy–Schwarz por linha -/
 97908  
 97909  /-- a norma de Frobenius ao quadrado. -/
 97910  def frobSq {N : ℕ} (x : Matrix (chainIdx N) (chainIdx N) ℂ) : ℝ :=
 97911    ∑ j, ∑ i, Complex.normSq (x j i)
 97912  
 97913  theorem frobSq_nonneg {N : ℕ} (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97914      0 ≤ frobSq x := by
 97915    apply Finset.sum_nonneg
 97916    intro j _
 97917    apply Finset.sum_nonneg
 97918    intro i _
 97919    exact Complex.normSq_nonneg _
 97920  
 97921  /-- Cauchy–Schwarz por linha: |Σ f·g|² ≤ (Σ|f|²)(Σ|g|²). -/
 97922  theorem normSq_sum_mul_le {ι : Type} [Fintype ι] (f g : ι → ℂ) :
 97923      Complex.normSq (∑ i, f i * g i)
 97924        ≤ (∑ i, Complex.normSq (f i)) * (∑ i, Complex.normSq (g i)) := by
 97925    have h1 : ‖∑ i, f i * g i‖ ≤ ∑ i, ‖f i‖ * ‖g i‖ := by
 97926      refine (norm_sum_le _ _).trans (le_of_eq ?_)
 97927      refine Finset.sum_congr rfl fun i _ => ?_
 97928      exact norm_mul _ _
 97929    have h2 : (∑ i, ‖f i‖ * ‖g i‖) ^ 2
 97930        ≤ (∑ i, ‖f i‖ ^ 2) * (∑ i, ‖g i‖ ^ 2) :=
 97931      Finset.sum_mul_sq_le_sq_mul_sq _ _ _
 97932    have h3 : ‖∑ i, f i * g i‖ ^ 2 ≤ (∑ i, ‖f i‖ ^ 2) * (∑ i, ‖g i‖ ^ 2) := by
 97933      have hnn : (0 : ℝ) ≤ ∑ i, ‖f i‖ * ‖g i‖ := by
 97934        apply Finset.sum_nonneg
 97935        intro i _
 97936        exact mul_nonneg (norm_nonneg _) (norm_nonneg _)
 97937      calc ‖∑ i, f i * g i‖ ^ 2 ≤ (∑ i, ‖f i‖ * ‖g i‖) ^ 2 := by
 97938            apply pow_le_pow_left₀ (norm_nonneg _) h1
 97939        _ ≤ _ := h2
 97940    calc Complex.normSq (∑ i, f i * g i) = ‖∑ i, f i * g i‖ ^ 2 :=
 97941          Complex.normSq_eq_norm_sq _
 97942      _ ≤ (∑ i, ‖f i‖ ^ 2) * (∑ i, ‖g i‖ ^ 2) := h3
 97943      _ = (∑ i, Complex.normSq (f i)) * (∑ i, Complex.normSq (g i)) := by
 97944          rw [Finset.sum_congr rfl (fun i _ => (Complex.normSq_eq_norm_sq (f i)).symm),
 97945            Finset.sum_congr rfl (fun i _ => (Complex.normSq_eq_norm_sq (g i)).symm)]
 97946  
 97947  /-! ## B — o bound do andar-base -/
 97948  
 97949  /-- [KERNEL] ★ o bound no andar de origem: ‖x·c‖²_φ ≤ ‖x‖²_F·‖c‖²_φ. -/
 97950  theorem lmul_bound_base (P : SiteProfile) (N : ℕ)
 97951      (x c : Matrix (chainIdx N) (chainIdx N) ℂ) :
 97952      (tInner P N (x * c) (x * c)).re ≤ frobSq x * (tInner P N c c).re := by
 97953    rw [tInner_self_eq, tInner_self_eq, Complex.ofReal_re, Complex.ofReal_re,
 97954      Finset.mul_sum]
 97955    apply Finset.sum_le_sum
 97956    intro k _
 97957    rw [← mul_assoc, mul_comm (frobSq x) (towerW P N k), mul_assoc]
 97958    apply mul_le_mul_of_nonneg_left _ (le_of_lt (towerW_pos P N k))
 97959    calc ∑ j, Complex.normSq ((x * c) j k)
 97960        ≤ ∑ j, (∑ i, Complex.normSq (x j i)) * (∑ i, Complex.normSq (c i k)) := by
 97961          apply Finset.sum_le_sum
 97962          intro j _
 97963          rw [show (x * c) j k = ∑ i, x j i * c i k from Matrix.mul_apply]
 97964          exact normSq_sum_mul_le _ _
 97965      _ = (∑ j, ∑ i, Complex.normSq (x j i)) * (∑ i, Complex.normSq (c i k)) :=
 97966          (Finset.sum_mul _ _ _).symm
 97967      _ = frobSq x * ∑ i, Complex.normSq (c i k) := rfl
 97968  
 97969  /-! ## C — o fatiamento: a chave da uniformidade -/
 97970  
 97971  /-- a fatia (t,s) de uma matriz do andar M+1. -/
 97972  def cSlice {M : ℕ} (t s : Fin 2)
 97973      (c : Matrix (chainIdx (M + 1)) (chainIdx (M + 1)) ℂ) :
 97974      Matrix (chainIdx M) (chainIdx M) ℂ :=
 97975    Matrix.of fun i k => c (i, t) (k, s)
 97976  
 97977  theorem cSlice_apply {M : ℕ} (t s : Fin 2)
 97978      (c : Matrix (chainIdx (M + 1)) (chainIdx (M + 1)) ℂ)
 97979      (i k : chainIdx M) : cSlice t s c i k = c (i, t) (k, s) := rfl
 97980  
 97981  /-- [KERNEL] ★ a fatia da ação de y⊗1 é a ação de y na fatia. -/
 97982  theorem cSlice_towerStep_mul {M : ℕ} (t s : Fin 2)
 97983      (y : Matrix (chainIdx M) (chainIdx M) ℂ)
 97984      (c : Matrix (chainIdx (M + 1)) (chainIdx (M + 1)) ℂ) :
 97985      cSlice t s (towerStep y * c) = y * cSlice t s c := by
 97986    ext j k
 97987    rw [cSlice_apply, Matrix.mul_apply, Matrix.mul_apply]
 97988    rw [Fintype.sum_prod_type]
 97989    have h : ∀ i : chainIdx M,
 97990        ∑ u : Fin 2, towerStep y (j, t) (i, u) * c (i, u) (k, s)
 97991          = y j i * cSlice t s c i k := by
 97992      intro i
 97993      have hstep : ∀ u : Fin 2, towerStep y (j, t) (i, u)
 97994          = y j i * (if t = u then 1 else 0) := by
 97995        intro u
 97996        unfold towerStep
 97997        rw [kroneckerMap_apply, Matrix.one_apply]
 97998      rw [Finset.sum_congr rfl (fun u _ => by rw [hstep u])]
 97999      rw [Finset.sum_congr rfl (fun u _ => by
 98000        rw [mul_assoc, ite_mul, one_mul, zero_mul, mul_ite, mul_zero])]
 98001      rw [Finset.sum_ite_eq]
 98002      rw [if_pos (Finset.mem_univ t)]
 98003      rw [cSlice_apply]
 98004    exact Finset.sum_congr rfl (fun i _ => h i)
 98005  
 98006  /-- [KERNEL] ★★ O FATIAMENTO DA NORMA: a norma-φ do andar M+1 é a soma
 98007      pesada (pelos pesos do sítio novo) das normas-φ das fatias do andar M. -/
 98008  theorem tInner_self_slice (P : SiteProfile) {M : ℕ}
 98009      (c : Matrix (chainIdx (M + 1)) (chainIdx (M + 1)) ℂ) :
 98010      (tInner P (M + 1) c c).re
 98011        = ∑ s : Fin 2, ∑ t : Fin 2, siteW (P.w (M + 1)) s
 98012            * (tInner P M (cSlice t s c) (cSlice t s c)).re := by
 98013    rw [tInner_self_eq, Complex.ofReal_re]
 98014    have hW : ∀ (k : chainIdx M) (s : Fin 2),
 98015        towerW P (M + 1) (k, s) = towerW P M k * siteW (P.w (M + 1)) s := by
 98016      intro k s
 98017      rfl
 98018    rw [Fintype.sum_prod_type]
 98019    have hinner : ∀ (k : chainIdx M) (s : Fin 2),
 98020        towerW P (M + 1) (k, s) * ∑ p, Complex.normSq (c p (k, s))
 98021          = siteW (P.w (M + 1)) s * ∑ t : Fin 2,
 98022              towerW P M k * ∑ j, Complex.normSq (cSlice t s c j k) := by
 98023      intro k s
 98024      rw [hW, Fintype.sum_prod_type]
 98025      rw [show (∑ j : chainIdx M, ∑ t : Fin 2, Complex.normSq (c (j, t) (k, s)))
 98026          = ∑ t : Fin 2, ∑ j : chainIdx M, Complex.normSq (cSlice t s c j k) from
 98027        Finset.sum_comm]
 98028      rw [Finset.mul_sum, Finset.mul_sum]
 98029      exact Finset.sum_congr rfl fun t _ => by ring
 98030    rw [Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl
 98031      (fun s _ => hinner k s))]
 98032    rw [Finset.sum_comm]
 98033    refine Finset.sum_congr rfl fun s _ => ?_
 98034    rw [← Finset.mul_sum, Finset.sum_comm, Finset.mul_sum]
 98035    refine Finset.sum_congr rfl fun t _ => ?_
 98036    congr 1
 98037    rw [tInner_self_eq, Complex.ofReal_re]
 98038  
 98039  /-- [KERNEL] ★★ O BOUND UNIFORME: a multiplicação à esquerda pelo x
 98040      EMPURRADO é limitada pela Frobenius do andar ORIGINAL — a constante
 98041      não cresce ao subir a torre (indução de fatiamento). -/
 98042  theorem lmul_bound_push (P : SiteProfile) {N : ℕ}
 98043      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98044      ∀ {M : ℕ} (h : N ≤ M) (c : Matrix (chainIdx M) (chainIdx M) ℂ),
 98045        (tInner P M (tPush h x * c) (tPush h x * c)).re
 98046          ≤ frobSq x * (tInner P M c c).re := by
 98047    intro M h
 98048    induction M, h using Nat.le_induction with
 98049    | base =>
 98050        intro c
 98051        rw [tPush_self]
 98052        exact lmul_bound_base P N x c
 98053    | succ M hM ih =>
 98054        intro c
 98055        rw [tPush_succ hM (hM.trans (Nat.le_succ M))]
 98056        rw [tInner_self_slice P (towerStep (tPush hM x) * c), tInner_self_slice P c]
 98057        rw [Finset.mul_sum]
 98058        apply Finset.sum_le_sum
 98059        intro s _
 98060        rw [Finset.mul_sum]
 98061        apply Finset.sum_le_sum
 98062        intro t _
 98063        rw [cSlice_towerStep_mul]
 98064        have hσ : 0 ≤ siteW (P.w (M + 1)) s :=
 98065          le_of_lt (siteW_pos (P.pos (M + 1)) (P.lt_one (M + 1)) s)
 98066        calc siteW (P.w (M + 1)) s
 98067              * (tInner P M (tPush hM x * cSlice t s c)
 98068                  (tPush hM x * cSlice t s c)).re
 98069            ≤ siteW (P.w (M + 1)) s
 98070                * (frobSq x * (tInner P M (cSlice t s c) (cSlice t s c)).re) :=
 98071              mul_le_mul_of_nonneg_left (ih (cSlice t s c)) hσ
 98072          _ = frobSq x * (siteW (P.w (M + 1)) s
 98073                * (tInner P M (cSlice t s c) (cSlice t s c)).re) := by ring
 98074  
 98075  /-! ## D — a multiplicação à esquerda no colimite -/
 98076  
 98077  /-- a multiplicação à esquerda por x (andar N) no colimite. -/
 98078  def lmulPre (P : SiteProfile) {N : ℕ}
 98079      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98080      TowerPre P → TowerPre P :=
 98081    Quotient.map
 98082      (fun q => ⟨N ⊔ q.1, tPush le_sup_left x * tPush le_sup_right q.2⟩)
 98083      (by
 98084        rintro q q' hq
 98085        have hK : (N ⊔ q.1) ≤ (N ⊔ q.1) ⊔ (N ⊔ q'.1) := le_sup_left
 98086        have hK' : (N ⊔ q'.1) ≤ (N ⊔ q.1) ⊔ (N ⊔ q'.1) := le_sup_right
 98087        have eq := (towerEqv_iff (x := q) (y := q')
 98088          (K := (N ⊔ q.1) ⊔ (N ⊔ q'.1))
 98089          (le_sup_right.trans hK) (le_sup_right.trans hK')).mp hq
 98090        refine (towerEqv_iff hK hK').mpr ?_
 98091        show tPush hK (tPush le_sup_left x * tPush le_sup_right q.2)
 98092          = tPush hK' (tPush le_sup_left x * tPush le_sup_right q'.2)
 98093        rw [tPush_mul, tPush_mul, tPush_trans, tPush_trans, tPush_trans,
 98094          tPush_trans, eq])
 98095  
 98096  theorem lmulPre_tof_at {N M K : ℕ} (hN : N ≤ K) (hM : M ≤ K)
 98097      (x : Matrix (chainIdx N) (chainIdx N) ℂ)
 98098      (b : Matrix (chainIdx M) (chainIdx M) ℂ) :
 98099      lmulPre P x (tof P M b) = tof P K (tPush hN x * tPush hM b) := by
 98100    show tof P (N ⊔ M) (tPush le_sup_left x * tPush le_sup_right b)
 98101      = tof P K (tPush hN x * tPush hM b)
 98102    have hs : N ⊔ M ≤ (N ⊔ M) ⊔ K := le_sup_left
 98103    have hk : K ≤ (N ⊔ M) ⊔ K := le_sup_right
 98104    rw [tof_eq_iff hs hk]
 98105    rw [tPush_mul, tPush_mul, tPush_trans, tPush_trans, tPush_trans, tPush_trans]
 98106  
 98107  /-- π no pré-nível é COMPATÍVEL com o empurrão: a torre age como UNIÃO. -/
 98108  theorem lmulPre_compat {N M : ℕ} (h : N ≤ M)
 98109      (x : Matrix (chainIdx N) (chainIdx N) ℂ) (v : TowerPre P) :
 98110      lmulPre P (tPush h x) v = lmulPre P x v := by
 98111    obtain ⟨M', b, rfl⟩ := exists_tof v
 98112    have hM : M ≤ M ⊔ M' := le_sup_left
 98113    have hM' : M' ≤ M ⊔ M' := le_sup_right
 98114    have hN : N ≤ M ⊔ M' := h.trans hM
 98115    rw [lmulPre_tof_at hM hM', lmulPre_tof_at hN hM', tPush_trans]
 98116  
 98117  /-- a multiplicação à esquerda é LINEAR no colimite. -/
 98118  def lmulLin (P : SiteProfile) {N : ℕ}
 98119      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98120      TowerPre P →ₗ[ℂ] TowerPre P where
 98121    toFun := lmulPre P x
 98122    map_add' := by
 98123      intro v w
 98124      obtain ⟨A, a, rfl⟩ := exists_tof v
 98125      obtain ⟨B, b, rfl⟩ := exists_tof w
 98126      have hA : A ≤ A ⊔ B := le_sup_left
 98127      have hB : B ≤ A ⊔ B := le_sup_right
 98128      have hN : N ≤ N ⊔ (A ⊔ B) := le_sup_left
 98129      have hAB : A ⊔ B ≤ N ⊔ (A ⊔ B) := le_sup_right
 98130      rw [tof_add_at hA hB, lmulPre_tof_at hN hAB,
 98131        lmulPre_tof_at hN (hA.trans hAB), lmulPre_tof_at hN (hB.trans hAB),
 98132        tof_add_at (le_refl (N ⊔ (A ⊔ B))) (le_refl (N ⊔ (A ⊔ B))),
 98133        tPush_self, tPush_self, tPush_add, mul_add, tPush_trans, tPush_trans]
 98134    map_smul' := by
 98135      intro c v
 98136      obtain ⟨A, a, rfl⟩ := exists_tof v
 98137      have hN : N ≤ N ⊔ A := le_sup_left
 98138      have hA : A ≤ N ⊔ A := le_sup_right
 98139      rw [RingHom.id_apply, tof_smul, lmulPre_tof_at hN hA,
 98140        lmulPre_tof_at hN hA, tof_smul, tPush_smul, mul_smul_comm]
 98141  
 98142  /-- a norma do colimite em coordenadas de andar. -/
 98143  theorem norm_tof_sq (K : ℕ) (z : Matrix (chainIdx K) (chainIdx K) ℂ) :
 98144      ‖tof P K z‖ ^ 2 = (tInner P K z z).re := by
 98145    rw [norm_sq_eq_re_inner (𝕜 := ℂ) (tof P K z)]
 98146    rw [show (inner ℂ (tof P K z) (tof P K z) : ℂ) = tInner P K z z from
 98147      innerPre_tof_same K z z]
 98148    rfl
 98149  
 98150  /-- [KERNEL] ★★ A CONTINUIDADE: ‖x·v‖ ≤ ‖x‖_F·‖v‖ em TODO o colimite. -/
 98151  theorem lmulPre_norm_le {N : ℕ} (x : Matrix (chainIdx N) (chainIdx N) ℂ)
 98152      (v : TowerPre P) :
 98153      ‖lmulPre P x v‖ ≤ Real.sqrt (frobSq x) * ‖v‖ := by
 98154    obtain ⟨M, b, rfl⟩ := exists_tof v
 98155    have hN : N ≤ N ⊔ M := le_sup_left
 98156    have hM : M ≤ N ⊔ M := le_sup_right
 98157    set K := N ⊔ M
 98158    set b' := tPush hM b with hb'
 98159    have hv : tof P M b = tof P K b' := (tof_tPush hM b).symm
 98160    rw [hv, lmulPre_tof_at hN (le_refl K), tPush_self]
 98161    have hsq : ‖tof P K (tPush hN x * b')‖ ^ 2
 98162        ≤ frobSq x * ‖tof P K b'‖ ^ 2 := by
 98163      rw [norm_tof_sq, norm_tof_sq]
 98164      exact lmul_bound_push P x hN b'
 98165    have h1 : ‖tof P K (tPush hN x * b')‖
 98166        = Real.sqrt (‖tof P K (tPush hN x * b')‖ ^ 2) :=
 98167      (Real.sqrt_sq (norm_nonneg _)).symm
 98168    rw [h1]
 98169    calc Real.sqrt (‖tof P K (tPush hN x * b')‖ ^ 2)
 98170        ≤ Real.sqrt (frobSq x * ‖tof P K b'‖ ^ 2) := Real.sqrt_le_sqrt hsq
 98171      _ = Real.sqrt (frobSq x) * Real.sqrt (‖tof P K b'‖ ^ 2) :=
 98172          Real.sqrt_mul (frobSq_nonneg x) _
 98173      _ = Real.sqrt (frobSq x) * ‖tof P K b'‖ := by
 98174          rw [Real.sqrt_sq (norm_nonneg _)]
 98175  
 98176  /-- ★★ a multiplicação à esquerda como operador CONTÍNUO no pré-Hilbert. -/
 98177  def lmulCLM (P : SiteProfile) {N : ℕ}
 98178      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98179      TowerPre P →L[ℂ] TowerPre P :=
 98180    LinearMap.mkContinuous (lmulLin P x) (Real.sqrt (frobSq x))
 98181      (fun v => lmulPre_norm_le x v)
 98182  
 98183  theorem lmulCLM_apply {N : ℕ} (x : Matrix (chainIdx N) (chainIdx N) ℂ)
 98184      (v : TowerPre P) : lmulCLM P x v = lmulPre P x v := rfl
 98185  
 98186  /-! ## E — A REPRESENTAÇÃO π em B(H_φ) -/
 98187  
 98188  /-- ★★★ π(x): a ação de x ∈ torre como operador limitado de H_φ. -/
 98189  def towerPi (P : SiteProfile) {N : ℕ}
 98190      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98191      TowerHilbert P →L[ℂ] TowerHilbert P :=
 98192    (lmulCLM P x).completion
 98193  
 98194  theorem towerPi_coe {N : ℕ} (x : Matrix (chainIdx N) (chainIdx N) ℂ)
 98195      (v : TowerPre P) :
 98196      towerPi P x (v : TowerHilbert P) = ((lmulPre P x v : TowerPre P) : TowerHilbert P) :=
 98197    ContinuousLinearMap.completion_apply_coe _ _
 98198  
 98199  /-- [KERNEL] ★★ π é COMPATÍVEL com o empurrão: π(tPush h x) = π(x) — a
 98200      torre age em H_φ como UNIÃO DIRIGIDA de andares. -/
 98201  theorem towerPi_compat {N M : ℕ} (h : N ≤ M)
 98202      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98203      towerPi P (tPush h x) = towerPi P x := by
 98204    ext c
 98205    induction c using Completion.induction_on with
 98206    | hp => apply isClosed_eq <;> fun_prop
 98207    | ih c => rw [towerPi_coe, towerPi_coe, lmulPre_compat h x c]
 98208  
 98209  /-- [KERNEL] ★ π(1) = 1: a representação é UNITAL. -/
 98210  theorem towerPi_one (N : ℕ) :
 98211      towerPi P (1 : Matrix (chainIdx N) (chainIdx N) ℂ) = 1 := by
 98212    ext c
 98213    induction c using Completion.induction_on with
 98214    | hp => apply isClosed_eq <;> fun_prop
 98215    | ih c =>
 98216        rw [towerPi_coe]
 98217        obtain ⟨M, b, rfl⟩ := exists_tof c
 98218        have hN : N ≤ N ⊔ M := le_sup_left
 98219        have hM : M ≤ N ⊔ M := le_sup_right
 98220        rw [lmulPre_tof_at hN hM, tPush_one, one_mul, tof_tPush]
 98221        rfl
 98222  
 98223  /-- [KERNEL] ★★ π(x·y) = π(x)·π(y): a representação é MULTIPLICATIVA. -/
 98224  theorem towerPi_mul (N : ℕ)
 98225      (x y : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98226      towerPi P (x * y) = towerPi P x * towerPi P y := by
 98227    ext c
 98228    induction c using Completion.induction_on with
 98229    | hp => apply isClosed_eq <;> fun_prop
 98230    | ih c =>
 98231        obtain ⟨M, b, rfl⟩ := exists_tof c
 98232        have hN : N ≤ N ⊔ M := le_sup_left
 98233        have hM : M ≤ N ⊔ M := le_sup_right
 98234        show towerPi P (x * y) ((tof P M b : TowerPre P) : TowerHilbert P)
 98235          = towerPi P x (towerPi P y ((tof P M b : TowerPre P) : TowerHilbert P))
 98236        rw [towerPi_coe, towerPi_coe, towerPi_coe]
 98237        rw [lmulPre_tof_at hN hM, lmulPre_tof_at hN hM,
 98238          lmulPre_tof_at hN (le_refl (N ⊔ M)), tPush_self, tPush_mul, mul_assoc]
 98239  
 98240  /-- a identidade de adjunção por andar: ⟨z·a, b⟩ = ⟨a, z†·b⟩. -/
 98241  theorem tInner_mul_left_adjoint (P : SiteProfile) (K : ℕ)
 98242      (z a b : Matrix (chainIdx K) (chainIdx K) ℂ) :
 98243      tInner P K (z * a) b = tInner P K a (zᴴ * b) := by
 98244    unfold tInner
 98245    rw [conjTranspose_mul, mul_assoc]
 98246  
 98247  /-- [KERNEL] ★★★ π(x†) = π(x)*: a representação é ESTRELADA — o adjunto
 98248      de Hilbert realiza a estrela da torre. -/
 98249  theorem towerPi_star (N : ℕ) (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98250      towerPi P xᴴ = ContinuousLinearMap.adjoint (towerPi P x) := by
 98251    refine ((ContinuousLinearMap.eq_adjoint_iff _ _).mpr ?_)
 98252    intro u v
 98253    induction u, v using Completion.induction_on₂ with
 98254    | hp => apply isClosed_eq <;> fun_prop
 98255    | ih u v =>
 98256        rw [towerPi_coe, towerPi_coe, Completion.inner_coe, Completion.inner_coe]
 98257        obtain ⟨A, a, rfl⟩ := exists_tof u
 98258        obtain ⟨B, b, rfl⟩ := exists_tof v
 98259        have hN : N ≤ N ⊔ A ⊔ B := le_sup_left.trans le_sup_left
 98260        have hA : A ≤ N ⊔ A ⊔ B := le_sup_right.trans le_sup_left
 98261        have hB : B ≤ N ⊔ A ⊔ B := le_sup_right
 98262        show innerPre P (lmulPre P xᴴ (tof P A a)) (tof P B b)
 98263          = innerPre P (tof P A a) (lmulPre P x (tof P B b))
 98264        rw [lmulPre_tof_at hN hA, lmulPre_tof_at hN hB,
 98265          innerPre_tof_at (le_refl (N ⊔ A ⊔ B)) hB, tPush_self,
 98266          innerPre_tof_at hA (le_refl (N ⊔ A ⊔ B)), tPush_self,
 98267          tPush_star, tInner_mul_left_adjoint, conjTranspose_conjTranspose]
 98268  
 98269  /-- [KERNEL] ★★★ π(x)Ω = [x]: a órbita do Nome é a própria torre. -/
 98270  theorem towerPi_omega (N : ℕ) (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98271      towerPi P x (hOmega P) = ((tof P N x : TowerPre P) : TowerHilbert P) := by
 98272    unfold hOmega
 98273    rw [show towerOmega P = tof P 0 1 from rfl, towerPi_coe]
 98274    congr 1
 98275    rw [lmulPre_tof_at (le_refl N) (Nat.zero_le N), tPush_self, tPush_one,
 98276      mul_one]
 98277  
 98278  /-- [KERNEL] ★★★ Ω É CÍCLICO: a órbita da torre sobre Ω é DENSA em H_φ —
 98279      o vetor do Nome gera o espaço do fator inteiro. -/
 98280  theorem towerPi_orbit_dense :
 98281      DenseRange (fun p : TowerPt => towerPi P p.2 (hOmega P)) := by
 98282    have hr : Set.range (fun p : TowerPt => towerPi P p.2 (hOmega P))
 98283        = Set.range ((↑) : TowerPre P → TowerHilbert P) := by
 98284      ext z
 98285      constructor
 98286      · rintro ⟨⟨N, x⟩, rfl⟩
 98287        exact ⟨tof P N x, (towerPi_omega N x).symm⟩
 98288      · rintro ⟨v, rfl⟩
 98289        obtain ⟨N, a, rfl⟩ := exists_tof v
 98290        exact ⟨⟨N, a⟩, towerPi_omega N a⟩
 98291    have hd : DenseRange ((↑) : TowerPre P → TowerHilbert P) :=
 98292      towerPre_denseRange
 98293    unfold DenseRange at hd ⊢
 98294    rw [hr]
 98295    exact hd
 98296  
 98297  end
 98298  
 98299  end TGLExt
 98300  ''',
 98301      "TGLExt/TheFactorObject.lean":
 98302  r'''import TGLExt.TowerAction
 98303  import Mathlib.Analysis.VonNeumannAlgebra.Basic
 98304  
 98305  set_option autoImplicit false
 98306  set_option linter.unusedSectionVars false
 98307  set_option linter.unusedVariables false
 98308  set_option maxHeartbeats 1000000
 98309  
 98310  /-!
 98311  # A PEDRA 86 — TheFactorObject: M_TGL = (π(torre))'' — O FATOR COMO OBJETO
 98312    [TGLExt — v131, Bloco A do PLANO_ULTIMA_FLAG, pedra 4 de 5]
 98313  
 98314  O resíduo nomeado do v130 era UM: "falta SÓ o limite fraco-* — o
 98315  completamento topológico". Esta pedra o realiza LITERALMENTE:
 98316  
 98317  * `towerImage` — o conjunto π(torre) ⊆ B(H_φ); ★ `towerImage_star_closed`
 98318    — fechado sob estrela (π é estrelada, pedra 85);
 98319  * ★★★ `theFactorObject : VonNeumannAlgebra (TowerHilbert P)` — **M_TGL :=
 98320    (π(torre))'' cunhado como TERMO da estrutura `VonNeumannAlgebra` da
 98321    mathlib** (o duplo comutante; o colapso do triplo comutante é álgebra
 98322    pura) — o objeto de von Neumann da torre EXISTE em kernel;
 98323  * ★★ `towerPi_mem_factor` — π(torre) ⊆ M_TGL: a torre vive DENTRO do
 98324    seu fecho;
 98325  * ★★★ `factor_omega_cyclic` — Ω é CÍCLICO para M_TGL: a órbita do objeto
 98326    sobre o vetor do Nome é densa em H_φ;
 98327  * ★★★ `omegaState_pi` — A IDENTIDADE GNS: ω(π(x)) = φ(x) — o estado
 98328    coerente da torre inteira VIVE no objeto (ω = ⟨Ω, · Ω⟩).
 98329  
 98330  HONESTIDADE (a régua): M_TGL é objeto de von Neumann LEGÍTIMO (duplo
 98331  comutante de um conjunto estrelado). "Fator" e "III₁" seguem sendo
 98332  ASSINATURA (pedra 87), não teorema de tipo — o gate NÃO se move por esta
 98333  pedra. β jamais literal. Sem sorry, sem axiom.
 98334  -/
 98335  
 98336  namespace TGLExt
 98337  
 98338  open Matrix UniformSpace
 98339  
 98340  noncomputable section
 98341  
 98342  variable {P : SiteProfile}
 98343  
 98344  /-! ## A — o conjunto π(torre) e sua estrela -/
 98345  
 98346  /-- π(torre): a imagem da torre inteira em B(H_φ). -/
 98347  def towerImage (P : SiteProfile) :
 98348      Set (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 98349    {T | ∃ (N : ℕ) (x : Matrix (chainIdx N) (chainIdx N) ℂ), T = towerPi P x}
 98350  
 98351  theorem towerPi_mem_towerImage {N : ℕ}
 98352      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98353      towerPi P x ∈ towerImage P := ⟨N, x, rfl⟩
 98354  
 98355  /-- [KERNEL] ★ π(torre) é fechado sob ESTRELA: star (π x) = π (x†). -/
 98356  theorem towerImage_star_closed {T : TowerHilbert P →L[ℂ] TowerHilbert P}
 98357      (hT : T ∈ towerImage P) : star T ∈ towerImage P := by
 98358    obtain ⟨N, x, rfl⟩ := hT
 98359    refine ⟨N, xᴴ, ?_⟩
 98360    rw [towerPi_star, ContinuousLinearMap.star_eq_adjoint]
 98361  
 98362  /-! ## B — O OBJETO: M_TGL = (π(torre))'' como VonNeumannAlgebra -/
 98363  
 98364  /-- ★★★ M_TGL: o duplo comutante de π(torre), cunhado como TERMO da
 98365      estrutura `VonNeumannAlgebra` da mathlib — O FATOR COMO OBJETO
 98366      (o resíduo nomeado do v130, realizado; o colapso do triplo comutante
 98367      é álgebra pura de centralizadores). -/
 98368  def theFactorObject (P : SiteProfile) : VonNeumannAlgebra (TowerHilbert P) where
 98369    toStarSubalgebra := StarSubalgebra.centralizer ℂ
 98370      ((StarSubalgebra.centralizer ℂ (towerImage P) :
 98371        StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) :
 98372          Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 98373    centralizer_centralizer' := by simp
 98374  
 98375  /-- [KERNEL] ★★ A TORRE VIVE NO SEU FECHO: π(torre) ⊆ M_TGL. -/
 98376  theorem towerPi_mem_factor {N : ℕ}
 98377      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98378      towerPi P x ∈ theFactorObject P := by
 98379    show towerPi P x ∈ StarSubalgebra.centralizer ℂ
 98380      ((StarSubalgebra.centralizer ℂ (towerImage P) :
 98381        StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) :
 98382          Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 98383    rw [StarSubalgebra.mem_centralizer_iff]
 98384    intro g hg
 98385    rw [SetLike.mem_coe, StarSubalgebra.mem_centralizer_iff] at hg
 98386    have h1 := hg (towerPi P x) (towerPi_mem_towerImage x)
 98387    refine ⟨h1.1.symm, ?_⟩
 98388    have h2 := congrArg star h1.2
 98389    rw [star_mul, star_mul, star_star] at h2
 98390    exact h2
 98391  
 98392  /-! ## C — Ω é cíclico para o OBJETO e o estado GNS vive nele -/
 98393  
 98394  /-- [KERNEL] ★★★ Ω É CÍCLICO PARA M_TGL: a órbita do objeto sobre o
 98395      vetor do Nome é DENSA em H_φ. -/
 98396  theorem factor_omega_cyclic :
 98397      Dense ((fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P)) ''
 98398        (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P))) := by
 98399    apply Dense.mono ?_ (towerPi_orbit_dense (P := P))
 98400    rintro z ⟨p, rfl⟩
 98401    exact ⟨towerPi P p.2, towerPi_mem_factor p.2, rfl⟩
 98402  
 98403  /-- o estado vetorial de Ω sobre B(H_φ). -/
 98404  def omegaState (P : SiteProfile)
 98405      (T : TowerHilbert P →L[ℂ] TowerHilbert P) : ℂ :=
 98406    inner ℂ (hOmega P) (T (hOmega P))
 98407  
 98408  /-- [KERNEL] ★★★ A IDENTIDADE GNS: ω(π(x)) = φ(x) — o estado coerente da
 98409      torre inteira VIVE no objeto completado. -/
 98410  theorem omegaState_pi {N : ℕ} (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98411      omegaState P (towerPi P x) = tState P N x := by
 98412    unfold omegaState
 98413    rw [towerPi_omega]
 98414    unfold hOmega
 98415    rw [Completion.inner_coe]
 98416    rw [show towerOmega P = tof P 0 1 from rfl]
 98417    rw [show (inner ℂ (tof P 0 1) (tof P N x) : ℂ)
 98418        = innerPre P (tof P 0 1) (tof P N x) from rfl]
 98419    rw [innerPre_tof_at (Nat.zero_le N) (le_refl N), tPush_one, tPush_self]
 98420    unfold tInner
 98421    rw [conjTranspose_one, one_mul]
 98422  
 98423  /-- [KERNEL] ★★★ A SÍNTESE DA PEDRA 86: o objeto existe (VonNeumannAlgebra),
 98424      a torre vive nele, Ω é cíclico para ele, e o estado coerente é o estado
 98425      vetorial de Ω — "o fator como objeto", o resíduo do v130 realizado. -/
 98426  theorem the_factor_as_object :
 98427      (∀ (N : ℕ) (x : Matrix (chainIdx N) (chainIdx N) ℂ),
 98428        towerPi P x ∈ theFactorObject P)
 98429      ∧ Dense ((fun T : TowerHilbert P →L[ℂ] TowerHilbert P => T (hOmega P)) ''
 98430          (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)))
 98431      ∧ (∀ (N : ℕ) (x : Matrix (chainIdx N) (chainIdx N) ℂ),
 98432          omegaState P (towerPi P x) = tState P N x) :=
 98433    ⟨fun _ x => towerPi_mem_factor x, factor_omega_cyclic,
 98434     fun _ x => omegaState_pi x⟩
 98435  
 98436  end
 98437  
 98438  end TGLExt
 98439  ''',
 98440      "TGLExt/SignatureInTheLimit.lean":
 98441  r'''import TGLExt.TheFactorObject
 98442  
 98443  set_option autoImplicit false
 98444  set_option linter.unusedSectionVars false
 98445  set_option linter.unusedVariables false
 98446  set_option maxHeartbeats 1000000
 98447  
 98448  /-!
 98449  # A PEDRA 87 — SignatureInTheLimit: a assinatura tipo-III DENTRO do objeto
 98450    [TGLExt — v131, Bloco A do PLANO_ULTIMA_FLAG, pedra 5 de 5]
 98451  
 98452  A pedra 86 cunhou M_TGL. Esta pedra transporta a ASSINATURA para DENTRO
 98453  dele — as testemunhas são elementos de andar finito, que JÁ vivem em M_TGL:
 98454  
 98455  * `tState_kron_split` — o estado fatoriza no produto tensorial (a
 98456    generalização da coerência);
 98457  * ★★ `omega_ratio_site0/site1` (e inversos) — AS RAZÕES MODULARES
 98458    REALIZADAS NO OBJETO: ω(AB) = r·ω(BA) com A,B ∈ M_TGL, para os
 98459    geradores r = μ₀/(1−μ₀) e r = μ₁/(1−μ₁) e seus inversos;
 98460  * ★★★ `omega_not_tracial_mix` — ω NÃO É TRACIAL sobre M_TGL (perfil com
 98461    μ₀ ≠ ½): o estado do objeto completado carrega a assimetria modular;
 98462  * ★★ `ladder_in_object` — A ESCADA INTEIRA NO OBJETO: no perfil constante,
 98463    ω(π(up_N)π(down_N)) = l^{N+1}·ω(π(down_N)π(up_N)) para TODO N — o
 98464    reticulado de razões λ^{N+1} das pedras 71/81/82, agora DENTRO de M_TGL;
 98465  * ★★★ `signature_log_dense` — A MARCA DE III₁ NO OBJETO: no perfil
 98466    alternado (⅓,¼), o subgrupo aditivo GERADO pelos log-ratios realizados
 98467    em M_TGL é DENSO em ℝ (via a marca log-densa da pedra 72: os geradores
 98468    ½ e ⅓ estão realizados).
 98469  
 98470  HONESTIDADE (nomeada, sem véu): a densidade é do subgrupo GERADO pelas
 98471  razões realizadas (o análogo da S-invariante de Connes); a realização de
 98472  CADA elemento do subgrupo por uma palavra explícita multi-sítio fica
 98473  nomeada como abertura. "Fator" (centro trivial) e "sem peso normal"
 98474  seguem o programa (Bloco B do plano). O gate NÃO se move por esta pedra.
 98475  β jamais literal. Sem sorry, sem axiom.
 98476  -/
 98477  
 98478  namespace TGLExt
 98479  
 98480  open Kronecker Matrix
 98481  open scoped ComplexConjugate
 98482  
 98483  noncomputable section
 98484  
 98485  variable {P : SiteProfile}
 98486  
 98487  /-! ## A — o estado fatoriza no produto tensorial -/
 98488  
 98489  /-- [KERNEL] ★ a fatorização tensorial do estado (generaliza a coerência:
 98490      B = 1 recupera `tState_towerStep`). -/
 98491  theorem tState_kron_split (P : SiteProfile) {N : ℕ}
 98492      (A : Matrix (chainIdx N) (chainIdx N) ℂ)
 98493      (B : Matrix (Fin 2) (Fin 2) ℂ) :
 98494      tState P (N + 1) (A ⊗ₖ B)
 98495        = tState P N A * ∑ s, ((siteW (P.w (N + 1)) s : ℝ) : ℂ) * B s s := by
 98496    unfold tState
 98497    rw [Fintype.sum_prod_type]
 98498    have h : ∀ (k : chainIdx N) (s : Fin 2),
 98499        ((towerW P (N + 1) (k, s) : ℝ) : ℂ) * (A ⊗ₖ B) (k, s) (k, s)
 98500          = (((towerW P N k : ℝ) : ℂ) * A k k)
 98501              * (((siteW (P.w (N + 1)) s : ℝ) : ℂ) * B s s) := by
 98502      intro k s
 98503      rw [kroneckerMap_apply]
 98504      rw [show towerW P (N + 1) (k, s)
 98505          = towerW P N k * siteW (P.w (N + 1)) s from rfl]
 98506      push_cast
 98507      ring
 98508    rw [Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl (fun s _ => h k s))]
 98509    rw [← Finset.sum_mul_sum]
 98510  
 98511  /-- o estado numa matriz-unidade diagonal: o peso daquele índice. -/
 98512  theorem tState_single_diag (P : SiteProfile) (N : ℕ) (i : chainIdx N) :
 98513      tState P N (Matrix.single i i (1 : ℂ)) = ((towerW P N i : ℝ) : ℂ) := by
 98514    unfold tState
 98515    rw [Finset.sum_eq_single i]
 98516    · rw [Matrix.single_apply_same, mul_one]
 98517    · intro k _ hk
 98518      rw [Matrix.single_apply_of_ne _ _ _ _ _
 98519        (fun h => hk (h.1.symm)), mul_zero]
 98520    · intro h
 98521      exact absurd (Finset.mem_univ i) h
 98522  
 98523  /-! ## B — as razões dos geradores realizadas no objeto -/
 98524  
 98525  /-- a razão modular r REALIZADA no objeto M_TGL: elementos A,B ∈ M_TGL
 98526      (imagens π de andares finitos) com ω(AB) = r·ω(BA) e ω(BA) ≠ 0. -/
 98527  def objRatio (P : SiteProfile) (r : ℝ) : Prop :=
 98528    ∃ (N : ℕ) (A B : Matrix (chainIdx N) (chainIdx N) ℂ),
 98529      omegaState P (towerPi P A * towerPi P B)
 98530        = ((r : ℝ) : ℂ) * omegaState P (towerPi P B * towerPi P A)
 98531      ∧ omegaState P (towerPi P B * towerPi P A) ≠ 0
 98532  
 98533  /-- o levantamento: ω dos produtos π é o estado dos produtos de andar. -/
 98534  theorem omegaState_pi_mul {N : ℕ}
 98535      (A B : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98536      omegaState P (towerPi P A * towerPi P B) = tState P N (A * B) := by
 98537    rw [← towerPi_mul, omegaState_pi]
 98538  
 98539  /-- [KERNEL] ★ o estado dos produtos E01·E10 no sítio 0. -/
 98540  theorem tState_E01_E10 (P : SiteProfile) :
 98541      tState P 0 (Matrix.single (0 : Fin 2) 1 (1 : ℂ)
 98542          * Matrix.single (1 : Fin 2) 0 (1 : ℂ))
 98543        = ((P.w 0 : ℝ) : ℂ) := by
 98544    rw [Matrix.single_mul_single_same, one_mul, tState_single_diag]
 98545    rfl
 98546  
 98547  theorem tState_E10_E01 (P : SiteProfile) :
 98548      tState P 0 (Matrix.single (1 : Fin 2) 0 (1 : ℂ)
 98549          * Matrix.single (0 : Fin 2) 1 (1 : ℂ))
 98550        = ((1 - P.w 0 : ℝ) : ℂ) := by
 98551    rw [Matrix.single_mul_single_same, one_mul, tState_single_diag]
 98552    rfl
 98553  
 98554  /-- [KERNEL] ★★ A RAZÃO DO SÍTIO 0 REALIZADA: ω(AB) = (μ₀/(1−μ₀))·ω(BA). -/
 98555  theorem omega_ratio_site0 (P : SiteProfile) :
 98556      objRatio P (P.w 0 / (1 - P.w 0)) := by
 98557    have hν : (0 : ℝ) < 1 - P.w 0 := by linarith [P.lt_one 0]
 98558    refine ⟨0, Matrix.single 0 1 1, Matrix.single 1 0 1, ?_, ?_⟩
 98559    · rw [omegaState_pi_mul, omegaState_pi_mul, tState_E01_E10, tState_E10_E01]
 98560      rw [← Complex.ofReal_mul]
 98561      congr 1
 98562      field_simp
 98563    · rw [omegaState_pi_mul, tState_E10_E01]
 98564      exact Complex.ofReal_ne_zero.mpr (ne_of_gt hν)
 98565  
 98566  /-- [KERNEL] ★★ o INVERSO também: ω(BA) = ((1−μ₀)/μ₀)·ω(AB). -/
 98567  theorem omega_ratio_site0_inv (P : SiteProfile) :
 98568      objRatio P ((1 - P.w 0) / P.w 0) := by
 98569    have hμ : (0 : ℝ) < P.w 0 := P.pos 0
 98570    refine ⟨0, Matrix.single 1 0 1, Matrix.single 0 1 1, ?_, ?_⟩
 98571    · rw [omegaState_pi_mul, omegaState_pi_mul, tState_E01_E10, tState_E10_E01]
 98572      rw [← Complex.ofReal_mul]
 98573      congr 1
 98574      field_simp
 98575    · rw [omegaState_pi_mul, tState_E01_E10]
 98576      exact Complex.ofReal_ne_zero.mpr (ne_of_gt hμ)
 98577  
 98578  /-- [KERNEL] ★ os produtos do sítio 1 (andar 1: 1 ⊗ E). -/
 98579  theorem tState_site1 (P : SiteProfile) :
 98580      tState P 1 (((1 : Matrix (chainIdx 0) (chainIdx 0) ℂ)
 98581          ⊗ₖ Matrix.single (0 : Fin 2) 1 (1 : ℂ))
 98582        * ((1 : Matrix (chainIdx 0) (chainIdx 0) ℂ)
 98583          ⊗ₖ Matrix.single (1 : Fin 2) 0 (1 : ℂ)))
 98584        = ((P.w 1 : ℝ) : ℂ) := by
 98585    rw [← Matrix.mul_kronecker_mul, one_mul, Matrix.single_mul_single_same,
 98586      one_mul, tState_kron_split, tState_one, one_mul]
 98587    rw [Finset.sum_eq_single (0 : Fin 2)]
 98588    · rw [Matrix.single_apply_same, mul_one]
 98589      rfl
 98590    · intro s _ hs
 98591      rw [Matrix.single_apply_of_ne _ _ _ _ _ (fun h => hs h.1.symm), mul_zero]
 98592    · intro h
 98593      exact absurd (Finset.mem_univ (0 : Fin 2)) h
 98594  
 98595  theorem tState_site1_rev (P : SiteProfile) :
 98596      tState P 1 (((1 : Matrix (chainIdx 0) (chainIdx 0) ℂ)
 98597          ⊗ₖ Matrix.single (1 : Fin 2) 0 (1 : ℂ))
 98598        * ((1 : Matrix (chainIdx 0) (chainIdx 0) ℂ)
 98599          ⊗ₖ Matrix.single (0 : Fin 2) 1 (1 : ℂ)))
 98600        = ((1 - P.w 1 : ℝ) : ℂ) := by
 98601    rw [← Matrix.mul_kronecker_mul, one_mul, Matrix.single_mul_single_same,
 98602      one_mul, tState_kron_split, tState_one, one_mul]
 98603    rw [Finset.sum_eq_single (1 : Fin 2)]
 98604    · rw [Matrix.single_apply_same, mul_one]
 98605      rfl
 98606    · intro s _ hs
 98607      rw [Matrix.single_apply_of_ne _ _ _ _ _ (fun h => hs h.1.symm), mul_zero]
 98608    · intro h
 98609      exact absurd (Finset.mem_univ (1 : Fin 2)) h
 98610  
 98611  /-- [KERNEL] ★★ A RAZÃO DO SÍTIO 1 REALIZADA (e o inverso, por simetria). -/
 98612  theorem omega_ratio_site1 (P : SiteProfile) :
 98613      objRatio P (P.w 1 / (1 - P.w 1)) := by
 98614    have hν : (0 : ℝ) < 1 - P.w 1 := by linarith [P.lt_one 1]
 98615    refine ⟨1, (1 : Matrix (chainIdx 0) (chainIdx 0) ℂ) ⊗ₖ Matrix.single 0 1 1,
 98616      (1 : Matrix (chainIdx 0) (chainIdx 0) ℂ) ⊗ₖ Matrix.single 1 0 1, ?_, ?_⟩
 98617    · rw [omegaState_pi_mul, omegaState_pi_mul, tState_site1, tState_site1_rev]
 98618      rw [← Complex.ofReal_mul]
 98619      congr 1
 98620      field_simp
 98621    · rw [omegaState_pi_mul, tState_site1_rev]
 98622      exact Complex.ofReal_ne_zero.mpr (ne_of_gt hν)
 98623  
 98624  theorem omega_ratio_site1_inv (P : SiteProfile) :
 98625      objRatio P ((1 - P.w 1) / P.w 1) := by
 98626    have hμ : (0 : ℝ) < P.w 1 := P.pos 1
 98627    refine ⟨1, (1 : Matrix (chainIdx 0) (chainIdx 0) ℂ) ⊗ₖ Matrix.single 1 0 1,
 98628      (1 : Matrix (chainIdx 0) (chainIdx 0) ℂ) ⊗ₖ Matrix.single 0 1 1, ?_, ?_⟩
 98629    · rw [omegaState_pi_mul, omegaState_pi_mul, tState_site1, tState_site1_rev]
 98630      rw [← Complex.ofReal_mul]
 98631      congr 1
 98632      field_simp
 98633    · rw [omegaState_pi_mul, tState_site1]
 98634      exact Complex.ofReal_ne_zero.mpr (ne_of_gt hμ)
 98635  
 98636  /-! ## C — a não-tracialidade de ω sobre o objeto -/
 98637  
 98638  /-- [KERNEL] ★★★ ω NÃO É TRACIAL SOBRE M_TGL: com μ₀ ≠ ½, existem A,B
 98639      (imagens da torre, membros de M_TGL) com ω(AB) ≠ ω(BA) — a assimetria
 98640      modular VIVE no objeto completado. -/
 98641  theorem omega_not_tracial (P : SiteProfile) (h : P.w 0 ≠ 1 / 2) :
 98642      ∃ A B : TowerHilbert P →L[ℂ] TowerHilbert P,
 98643        A ∈ theFactorObject P ∧ B ∈ theFactorObject P
 98644        ∧ omegaState P (A * B) ≠ omegaState P (B * A) := by
 98645    refine ⟨towerPi P (N := 0) (Matrix.single (0 : Fin 2) (1 : Fin 2) (1 : ℂ)),
 98646      towerPi P (N := 0) (Matrix.single (1 : Fin 2) (0 : Fin 2) (1 : ℂ)),
 98647      towerPi_mem_factor _, towerPi_mem_factor _, ?_⟩
 98648    rw [omegaState_pi_mul, omegaState_pi_mul, tState_E01_E10, tState_E10_E01]
 98649    intro hc
 98650    have hr : P.w 0 = 1 - P.w 0 := Complex.ofReal_injective hc
 98651    apply h
 98652    linarith
 98653  
 98654  /-! ## D — a ESCADA inteira no objeto (perfil constante) -/
 98655  
 98656  /-- o perfil constante: todo sítio pesa μ = l/(1+l) (a razão é l). -/
 98657  def constProfile (l : ℝ) (hl : 0 < l) : SiteProfile where
 98658    w := fun _ => l / (1 + l)
 98659    pos := fun _ => div_pos hl (by linarith)
 98660    lt_one := fun _ => by
 98661      rw [div_lt_one (by linarith : (0 : ℝ) < 1 + l)]
 98662      linarith
 98663  
 98664  theorem tState_chainWord (l : ℝ) (hl : 0 < l) :
 98665      ∀ N : ℕ, tState (constProfile l hl) N (chainUp N * chainDown N)
 98666          = (((l / (1 + l)) ^ (N + 1) : ℝ) : ℂ)
 98667        ∧ tState (constProfile l hl) N (chainDown N * chainUp N)
 98668          = (((1 / (1 + l)) ^ (N + 1) : ℝ) : ℂ)
 98669    | 0 => by
 98670        have h1l : (1 : ℝ) + l ≠ 0 := by linarith
 98671        have hν : (1 : ℝ) - l / (1 + l) = 1 / (1 + l) := by
 98672          field_simp
 98673          ring
 98674        constructor
 98675        · rw [show chainUp 0 = Matrix.single (0 : Fin 2) (1 : Fin 2) (1 : ℂ)
 98676              from rfl,
 98677            show chainDown 0 = Matrix.single (1 : Fin 2) (0 : Fin 2) (1 : ℂ)
 98678              from rfl,
 98679            tState_E01_E10]
 98680          rw [show (constProfile l hl).w 0 = l / (1 + l) from rfl, pow_one]
 98681        · rw [show chainUp 0 = Matrix.single (0 : Fin 2) (1 : Fin 2) (1 : ℂ)
 98682              from rfl,
 98683            show chainDown 0 = Matrix.single (1 : Fin 2) (0 : Fin 2) (1 : ℂ)
 98684              from rfl,
 98685            tState_E10_E01]
 98686          rw [show (constProfile l hl).w 0 = l / (1 + l) from rfl, hν, pow_one]
 98687    | N + 1 => by
 98688        obtain ⟨ih1, ih2⟩ := tState_chainWord l hl N
 98689        constructor
 98690        · rw [show chainUp (N + 1)
 98691              = chainUp N ⊗ₖ Matrix.single (0 : Fin 2) (1 : Fin 2) (1 : ℂ)
 98692              from rfl,
 98693            show chainDown (N + 1)
 98694              = chainDown N ⊗ₖ Matrix.single (1 : Fin 2) (0 : Fin 2) (1 : ℂ)
 98695              from rfl,
 98696            ← Matrix.mul_kronecker_mul, Matrix.single_mul_single_same, one_mul,
 98697            tState_kron_split, ih1]
 98698          rw [Finset.sum_eq_single (0 : Fin 2)]
 98699          · rw [Matrix.single_apply_same, mul_one]
 98700            rw [show ((siteW ((constProfile l hl).w (N + 1)) 0 : ℝ) : ℂ)
 98701                = ((l / (1 + l) : ℝ) : ℂ) from rfl]
 98702            rw [← Complex.ofReal_mul]
 98703            congr 1
 98704          · intro s _ hs
 98705            rw [Matrix.single_apply_of_ne _ _ _ _ _ (fun h => hs h.1.symm),
 98706              mul_zero]
 98707          · intro h
 98708            exact absurd (Finset.mem_univ (0 : Fin 2)) h
 98709        · rw [show chainUp (N + 1)
 98710              = chainUp N ⊗ₖ Matrix.single (0 : Fin 2) (1 : Fin 2) (1 : ℂ)
 98711              from rfl,
 98712            show chainDown (N + 1)
 98713              = chainDown N ⊗ₖ Matrix.single (1 : Fin 2) (0 : Fin 2) (1 : ℂ)
 98714              from rfl,
 98715            ← Matrix.mul_kronecker_mul, Matrix.single_mul_single_same, one_mul,
 98716            tState_kron_split, ih2]
 98717          rw [Finset.sum_eq_single (1 : Fin 2)]
 98718          · rw [Matrix.single_apply_same, mul_one]
 98719            rw [show ((siteW ((constProfile l hl).w (N + 1)) 1 : ℝ) : ℂ)
 98720                = ((1 - l / (1 + l) : ℝ) : ℂ) from rfl]
 98721            rw [show (1 : ℝ) - l / (1 + l) = 1 / (1 + l) by field_simp; ring]
 98722            rw [← Complex.ofReal_mul]
 98723            congr 1
 98724          · intro s _ hs
 98725            rw [Matrix.single_apply_of_ne _ _ _ _ _ (fun h => hs h.1.symm),
 98726              mul_zero]
 98727          · intro h
 98728            exact absurd (Finset.mem_univ (1 : Fin 2)) h
 98729  
 98730  /-- [KERNEL] ★★ A ESCADA NO OBJETO: a razão l^{N+1} realizada em M_TGL
 98731      para TODO andar N — o reticulado das pedras 71/81/82, dentro do
 98732      objeto completado. -/
 98733  theorem ladder_in_object (l : ℝ) (hl : 0 < l) (N : ℕ) :
 98734      objRatio (constProfile l hl) (l ^ (N + 1)) := by
 98735    obtain ⟨h1, h2⟩ := tState_chainWord l hl N
 98736    refine ⟨N, chainUp N, chainDown N, ?_, ?_⟩
 98737    · rw [omegaState_pi_mul, omegaState_pi_mul, h1, h2, ← Complex.ofReal_mul]
 98738      congr 1
 98739      rw [← mul_pow]
 98740      congr 1
 98741      field_simp
 98742    · rw [omegaState_pi_mul, h2]
 98743      apply Complex.ofReal_ne_zero.mpr
 98744      apply pow_ne_zero
 98745      positivity
 98746  
 98747  /-! ## E — A MARCA DE III₁ NO OBJETO: o perfil alternado (⅓, ¼) -/
 98748  
 98749  /-- o perfil alternado: sítios pares pesam ⅓ (razão ½), ímpares ¼ (razão ⅓). -/
 98750  def mixProfile : SiteProfile where
 98751    w := fun n => if n % 2 = 0 then 1 / 3 else 1 / 4
 98752    pos := fun n => by
 98753      by_cases h : n % 2 = 0
 98754      · rw [if_pos h]; norm_num
 98755      · rw [if_neg h]; norm_num
 98756    lt_one := fun n => by
 98757      by_cases h : n % 2 = 0
 98758      · rw [if_pos h]; norm_num
 98759      · rw [if_neg h]; norm_num
 98760  
 98761  theorem mixProfile_ratio0 : mixProfile.w 0 / (1 - mixProfile.w 0) = 1 / 2 := by
 98762    rw [show mixProfile.w 0 = 1 / 3 from rfl]
 98763    norm_num
 98764  
 98765  theorem mixProfile_ratio1 : mixProfile.w 1 / (1 - mixProfile.w 1) = 1 / 3 := by
 98766    rw [show mixProfile.w 1 = 1 / 4 from rfl]
 98767    norm_num
 98768  
 98769  /-- os log-ratios realizados no objeto do perfil alternado. -/
 98770  def realizedLog : Set ℝ :=
 98771    {t : ℝ | ∃ r : ℝ, 0 < r ∧ objRatio mixProfile r ∧ t = Real.log r}
 98772  
 98773  theorem log_half_realized : Real.log ((1 : ℝ) / 2) ∈ realizedLog := by
 98774    refine ⟨1 / 2, by norm_num, ?_, rfl⟩
 98775    rw [← mixProfile_ratio0]
 98776    exact omega_ratio_site0 mixProfile
 98777  
 98778  theorem log_third_realized : Real.log ((1 : ℝ) / 3) ∈ realizedLog := by
 98779    refine ⟨1 / 3, by norm_num, ?_, rfl⟩
 98780    rw [← mixProfile_ratio1]
 98781    exact omega_ratio_site1 mixProfile
 98782  
 98783  /-- [KERNEL] ★★★ A MARCA DE III₁ NO OBJETO COMPLETADO: o subgrupo aditivo
 98784      gerado pelos log-ratios REALIZADOS em M_TGL(⅓,¼) é DENSO em ℝ — a
 98785      S-invariante do objeto toca todo ponto (via a marca da pedra 72). -/
 98786  theorem signature_log_dense :
 98787      Dense ((AddSubgroup.closure realizedLog : AddSubgroup ℝ) : Set ℝ) := by
 98788    have hsub : ({Real.log ((1 : ℝ) / 2), Real.log ((1 : ℝ) / 3)} : Set ℝ)
 98789        ⊆ realizedLog := by
 98790      intro t ht
 98791      rcases ht with h | h
 98792      · rw [h]; exact log_half_realized
 98793      · rw [h]; exact log_third_realized
 98794    have hmono := AddSubgroup.closure_mono hsub
 98795    apply Dense.mono _ the_mixing_mark
 98796    exact_mod_cast hmono
 98797  
 98798  /-- [KERNEL] ★★★ A SÍNTESE DA PEDRA 87: a assinatura tipo-III vive DENTRO
 98799      do objeto — ω não-tracial + a escada l^{N+1} em todo andar + o subgrupo
 98800      log-denso dos ratios realizados (perfil ⅓,¼). -/
 98801  theorem signature_in_the_limit :
 98802      (∃ A B : TowerHilbert mixProfile →L[ℂ] TowerHilbert mixProfile,
 98803        A ∈ theFactorObject mixProfile ∧ B ∈ theFactorObject mixProfile
 98804        ∧ omegaState mixProfile (A * B) ≠ omegaState mixProfile (B * A))
 98805      ∧ (∀ (l : ℝ) (hl : 0 < l) (N : ℕ),
 98806          objRatio (constProfile l hl) (l ^ (N + 1)))
 98807      ∧ Dense ((AddSubgroup.closure realizedLog : AddSubgroup ℝ) : Set ℝ) :=
 98808    ⟨omega_not_tracial mixProfile (by
 98809        rw [show mixProfile.w 0 = 1 / 3 from rfl]; norm_num),
 98810     fun l hl N => ladder_in_object l hl N,
 98811     signature_log_dense⟩
 98812  
 98813  end
 98814  
 98815  end TGLExt
 98816  ''',
 98817      "TGLExt/NoNormalTrace.lean":
 98818  r'''import TGLExt.SignatureInTheLimit
 98819  
 98820  set_option autoImplicit false
 98821  set_option linter.unusedSectionVars false
 98822  set_option linter.unusedVariables false
 98823  set_option maxHeartbeats 1000000
 98824  
 98825  /-!
 98826  # A PEDRA 88 — NoNormalTrace: o assassinato do peso normal no objeto
 98827    [TGLExt — v132, Bloco B do PLANO_ULTIMA_FLAG, pedra 1 de 3]
 98828  
 98829  A pedra 86 cunhou M_TGL; a 87 pôs a assinatura dentro dele. Esta pedra mata
 98830  o traço normal DENTRO do objeto completado — a propriedade que o programa
 98831  adotou como definição operacional da parede ("matar também o peso", v119/v120):
 98832  
 98833  * `SeqWOTContinuous` — a continuidade WOT-sequencial em sequências limitadas
 98834    de M: a normalidade genuína (σ-fraca) IMPLICA esta propriedade; matá-la
 98835    para todos os traços mata todo traço normal — o teorema fica MAIS FORTE;
 98836  * ★ `omegaState_seqWOT` — ω É normal neste sentido: a noção NÃO é vácua no
 98837    objeto (a definição morde só o traço — honestidade estrutural);
 98838  * `qMark`/`qMark'`/`uMark` — as marcas de sítio: projeções 1⊗E₀₀, 1⊗E₁₁ e a
 98839    isometria parcial 1⊗E₀₁ que as conjuga; ★ `qMark_partition` — q + q' = 1;
 98840  * ★★ `towerPi_qMark_le` — π(marca) é CONTRAÇÃO (projeção: ‖π(q)ξ‖ ≤ ‖ξ‖);
 98841  * ★★ `inner_qMark_exact` — A FATORIZAÇÃO EXATA: nos vetores da torre,
 98842    ⟨u, π(q_N) v⟩ = μ_{N+1}·⟨u,v⟩ assim que o sítio marcado passa dos andares
 98843    de u e v — o estado-produto não mistura sítios;
 98844  * ★★★ `qMark_wot` — AS MARCAS CONVERGEM WOT A μ·1: exatidão na torre densa
 98845    + contração uniforme ⟹ ⟨ξ, π(q_{s k})η⟩ → μ·⟨ξ,η⟩ em TODO H_φ;
 98846  * ★★ `tracial_halves_qMark` — A MEAÇÃO: todo funcional tracial no fator
 98847    divide a marca ao meio — τ(π q) = τ(π q') e q+q'=1 ⟹ τ(π q) = ½;
 98848  * ★★★ `no_normal_tracial_state_seq` — O ASSASSINATO: μ ≠ ½ ⟹ NENHUM
 98849    funcional tracial normalizado sobre M_TGL é WOT-sequencialmente contínuo —
 98850    a meação diz ½, o limite diz μ, e o kernel recusa a contradição;
 98851  * ★★★ `no_normal_tracial_state_mix` — no OBJETO DA MARCA LOG-DENSA
 98852    (perfil ⅓,¼): M_TGL(⅓,¼) não tem estado tracial normal — o mesmo objeto
 98853    que realiza a S-invariante densa mata o peso;
 98854  * ★★ `no_normal_tracial_state_const` — na escada constante (l ≠ 1): III_λ.
 98855  
 98856  HONESTIDADE (nomeada, sem véu): "sem estado tracial normal" NÃO é ainda
 98857  "fator III₁ pleno" (centro trivial e ausência de PESO semifinito ilimitado
 98858  seguem o programa); é exatamente a definição operacional que o próprio
 98859  programa selou ("o único traço é zero" + a marca densa + o objeto). O gate
 98860  NÃO se move por esta pedra. β jamais literal. Sem sorry, sem axiom.
 98861  -/
 98862  
 98863  namespace TGLExt
 98864  
 98865  open Kronecker Matrix UniformSpace Filter Topology
 98866  open scoped ComplexConjugate
 98867  
 98868  noncomputable section
 98869  
 98870  variable {P : SiteProfile}
 98871  
 98872  /-! ## A — a normalidade sequencial (a definição que a régua permite) -/
 98873  
 98874  /-- [DEF] continuidade WOT-sequencial em sequências limitadas de M. A
 98875      normalidade genuína (σ-fraca) implica esta propriedade em qualquer
 98876      álgebra de von Neumann; portanto "nenhum τ com esta propriedade"
 98877      é um teorema MAIS FORTE que "nenhum τ normal". -/
 98878  def SeqWOTContinuous {FH : Type} [NormedAddCommGroup FH]
 98879      [InnerProductSpace ℂ FH] [CompleteSpace FH]
 98880      (M : VonNeumannAlgebra FH) (τ : (FH →L[ℂ] FH) → ℂ) : Prop :=
 98881    ∀ (T : ℕ → FH →L[ℂ] FH) (Tinf : FH →L[ℂ] FH) (C : ℝ),
 98882      (∀ k, T k ∈ M) → Tinf ∈ M → (∀ k, ‖T k‖ ≤ C) →
 98883      (∀ ξ η : FH, Tendsto (fun k => (inner ℂ ξ (T k η) : ℂ)) atTop
 98884        (nhds (inner ℂ ξ (Tinf η)))) →
 98885      Tendsto (fun k => τ (T k)) atTop (nhds (τ Tinf))
 98886  
 98887  /-- [KERNEL] ★ ω É NORMAL NESTE SENTIDO: o estado vetorial do Nome satisfaz
 98888      a continuidade WOT-sequencial — a noção não é vácua no objeto. -/
 98889  theorem omegaState_seqWOT (P : SiteProfile) :
 98890      SeqWOTContinuous (theFactorObject P) (omegaState P) := by
 98891    intro T Tinf C _ _ _ hwot
 98892    exact hwot (hOmega P) (hOmega P)
 98893  
 98894  /-! ## B — as marcas de sítio e suas leis -/
 98895  
 98896  /-- a marca do sítio N+1: a projeção 1 ⊗ E₀₀ no andar N+1. -/
 98897  def qMark (N : ℕ) : Matrix (chainIdx (N + 1)) (chainIdx (N + 1)) ℂ :=
 98898    (1 : Matrix (chainIdx N) (chainIdx N) ℂ) ⊗ₖ Matrix.single 0 0 1
 98899  
 98900  /-- a marca complementar: 1 ⊗ E₁₁. -/
 98901  def qMark' (N : ℕ) : Matrix (chainIdx (N + 1)) (chainIdx (N + 1)) ℂ :=
 98902    (1 : Matrix (chainIdx N) (chainIdx N) ℂ) ⊗ₖ Matrix.single 1 1 1
 98903  
 98904  /-- a isometria parcial que conjuga as duas: 1 ⊗ E₀₁. -/
 98905  def uMark (N : ℕ) : Matrix (chainIdx (N + 1)) (chainIdx (N + 1)) ℂ :=
 98906    (1 : Matrix (chainIdx N) (chainIdx N) ℂ) ⊗ₖ Matrix.single 0 1 1
 98907  
 98908  theorem single_one_conjT {i j : Fin 2} :
 98909      (Matrix.single i j (1 : ℂ))ᴴ = Matrix.single j i 1 := by
 98910    ext a b
 98911    rw [Matrix.conjTranspose_apply, Matrix.single_apply, Matrix.single_apply]
 98912    by_cases h : i = b ∧ j = a
 98913    · rw [if_pos h, if_pos ⟨h.2, h.1⟩, star_one]
 98914    · rw [if_neg h, if_neg fun hc => h ⟨hc.2, hc.1⟩, star_zero]
 98915  
 98916  /-- [KERNEL] ★ a marca é auto-adjunta. -/
 98917  theorem qMark_star (N : ℕ) : (qMark N)ᴴ = qMark N := by
 98918    unfold qMark
 98919    rw [conjTranspose_kronecker, conjTranspose_one, single_one_conjT]
 98920  
 98921  /-- [KERNEL] ★ a marca é idempotente: uma PROJEÇÃO genuína. -/
 98922  theorem qMark_mul_self (N : ℕ) : qMark N * qMark N = qMark N := by
 98923    unfold qMark
 98924    rw [← Matrix.mul_kronecker_mul, one_mul, Matrix.single_mul_single_same,
 98925      one_mul]
 98926  
 98927  /-- [KERNEL] ★ u·u† = q: a isometria parcial aterrissa na marca. -/
 98928  theorem uMark_mul_star (N : ℕ) : uMark N * (uMark N)ᴴ = qMark N := by
 98929    unfold uMark qMark
 98930    rw [conjTranspose_kronecker, conjTranspose_one, single_one_conjT,
 98931      ← Matrix.mul_kronecker_mul, one_mul, Matrix.single_mul_single_same,
 98932      one_mul]
 98933  
 98934  /-- [KERNEL] ★ u†·u = q': a mesma isometria parte da complementar. -/
 98935  theorem star_mul_uMark (N : ℕ) : (uMark N)ᴴ * uMark N = qMark' N := by
 98936    unfold uMark qMark'
 98937    rw [conjTranspose_kronecker, conjTranspose_one, single_one_conjT,
 98938      ← Matrix.mul_kronecker_mul, one_mul, Matrix.single_mul_single_same,
 98939      one_mul]
 98940  
 98941  theorem single_zero_add_single_one :
 98942      Matrix.single (0 : Fin 2) 0 (1 : ℂ) + Matrix.single 1 1 1
 98943        = (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
 98944    ext a b
 98945    fin_cases a <;> fin_cases b <;>
 98946      simp [Matrix.single_apply, Matrix.one_apply]
 98947  
 98948  /-- [KERNEL] ★ A PARTIÇÃO: q + q' = 1 — as duas faces do sítio somam o Um. -/
 98949  theorem qMark_partition (N : ℕ) :
 98950      qMark N + qMark' N
 98951        = (1 : Matrix (chainIdx (N + 1)) (chainIdx (N + 1)) ℂ) := by
 98952    unfold qMark qMark'
 98953    rw [← Matrix.kronecker_add, single_zero_add_single_one,
 98954      Matrix.one_kronecker_one]
 98955  
 98956  /-! ## C — π é aditiva e homogênea (as leis que faltavam) -/
 98957  
 98958  /-- [KERNEL] ★ π(x+y) = π(x)+π(y): a representação é ADITIVA. -/
 98959  theorem towerPi_add {N : ℕ} (x y : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98960      towerPi P (x + y) = towerPi P x + towerPi P y := by
 98961    ext c
 98962    rw [ContinuousLinearMap.add_apply]
 98963    induction c using Completion.induction_on with
 98964    | hp => apply isClosed_eq <;> fun_prop
 98965    | ih c =>
 98966        obtain ⟨M, b, rfl⟩ := exists_tof c
 98967        have hN : N ≤ N ⊔ M := le_sup_left
 98968        have hM : M ≤ N ⊔ M := le_sup_right
 98969        rw [towerPi_coe, towerPi_coe, towerPi_coe,
 98970          lmulPre_tof_at hN hM, lmulPre_tof_at hN hM, lmulPre_tof_at hN hM,
 98971          tPush_add, add_mul, ← tof_add_same, Completion.coe_add]
 98972  
 98973  /-- [KERNEL] ★ π(c·x) = c·π(x): a representação é HOMOGÊNEA. -/
 98974  theorem towerPi_smul {N : ℕ} (c : ℂ)
 98975      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 98976      towerPi P (c • x) = c • towerPi P x := by
 98977    ext v
 98978    rw [ContinuousLinearMap.smul_apply]
 98979    induction v using Completion.induction_on with
 98980    | hp => apply isClosed_eq <;> fun_prop
 98981    | ih v =>
 98982        obtain ⟨M, b, rfl⟩ := exists_tof v
 98983        have hN : N ≤ N ⊔ M := le_sup_left
 98984        have hM : M ≤ N ⊔ M := le_sup_right
 98985        rw [towerPi_coe, towerPi_coe,
 98986          lmulPre_tof_at hN hM, lmulPre_tof_at hN hM,
 98987          tPush_smul, smul_mul_assoc, ← tof_smul, Completion.coe_smul]
 98988  
 98989  /-! ## D — a contração da projeção -/
 98990  
 98991  /-- [KERNEL] ★ toda projeção da torre age como CONTRAÇÃO no colimite:
 98992      ‖p·v‖² = Re⟨v, p·v⟩ ≤ ‖v‖·‖p·v‖ (Cauchy–Schwarz do pré-Hilbert). -/
 98993  theorem lmulPre_proj_le {F : ℕ} {p : Matrix (chainIdx F) (chainIdx F) ℂ}
 98994      (hst : pᴴ = p) (hid : p * p = p) (v : TowerPre P) :
 98995      ‖lmulPre P p v‖ ≤ ‖v‖ := by
 98996    obtain ⟨B, b, rfl⟩ := exists_tof v
 98997    have hF : F ≤ F ⊔ B := le_sup_left
 98998    have hB : B ≤ F ⊔ B := le_sup_right
 98999    rw [lmulPre_tof_at hF hB]
 99000    set K := F ⊔ B with hK
 99001    set p' := tPush hF p with hp'
 99002    set b' := tPush hB b with hb'
 99003    have hst' : p'ᴴ = p' := by rw [hp', ← tPush_star, hst]
 99004    have hid' : p' * p' = p' := by rw [hp', ← tPush_mul, hid]
 99005    have hvb : (tof P B b : TowerPre P) = tof P K b' := by
 99006      rw [hb', tof_tPush]
 99007    rw [hvb]
 99008    have hsq : ‖(tof P K (p' * b') : TowerPre P)‖ ^ 2
 99009        = (tInner P K b' (p' * b')).re := by
 99010      rw [norm_tof_sq]
 99011      congr 1
 99012      unfold tInner
 99013      rw [conjTranspose_mul, hst', mul_assoc, ← mul_assoc p' p' b', hid']
 99014    have hcs : (tInner P K b' (p' * b')).re
 99015        ≤ ‖(tof P K b' : TowerPre P)‖ * ‖(tof P K (p' * b') : TowerPre P)‖ := by
 99016      have h1 : (tInner P K b' (p' * b')).re ≤ ‖tInner P K b' (p' * b')‖ :=
 99017        Complex.re_le_norm _
 99018      have h2 : ‖tInner P K b' (p' * b')‖
 99019          ≤ ‖(tof P K b' : TowerPre P)‖ * ‖(tof P K (p' * b') : TowerPre P)‖ := by
 99020        rw [← innerPre_tof_same, ← towerPre_inner_def]
 99021        exact norm_inner_le_norm _ _
 99022      exact le_trans h1 h2
 99023    set nw : ℝ := ‖(tof P K (p' * b') : TowerPre P)‖ with hnw
 99024    set nv : ℝ := ‖(tof P K b' : TowerPre P)‖ with hnv
 99025    have hnw0 : 0 ≤ nw := norm_nonneg _
 99026    have hnv0 : 0 ≤ nv := norm_nonneg _
 99027    have hkey : nw ^ 2 ≤ nv * nw := le_trans (le_of_eq hsq) hcs
 99028    rcases eq_or_lt_of_le hnw0 with h0 | h0
 99029    · rw [← h0]; exact hnv0
 99030    · have : nw * nw ≤ nv * nw := by
 99031        calc nw * nw = nw ^ 2 := (sq nw).symm
 99032          _ ≤ nv * nw := hkey
 99033      exact le_of_mul_le_mul_right this h0
 99034  
 99035  /-- [KERNEL] ★★ a contração sobe ao completamento: ‖π(p)ξ‖ ≤ ‖ξ‖. -/
 99036  theorem towerPi_proj_le {F : ℕ} {p : Matrix (chainIdx F) (chainIdx F) ℂ}
 99037      (hst : pᴴ = p) (hid : p * p = p) (ξ : TowerHilbert P) :
 99038      ‖towerPi P p ξ‖ ≤ ‖ξ‖ := by
 99039    induction ξ using Completion.induction_on with
 99040    | hp => exact isClosed_le (by fun_prop) (by fun_prop)
 99041    | ih v =>
````
