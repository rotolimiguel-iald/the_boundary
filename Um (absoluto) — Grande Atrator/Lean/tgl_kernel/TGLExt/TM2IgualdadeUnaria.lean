import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Machine

set_option autoImplicit false

/-!
# Igualdade de índices unários numa TM2 concreta

Primeira peça da procura estrutural de nós: dois índices `a` e `b` são apresentados
como `false^a`, um separador `true` e `false^b`. Dois contadores guardam os índices;
a comparação consome ambos e limpa o eventual restante antes de responder.
-/

noncomputable section

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

namespace TGLExt.TM2IgualdadeUnaria

/-- A entrada de um par de índices, em unário e com um separador. -/
def codificaPar (p : ℕ × ℕ) : List Bool :=
  List.replicate p.1 false ++ true :: List.replicate p.2 false

/-- A saída booleana ocupa exatamente uma célula. -/
def codificaSaida (b : Bool) : List Bool := [b]

/-- Controle finito da máquina de igualdade. -/
inductive Rotulo where
  | primeira | incPrimeira | segunda | incSegunda
  | compara | esquerdaZero | esquerdaRestante
  | limpaEsquerda | limpaDireita
  | respondeIgual | respondeDiferente | halt
  deriving DecidableEq, Fintype

/-- Programa finito que lê os dois índices e compara os dois contadores. -/
def programa : Program Bool Bool where
  Label := Rotulo
  main := .primeira
  op
    | .primeira => .popInput .compara fun b => if b then .segunda else .incPrimeira
    | .incPrimeira => .inc₁ .primeira
    | .segunda => .popInput .compara fun b => if b then .segunda else .incSegunda
    | .incSegunda => .inc₂ .segunda
    | .compara => .dec₁ .esquerdaZero .esquerdaRestante
    | .esquerdaZero => .dec₂ .respondeIgual .limpaDireita
    | .esquerdaRestante => .dec₂ .limpaEsquerda .compara
    | .limpaEsquerda => .dec₁ .respondeDiferente .limpaEsquerda
    | .limpaDireita => .dec₂ .respondeDiferente .limpaDireita
    | .respondeIgual => .pushOutput true .halt
    | .respondeDiferente => .pushOutput false .halt
    | .halt => .halt

/-- Configuração com apenas a entrada, a saída e os dois contadores explicitados. -/
def cfg (rotulo : Rotulo) (entrada : List Bool) (esquerda direita : ℕ)
    (buffer : Option Bool := none) (teste : Bool := false)
    (saida : List Bool := []) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := List.replicate esquerda ()
    counter₂ := List.replicate direita () }

/-- Número exato de passos sobre a codificação válida de um par. -/
def passos (a b : ℕ) : ℕ := 3 * a + 3 * b + 6

/-- A leitura da primeira face termina no separador, com o primeiro índice somado ao contador. -/
private theorem primeira_eval (a b esquerda : ℕ) (buffer : Option Bool) :
    (flip Option.bind (step programa))^[2 * a + 1]
      (some (cfg .primeira
        (List.replicate a false ++ true :: List.replicate b false) esquerda 0 buffer)) =
    some (cfg .segunda (List.replicate b false) (esquerda + a) 0 (some true)) := by
  induction a generalizing esquerda buffer with
  | zero => rfl
  | succ a ih =>
      rw [show 2 * (a + 1) + 1 = (2 * a + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[2 * a + 1]
        (some (cfg .primeira
          (List.replicate a false ++ true :: List.replicate b false)
          (esquerda + 1) 0 (some false))) = _
      simpa only [Nat.add_assoc, Nat.add_comm 1 a] using ih (esquerda + 1) (some false)

/-- A segunda face é contada e a entrada termina no início da comparação. -/
private theorem segunda_eval (a b direita : ℕ) (buffer : Option Bool) :
    (flip Option.bind (step programa))^[2 * b + 1]
      (some (cfg .segunda (List.replicate b false) a direita buffer)) =
    some (cfg .compara [] a (direita + b)) := by
  induction b generalizing direita buffer with
  | zero => rfl
  | succ b ih =>
      rw [show 2 * (b + 1) + 1 = (2 * b + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[2 * b + 1]
        (some (cfg .segunda (List.replicate b false) a (direita + 1) (some false))) = _
      simpa only [Nat.add_assoc, Nat.add_comm 1 b] using ih (direita + 1) (some false)

/-- Limpar a esquerda, responder `false` e executar a parada final. -/
private theorem limpaEsquerdaResponde_eval (a : ℕ) (teste : Bool) :
    (flip Option.bind (step programa))^[a + 3]
      (some (cfg .limpaEsquerda [] a 0 none teste)) =
    some (haltCfg programa (codificaSaida false)) := by
  induction a generalizing teste with
  | zero => rfl
  | succ a ih =>
      rw [show a + 1 + 3 = (a + 3) + 1 by omega, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[a + 3]
        (some (cfg .limpaEsquerda [] a 0 none true)) = _
      exact ih true

/-- Limpar a direita, responder `false` e executar a parada final. -/
private theorem limpaDireitaResponde_eval (b : ℕ) (teste : Bool) :
    (flip Option.bind (step programa))^[b + 3]
      (some (cfg .limpaDireita [] 0 b none teste)) =
    some (haltCfg programa (codificaSaida false)) := by
  induction b generalizing teste with
  | zero => rfl
  | succ b ih =>
      rw [show b + 1 + 3 = (b + 3) + 1 by omega, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[b + 3]
        (some (cfg .limpaDireita [] 0 b none true)) = _
      exact ih true

/-- A comparação consome os pares iguais e responde exatamente a igualdade dos índices. -/
private theorem compara_eval (a b : ℕ) :
    (flip Option.bind (step programa))^[a + b + 4]
      (some (cfg .compara [] a b)) =
    some (haltCfg programa (codificaSaida (decide (a = b)))) := by
  induction a generalizing b with
  | zero =>
      cases b with
      | zero => rfl
      | succ b =>
          rw [show 0 + (b + 1) + 4 = (b + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step programa))^[b + 3]
            (some (cfg .limpaDireita [] 0 b none true)) = _
          simpa [codificaSaida] using limpaDireitaResponde_eval b true
  | succ a ih =>
      cases b with
      | zero =>
          rw [show a + 1 + 0 + 4 = (a + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step programa))^[a + 3]
            (some (cfg .limpaEsquerda [] a 0 none true)) = _
          simpa [codificaSaida] using limpaEsquerdaResponde_eval a true
      | succ b =>
          rw [show a + 1 + (b + 1) + 4 = (a + b + 4) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step programa))^[a + b + 4]
            (some (cfg .compara [] a b)) = _
          simpa using ih b

/-- Execução da primeira fase a partir da configuração inicial. -/
private def primeira_run (a b : ℕ) :
    EvalsToInTime (step programa) (initialCfg programa (codificaPar (a, b)))
      (some (cfg .segunda (List.replicate b false) a 0 (some true))) (2 * a + 1) := by
  refine ⟨⟨2 * a + 1, ?_⟩, le_rfl⟩
  simpa [codificaPar, cfg, initialCfg, programa] using primeira_eval a b 0 none

/-- Execução da segunda fase. -/
private def segunda_run (a b : ℕ) :
    EvalsToInTime (step programa)
      (cfg .segunda (List.replicate b false) a 0 (some true))
      (some (cfg .compara [] a b)) (2 * b + 1) := by
  refine ⟨⟨2 * b + 1, ?_⟩, le_rfl⟩
  simpa using segunda_eval a b 0 (some true)

/-- Execução da comparação até a parada com o bit exato. -/
private def compara_run (a b : ℕ) :
    EvalsToInTime (step programa) (cfg .compara [] a b)
      (some (haltCfg programa (codificaSaida (decide (a = b))))) (a + b + 4) := by
  exact ⟨⟨a + b + 4, compara_eval a b⟩, le_rfl⟩

/-- A execução inteira, da codificação do par ao bit de igualdade. -/
def igualdade_run (a b : ℕ) :
    EvalsToInTime (step programa) (initialCfg programa (codificaPar (a, b)))
      (some (haltCfg programa (codificaSaida (decide (a = b))))) (passos a b) := by
  let ateSegunda := EvalsToInTime.trans (step programa)
    (2 * a + 1) (2 * b + 1) _ _ _ (primeira_run a b) (segunda_run a b)
  let completo := EvalsToInTime.trans (step programa)
    ((2 * b + 1) + (2 * a + 1)) (a + b + 4) _ _ _ ateSegunda (compara_run a b)
  have htempo : a + b + 4 + ((2 * b + 1) + (2 * a + 1)) = passos a b := by
    simp [passos]
    omega
  rw [← htempo]
  exact completo

/-- A máquina compilada produz exatamente o bit dentro do número declarado de passos. -/
def saida_exata (a b : ℕ) :
    Turing.TM2OutputsInTime (compile programa) (codificaPar (a, b))
      (some (codificaSaida (decide (a = b)))) (passos a b) := by
  simpa [Turing.TM2OutputsInTime] using
    compile_evalsToInTime programa (igualdade_run a b)

/-- Uma TM2 concreta decide a igualdade de índices unários em tempo linear. -/
noncomputable def computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPar codificaSaida
      (fun p : ℕ × ℕ => decide (p.1 = p.2)) where
  tm := compile programa
  inputAlphabet := Equiv.refl Bool
  outputAlphabet := Equiv.refl Bool
  time := 3 * Polynomial.X + 3
  outputsFun
    | (a, b) => by
        simp only [compile, Equiv.refl]
        simp only [List.map_id]
        have htempo : (3 * Polynomial.X + 3).eval (codificaPar (a, b)).length =
            passos a b := by
          simp [codificaPar, passos, Polynomial.eval_add, Polynomial.eval_mul,
            Polynomial.eval_X]
          omega
        rw [htempo]
        exact saida_exata a b

#print axioms TGLExt.TM2IgualdadeUnaria.igualdade_run
#print axioms TGLExt.TM2IgualdadeUnaria.saida_exata
#print axioms TGLExt.TM2IgualdadeUnaria.computaEmTempoPolinomial

end TGLExt.TM2IgualdadeUnaria
