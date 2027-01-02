import TGLExt.OInversoDaCauda
import TGLExt.AOrdemFielDiscreta

set_option autoImplicit false

/-!
# Adaptador da leitura da onda para a ordem fiel discreta

`parDaOnda φ a w` conserva a palavra `w` e ordena as letras pela coordenada real
`leituraDaOnda φ a w`, da maior para a menor. Se essa coordenada já for fiel, a lista discreta do
par é fiel. A lista sempre é uma permutação de `List.finRange n`, portanto não tem repetições e tem
comprimento `n`.

**Limites exatos.** Este não é um candidato `FormulaCrua → List Bool × List ℕ`, não define uma TM2
e não resolve `AFronteira`. A altura `a` e a palavra `w` permanecem entradas. A leitura usa números
reais, e `parDaOnda` é não computável; o teorema de fidelidade também exige como hipótese a
fidelidade da coordenada original, em vez de produzi-la.

`nem_para_frente_nem_para_tras` não fornece, sozinho, um contraexemplo para a lista adaptada. A
volta disponível, `da_lista_fiel_a_coordenada_fiel`, constrói uma coordenada nova a partir da
lista; ela não restabelece `OrdemFiel` para a `leituraDaOnda` original. Por isso este módulo não
afirma a implicação reversa injustificada nem `¬ OrdemFielDiscreta` para o par adaptado.
-/

namespace TGLExt.Kimi.AAdaptadorDaOndaParaAOrdem

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AOrdemFielEOsCortes TGLExt.AOrdemFielDiscreta
open TGLExt.OInversoDaCauda

variable {n : ℕ}

/-- O par da onda: a palavra de referência e as letras ordenadas pela leitura real da onda. -/
noncomputable def parDaOnda (φ : CNF n) (a : ℝ) (w : Fin n → Bool) :
    (Fin n → Bool) × List (Fin n) :=
  (w, ordemDaCoordenada (leituraDaOnda φ a w))

/-- Versão com a palavra de referência padrão, falsa em toda letra. -/
noncomputable def parDaOndaFalso (φ : CNF n) (a : ℝ) : (Fin n → Bool) × List (Fin n) :=
  parDaOnda φ a (fun _ => false)

/-- Se a leitura da onda é uma coordenada fiel, o par adaptado é uma ordem fiel discreta. -/
theorem parDaOnda_fiel (φ : CNF n) (a : ℝ) (w : Fin n → Bool)
    (h : OrdemFiel φ w (leituraDaOnda φ a w)) :
    OrdemFielDiscreta φ (parDaOnda φ a w).1 (parDaOnda φ a w).2 := by
  exact da_coordenada_fiel_a_lista_fiel φ w (leituraDaOnda φ a w) h

/-- A lista adaptada não tem letras repetidas, sem qualquer hipótese de fidelidade. -/
theorem parDaOnda_sem_repeticao (φ : CNF n) (a : ℝ) (w : Fin n → Bool) :
    (parDaOnda φ a w).2.Nodup := by
  exact ordemDaCoordenada_nodup (leituraDaOnda φ a w)

/-- A lista adaptada tem exatamente `n` letras. -/
theorem parDaOnda_comprimento (φ : CNF n) (a : ℝ) (w : Fin n → Bool) :
    (parDaOnda φ a w).2.length = n := by
  change (ordemDaCoordenada (leituraDaOnda φ a w)).length = n
  rw [(ordemDaCoordenada_perm (leituraDaOnda φ a w)).length_eq, List.length_finRange]

/-- Especialização da conversão à palavra falsa em toda letra. -/
theorem parDaOndaFalso_fiel (φ : CNF n) (a : ℝ)
    (h : OrdemFiel φ (fun _ => false) (leituraDaOnda φ a (fun _ => false))) :
    OrdemFielDiscreta φ (parDaOndaFalso φ a).1 (parDaOndaFalso φ a).2 := by
  exact parDaOnda_fiel φ a (fun _ => false) h

/-- A lista da versão com palavra falsa não tem repetições. -/
theorem parDaOndaFalso_sem_repeticao (φ : CNF n) (a : ℝ) :
    (parDaOndaFalso φ a).2.Nodup := by
  exact parDaOnda_sem_repeticao φ a (fun _ => false)

/-- A lista da versão com palavra falsa tem exatamente `n` letras. -/
theorem parDaOndaFalso_comprimento (φ : CNF n) (a : ℝ) :
    (parDaOndaFalso φ a).2.length = n := by
  exact parDaOnda_comprimento φ a (fun _ => false)

#print axioms parDaOnda_fiel
#print axioms parDaOnda_sem_repeticao
#print axioms parDaOnda_comprimento
#print axioms parDaOndaFalso_fiel
#print axioms parDaOndaFalso_sem_repeticao
#print axioms parDaOndaFalso_comprimento

end TGLExt.Kimi.AAdaptadorDaOndaParaAOrdem
