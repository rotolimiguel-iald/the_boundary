#!/usr/bin/env bash
# Audita os axiomas de TODA declaração dos módulos dados (Lean.collectAxioms), sem depender de
# linhas `#print axioms` nos arquivos: as formas seladas da v419 não as trazem.
# Uso (na pasta do lake): auditoria_de_toda_declaracao.sh ROTULO Modulo.A Modulo.B ...
# Aceita só propext, Classical.choice e Quot.sound. Imprime, por módulo, declarações e teoremas.
set -euo pipefail
ROTULO="$1"; shift
A="OficinaAudit_${ROTULO}.lean"
{
  echo "import Lean"
  for m in "$@"; do echo "import $m"; done
  echo "open Lean Elab Command"
  echo "def modulosDaOficina : Array Name := #["
  first=1
  for m in "$@"; do
    if [ $first = 1 ]; then first=0; else echo ","; fi
    printf '  `%s' "$m"
  done
  echo ""
  echo "]"
  cat <<'LEAN'
#eval show CommandElabM Unit from do
  let env ← getEnv
  let trio : Array Name := #[``propext, ``Classical.choice, ``Quot.sound]
  let mut idx : Std.HashMap Nat Name := {}
  for m in modulosDaOficina do
    match env.getModuleIdx? m with
    | some i => idx := idx.insert i.toNat m
    | none => throwError "modulo ausente: {m}"
  let mut decl : Std.HashMap Name Nat := {}
  let mut thm : Std.HashMap Name Nat := {}
  let mut fora : Std.HashMap Name Nat := {}
  let mut nDecl := 0
  let mut nThm := 0
  let mut nFora := 0
  for (c, i) in env.const2ModIdx.toList do
    if let some m := idx[i.toNat]? then
      nDecl := nDecl + 1
      decl := decl.insert m (decl.getD m 0 + 1)
      if let some (.thmInfo _) := env.find? c then
        nThm := nThm + 1
        thm := thm.insert m (thm.getD m 0 + 1)
      let axs ← collectAxioms c
      let f := axs.filter (fun a => !trio.contains a)
      unless f.isEmpty do
        nFora := nFora + 1
        fora := fora.insert m (fora.getD m 0 + 1)
        logInfo m!"FORA_DO_TRIO {c}: {f}"
  for m in modulosDaOficina do
    logInfo m!"AUDITORIA {m} declaracoes={decl.getD m 0} teoremas={thm.getD m 0} fora_do_trio={fora.getD m 0}"
  logInfo m!"AUDITORIA_TOTAL modulos={modulosDaOficina.size} declaracoes={nDecl} teoremas={nThm} fora_do_trio={nFora}"
LEAN
} > "$A"
lake env lean "$A" 2>&1 | tee "audit_${ROTULO}.txt"
if grep -nE ": error" "audit_${ROTULO}.txt"; then echo "VERDICT: FAIL ($ROTULO)"; exit 1; fi
grep -q "AUDITORIA_TOTAL .* fora_do_trio=0" "audit_${ROTULO}.txt" || { echo "VERDICT: FAIL (axioma fora do trio, $ROTULO)"; exit 1; }
# módulo só de #print axioms (como Pareamento418.AuditPR) não tem declaração própria: só se avisa
grep -E "AUDITORIA .* declaracoes=0 " "audit_${ROTULO}.txt" | sed 's/^/aviso, sem declaração própria: /' || true
grep -oE "AUDITORIA_TOTAL .*" "audit_${ROTULO}.txt" | tail -1 > "total_${ROTULO}.txt"
cat "total_${ROTULO}.txt"
