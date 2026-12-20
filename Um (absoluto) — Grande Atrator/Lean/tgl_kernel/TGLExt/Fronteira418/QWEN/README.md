# QWEN: a Lagrangiana da TGL (20/12/2026), integrada ao kernel

Módulos do Qwen, reescritos para compilar no kernel e ligados à fórmula e à fita. Os originais, sem
alteração, estão em `pre_producao_v418/qwen_lagrangiana/` (não compilam: `TiposBase.lean` chegou vazio;
fórmula e cláusulas eram variáveis independentes; `λ` é palavra reservada; havia `sorry` e axiomas).

Compila na oficina `.github/workflows/oficina_qwen.yml` (`lake build` + `#print axioms` em todo termo
público; axiomas só do trio `propext`, `Classical.choice`, `Quot.sound`). Sem sorry, sem axioma novo.

| Módulo | O que prova |
|---|---|
| `TiposBase` | `Clause`/`Formula` = `Clausula`/`CNF` do kernel; `decideSAT φ` = o `decideSAT` da fita sobre `aFormulaNaFita φ`; `decideSAT_iff` (↔ `SAT φ`) |
| `ConstantesTGL` | `β_TGL c = betatgl c` = o acoplamento `TGLCoupling` (runtime, α·√e); `β_TGL_pos`, `β_TGL_lt_one` viram teoremas |
| `ALagrangianaDaTGL` | `teoremaDoGap`, `o_gap_e_um` (sem Nome, `1 ≤ L` uniforme); ★ `ponteComDecideSAT` (`dual φ 0 = 0 ↔ Nome`); `eusounadaEresiduoZero` (existencial); paredes dos enunciados originais; ★★ `a_lagrangiana_na_fita_e_a_fronteira` (⇔ `AFronteira`) |
| `PombosFechamento` | `phpVerdadeira` (sem a diagonal); `PHP_insatisfativel`; `phpVerdadeira_tem_nome` (p ≤ b); ★ `a_diagonal_muda_o_sentido` (a família `phpCNF` do Kimi não é a de Haken) |
| `ADagonalDosNegativos` | `HessianaNegativa` construída; parede `hessiana_nao_e_semidefinida` |
| `ConexaoKMSGKLS` | gerador `G = β_TGL (P − 1)`: autovalores `0` e `−betatgl`; parede `o_projetor_le_o_nome` |
| `MapaDeBloqueios` | os 7 bloqueios: 6 fechados em teorema, 1 [OPEN] (`AFronteira`); `o_mapa_em_teorema` |

`AFronteira` segue [OPEN].
