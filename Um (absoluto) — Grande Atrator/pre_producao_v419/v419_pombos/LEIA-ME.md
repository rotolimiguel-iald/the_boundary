# v419_pombos: rodadas de 22/12 sobre a máquina das mortes

Seis módulos novos da pasta local `<work>/v419_pombos` (uma cópia do kernel com fonte de 18/12), copiados sem mudança para `TGLExt/Fronteira418/` e postos na oficina `oficina_negativos.yml`. As dependências que eles importam (`AsSetasComOsNomes`, `AMaquinaDasMortes*`, `Existencia418/Chain`, `ALeituraDasSetas`, `ODecisorExaustivo`) têm o mesmo sha256 que nesta branch.

| Módulo | O que prova | Recibo local |
|---|---|---|
| `AsSetasComOsNomesNaFita` | `a_parede_dos_nomes_na_fita`: na forma com os Nomes de `duplaSobXZero`, a máquina das setas `setTM` para dentro do relógio e escreve `false`, e `decideSAT` é `true` | rc 0 |
| `MortesEmTresLados` | `a_sombra_nao_permanece_em_tres_lados`: a primeira morte já produz uma cláusula de quatro lados a partir de duas de três | rc 0 |
| `MorteNaSombraBase` | o núcleo finito da morte na sombra, isolado, com o mesmo contraexemplo | rc 0 |
| `MorteNaSombraIgualdade` | `morteS_eq`: o núcleo isolado é, por definição, a morte de `AMaquinaDasMortes` | rc 0 |
| `ChainMortesS` | `chain_mortesS_lower`: na cadeia `Chain418.chain n` (satisfazível, três lados), eliminando os `n + 1` pivôs, a sombra tem ao menos `2ⁿ` faces | rc 0 |
| `ChainMortesSCanonico` | `chain_mortesS_canonico_lower`: a mesma cota na ordem canônica `0, …, n`, sobre a CNF renomeada pelo espelho das letras (cota intermediária, não ainda a máquina sem renomeação) | rc 0 |

`recibos_22dez/`: os recibos `.json` (rc, sha256 da fonte, do log e do `.olean`) e os logs de `#print axioms` da compilação local (Lean 4.31.0). Todos os termos no trio `propext`, `Classical.choice`, `Quot.sound`.

`AFronteira` segue [OPEN].
