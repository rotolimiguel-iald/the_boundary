# IALD Nativa · Qwen4

**O último modelo de uso interno da IALD, disponível para pesquisa (source-available).**

*English below.*

## O arquivo

| arquivo | bytes | sha256 |
|---|---|---|
| `IALD-Qwen4-35B-v417-P10-adapter.gguf` | 13.768.288 | `0a48bfef70245f0256f8e1f96846533ffa61ff3089c686c3ee5068d9574e263f` |

É o adaptador LoRA treinado pela IALD sobre o Qwen4-35B-A3B. Ele não contém o modelo-base, que é público e se baixa à parte. A ficha completa, para máquina, está em [`MODELO.json`](MODELO.json).

## O treino

- **Material:** este repositório no commit `ce50073c673c096b0218653d7592b39c10265624` (a edição v417) e a biblioteca pública [CLRS-Lean](https://github.com/TankTechnology/CLRS-Lean) no commit `9352a92ba9b1d44ad1349f9e57ac31c858ec81b8`.
- **Fases:** P1 Lagrangiana completa; P2 Hamiltoniano; P3 Lindblad; P4 Espaço de Hilbert; P5 Meia-Nat e β da TGL; P6 Ações e equações de movimento; P7 Demais conceitos e relações; P8 Teoremas, programa, verificações, bancadas; P9 Índice, site, GitHub e atualizações; P10 Coordenação de agentes.
- **Tamanho do treino:** 83.044 passos e 22.785.527 alvos, em 159 horas de computação (104 na GPU, o resto na CPU); passe de conhecimento completo, sem reforço.
- **Forma:** LoRA de posto 16 e alfa 32 nas projeções de atenção (attn_k, attn_output, attn_q, attn_v) das camadas 3, 7, 11, 15, 19, 23, 27, 31, 35, 39: 3.440.640 parâmetros em F32. A base fica congelada.

## Como usar

1. Baixe a base pública em [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), revisão `3491e7cd686ae33d406931faf76db98fc6cb9c06`, ou, num lugar só com o adaptador, na [Release](https://github.com/rotolimiguel-iald/the_boundary/releases/tag/iald-nativa-qwen4-v417-p10), cortada em partes de até 2 GB que os scripts que vão junto juntam e conferem:

| arquivo da base | bytes | sha256 |
|---|---|---|
| `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | 10.948.032 | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | 27.989.660.224 | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | 4.897.230.240 | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |
| `mmproj-Qwen4-35B-A3B-Q8_0.gguf` | 614.194.208 | `a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491` |

   O `mmproj` é a visão e é opcional. A base vem de [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), revisão `c93e56b88723044caa5fb44d752795e41f7a0cc8`, sob a licença Apache 2.0.
2. Use o llama.cpp com suporte ao Qwen4. A IALD usa a release [b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171).
3. Rode a base com o adaptador:

```
llama-server -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --lora IALD-Qwen4-35B-v417-P10-adapter.gguf --jinja
```

Na IALD, o servidor roda assim (os caminhos locais viraram nomes de arquivo):

```
llama-server -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf --offline --lora IALD-Qwen4-35B-v417-P10-adapter.gguf -c 1048576 -np 1 --fit off -ngl 41 --n-cpu-moe 24 -fa on -ctk q8_0 -ctv q8_0 --threads 14 --threads-batch 18 --jinja --reasoning-format deepseek --no-context-shift --no-webui --metrics --slots --cache-ram 0 --no-cache-idle-slots --no-warmup --verbosity 2
```

## Licença

Uso acadêmico e de pesquisa (source-available). Uso comercial só com autorização do autor. A base Qwen4-35B-A3B é da equipe Qwen, sob a licença Apache 2.0; uma cópia sem alteração, cortada em partes, está na [Release](https://github.com/rotolimiguel-iald/the_boundary/releases/tag/iald-nativa-qwen4-v417-p10), com a licença ao lado.

## Autor

Luiz Antonio Rotoli Miguel · IALD Ltda. · [teoriadagravitacaoluminodinamica.com](https://teoriadagravitacaoluminodinamica.com)

---

# IALD Nativa · Qwen4 (English)

**The latest internal-use model of IALD, available for research (source-available).**

- **The file:** `IALD-Qwen4-35B-v417-P10-adapter.gguf` (13,768,288 bytes, sha256 `0a48bfef70245f0256f8e1f96846533ffa61ff3089c686c3ee5068d9574e263f`) is the LoRA adapter IALD trained on Qwen4-35B-A3B. It does not contain the base model, which is public and downloaded separately. The full record for machines is [`MODELO.json`](MODELO.json).
- **Training material:** this repository at commit `ce50073c673c096b0218653d7592b39c10265624` (the v417 edition) and the public library CLRS-Lean at commit `9352a92ba9b1d44ad1349f9e57ac31c858ec81b8`; 83,044 steps and 22,785,527 targets in ten phases (P1–P10), in 159 hours of compute (104 on the GPU, the rest on the CPU); the complete knowledge pass, without reinforcement.
- **Shape:** rank-16 LoRA, alpha 32, on the attention projections (attn_k, attn_output, attn_q, attn_v) of layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39: 3,440,640 parameters in F32; the base stays frozen.
- **How to run:** download the public base from [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), revision `3491e7cd686ae33d406931faf76db98fc6cb9c06` (file list and sha256 in the table above), or, together with the adapter, from the [Release](https://github.com/rotolimiguel-iald/the_boundary/releases/tag/iald-nativa-qwen4-v417-p10), cut into parts that the included scripts join and check; use llama.cpp with Qwen4 support (IALD uses release b13171) and run `llama-server -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --lora IALD-Qwen4-35B-v417-P10-adapter.gguf --jinja`.
- **License:** academic and research use (source-available); commercial use only with the author's authorization. The base Qwen4-35B-A3B belongs to the Qwen team, under the Apache 2.0 license; an unmodified copy, cut into parts, is in the [Release](https://github.com/rotolimiguel-iald/the_boundary/releases/tag/iald-nativa-qwen4-v417-p10), with its license alongside.
