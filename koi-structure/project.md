---
id: energy-shaping
title: Перенос EnergyGradMem на предобученные 1–2B бэкбоны и реальные данные
description: Перенос обучаемой energy-функции для query-independent WRITE в fast memory
  с синтетики (MQAR на 4-слойной Llama) на предобученные 1–2B бэкбоны (Gemma-2) и
  реальные данные (d2l_plain_pairs, squad_ext).
updated: '2026-12-14T23:51:50Z'
format: koi/1
card_tags: []
card_tag_colors: {}
git_repo: true
git_sync_branch: koi/research
---

# direction: dir-energygradmem-1-2b

Перенос EnergyGradMem на предобученные 1–2B бэкбоны и реальные данные

Исследование переноса архитектуры EnergyGradMem (обучаемая energy-функция для query-independent WRITE в fast memory) с синтетики (MQAR на 4-слойной Llama) на предобученный 1–2B бэкбон (например, Gemma-2) и реальные данные (`d2l_plain_pairs`, `squad_ext`).

<!-- koi:edge {"type": "direction", "label": "Адаптация и стабилизации для 1–2B бэкбона"} -->

## method: m-egm-kv-shaping

Energy Shaping и гибридные WRITE-цели на KV-retrieval

Сравнение чистой энергии, гибрида `energy+reconstruction` и energy shaping (`rank`, `anchor`) на `N16-K2V2-V62_1M` (4-слойная Llama, `D=128, mem=8, K=2, ilr=0.4`). Все варианты достигают 99,0–99,14% EM, но `anchor=0.001` предотвращает дрейф масштаба энергии (`-1,15` vs `-8,89`) и усиливает спуск энергии за WRITE (`write_delta=-2,14` vs `-0,89`).

<!-- koi:kanban board-egm-kv-shaping -->
| backlog | running | done |
| --- | --- | --- |
|  |  | Energy shaping и гибрид recon+energy на KV N16 <!-- id:kb-kv-n16-shaping-and-hybrid desc:Чистая energy, recon1.0+energy1.0 и shaping (rank=0.01, anchor=0.001) все дают 99,0–99,14% EM; anchor стабилизирует масштаб энергии (-1,15 против -8,89) и удваивает спуск WRITE (-2,14 против -0,89) tags:gpu,kv-retrieval,energy-shaping,anchor --> |

## method: m-egm-1-2b-stabilization

Адаптация EnergyGradMem и стабилизаций для 1–2B бэкбона

Адаптация EnergyGradMem и стабилизаций обучения — сравнение CE и KL outer loss, energy shaping, семплирование WRITE-шагов и `inner_lr` — для предобученного 1–2B бэкбона (Gemma-2) на реальных данных (`d2l_plain_pairs`, `squad_ext`).

### Гипотезы волны 1 (база: KL, 5k шагов, d2l_bow_f1=0.4456 / rouge_l_f1=0.4524)

1. **Послойная энергия (`use_layerwise_energy=true`):** в базе с `between_layers` LoRA энергия считается только по последнему слою, а градиент WRITE насыщается (`inner_grad_norm ~ 91.6` при `inner_clip_norm=1.0`). Отдельные energy-головы на каждом слое дадут прямой локальный сигнал всем адаптерам памяти и повысят `d2l_bow_f1` / `rouge_l_f1` ≥ +1.0 п.п. без деградации сходимости WRITE. Статус: `untested`.
2. **Гибридная запись energy + reconstruction (`write_objective=energy_with_reconstruction`):** чистая энергия из случайной инициализации может терять лексическую точность, критичную для extractive QA. Добавление реконструкционной CE (`1.0*CE + 1.0*energy`) заякорит WRITE-траекторию на фактах контекста и повысит `d2l_bow_f1` / `rouge_l_f1` ≥ +1.0 п.п. Статус: `untested`.
3. **Многошаговый WRITE (`K=2`, `last_K_second_order=2`):** при `K=1` и `inner_clip_norm=1.0` память сдвигается лишь на `1.5%` нормы (`delta_mem_norm=1.86` при `mem_norm=123.8`). Два шага WRITE удвоят горизонт оптимизации памяти и повысят `d2l_bow_f1` / `rouge_l_f1` ≥ +1.0 п.п. без нефинитных градиентов. Статус: `untested`.

<!-- koi:kanban board-egm-1-2b-stabilization -->
| backlog | running | done |
| --- | --- | --- |
| Послойная энергия для between-layers LoRA на Gemma-2 <!-- id:kb-d2l-layerwise-energy desc:Проверка use_layerwise_energy=true против KL-базы (5k шагов, d2l_bow_f1=0.4456, rouge_l_f1=0.4524) на SR004 a100.4gpu tags:gpu,gemma,d2l,layerwise-energy --> |  | Сравнение внешней дивергенции Кульбака–Лейблера и кросс-энтропии для энергетической записи памяти на Gemma-2 <!-- id:kb-d2l-kl-vs-ce created:2026-12-14T00:32:00Z updated:2026-12-14T12:42:00Z desc:Внешняя KL превзошла CE на +0,52 п.п. (90,60% против 90,08%) без нефинитных градиентов; порог +1,0 п.п. не достигнут (refuted), но KL выбрана базовой функцией потерь tags:gpu,gemma,d2l,outer-loss --> |
| Гибридный WRITE energy+reconstruction на Gemma-2 <!-- id:kb-d2l-energy-with-recon desc:Проверка write_objective=energy_with_reconstruction против KL-базы (5k шагов, d2l_bow_f1=0.4456, rouge_l_f1=0.4524) на SR004 a100.4gpu tags:gpu,gemma,d2l,write-objective --> |  |  |
| Двухшаговый WRITE (K=2) на Gemma-2 <!-- id:kb-d2l-write-k2 desc:Проверка K=2, last_K_second_order=2 против KL-базы (5k шагов, d2l_bow_f1=0.4456, rouge_l_f1=0.4524) на SR004 a100.4gpu tags:gpu,gemma,d2l,write-k2 --> |  |  |

## method: m-egm-mqar-scaling

Масштабирование EnergyGradMem на MQAR (N8 → N16 → N32)

Исследование сходимости energy WRITE и curriculum-инициализации на синтетическом MQAR (`V=8192`). Показано, что при росте сложности до `N32` обучение с нуля коллапсирует, тогда как curriculum-инициализация с `N16` в сочетании с `K_sampling(1–4)` и `ilr_sampling(0.1–2.5)` восстанавливает 93,10% all-queries EM.

<!-- koi:kanban board-egm-mqar-scaling -->
| backlog | running | done |
| --- | --- | --- |
|  |  | Сходимость EnergyGradMem на MQAR N8 и N16 <!-- id:kb-mqar-n8-n16-convergence desc:На N8 и N16 (4-слойная Llama, D=256, mem=8, K=2) K_sampling и stepalign=0.1 достигают 99,0–99,5% EM (99,9% token acc), но на N8 1 из 3 сидов коллапсировал в inner_loss=0 tags:gpu,mqar,convergence,seed-variance --> |
|  |  | Curriculum-инициализация N16 → N32 на MQAR <!-- id:kb-mqar-n32-curriculum-init desc:На MQAR N32 обучение с нуля со stepalign=0.1 провалилось (2 сида: EM 0%, token acc 2,87%), а init с N16 + Ksample(1-4) + ilr(0.1-2.5) дал 93,10% all-queries EM (99,77% token acc) tags:gpu,mqar,curriculum,k-sampling --> |

## method: m-egm-squad-1b-transfer

Перенос EnergyGradMem на SQuAD (Llama-3.2-1B и Gemma-2)

Оценка переноса energy WRITE и LoRA fast memory на SQuAD (`squad_ext`, `squad_grouped`, `squad`). На `squad_ext` (Llama-3.2-1B) energy WRITE резко превзошёл reconstruction (73,44% vs 4,65% unseen token acc). На `squad_grouped` (Gemma-2-2B, `r=16`, `Ksample`) зафиксирована нестабильность обучения, мотивировавшая переход на `d2l_pair`, `r=8` и `finiteguard`.

<!-- koi:kanban board-egm-squad-1b-transfer -->
| backlog | running | done |
| --- | --- | --- |
|  |  | Energy против reconstruction на SQuAD (Llama-3.2-1B) <!-- id:kb-squad-ext-energy-vs-recon desc:На squad_ext (between_layers LoRA r=16, K=1, ilr=0.4) energy WRITE дал 73,44% unseen token acc и 29,28% EM (46,75% heldout EM) против 4,65% и 0,65% у reconstruction tags:gpu,llama32,squad_ext,write-objective --> |
|  |  | Диагностика нестабильности Gemma-2 на squad_grouped <!-- id:kb-squad-grouped-gemma-instability desc:Пробы finite_probe и postspike (Gemma-2-2B, r=16, Ksample 1-4, FP32) не сошлись: unseen token acc 0,55% и 2,39%, EM 0%, loss 14,66–16,66; обоснован переход на d2l_pair и r=8 tags:gpu,gemma,squad_grouped,stability --> |
|  |  | Self-distillation и write LoRA на SQuAD (4-layer) <!-- id:kb-squad-4layer-sd desc:На 4-слойной Llama (D=256, mem=8, K=1) energy WRITE и frozen+write_lora SD дали 48,61% token acc (10,49% EM); sd_klt1.0 снизил EM до 7,81% tags:gpu,llama,squad,self-distill --> |
