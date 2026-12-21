# Research documentation

Use this page to find the explanation, evidence or instructions you need. The [project README](../README.md) connects the investigation; the [Overleaf manuscript](https://www.overleaf.com/project/6ab8535fb63c8540bed7e56f) develops its written argument.

## How these documents work together

| Reader question | Starting point |
| --- | --- |
| Where is the paper we are writing? | [Manuscript drafts and figures](manuscript/README.md), including the short and in-depth PDFs and their dated TeX sources. |
| Where are the classroom submission files? | [Presentation](course/Team6-multimodal-bio-fusion-CAP6942-classroom-presentation.pptx), [report PDF](<course/Team6-multimodal-bio-fusion-CAP6942-team final project report.pdf>), and [assignment directions](<course/CAP 6942 Data Analytics Final Project Presentation and Paper.pdf>). |
| What did we discuss with Mina? | [Meeting notes](meetings/Mina_Meeting_Notes.md) and [decks by meeting date](meetings/). |
| What did we plan to run? | [Gantt workbook](planning/Research_Project_Plan_Gantt.xlsx), [Mina’s fusion protocol](planning/Biological_Fusion_Plan.docx), and [prediction-head plan](<planning/Prediction_Head_Research_Plan (v4).docx>). |
| Where are Mina’s December 18 proposal and code? | [Selective Residual Block Cross-Attention v10](planning/Selective_Residual_Block_Cross_Attention_v10.docx), [Stage 0 archive](planning/stage0_anchored.rar), [Section 4 archive](<planning/section4_fusion (1).rar>) and [reference code provenance](../Code/shared_code/fusion/selective_routing_reference/PROVENANCE.md). |
| Where can I read a source paper or our interpretation? | [Paper catalog](literature/papers/README.md), [Julian’s reviews](literature/reviews/Julian/), and [team literature review](<literature/Literature Review - Biological Foundation Models - Comparative Draft v5.pdf>). |
| Where can I find a figure? | [Saved Stage 1 notebook figures and data](figures/README.md) for stability and GTEx; [manuscript and progress-deck figures](manuscript/figures_overleaf/) for the versions used in the paper and slides. |
| How do the stages connect? | [Research progression](../README.md#research-progression), including Stage 2's alignment definition. |
| Where are reference models established? | [Stage 3](../Code/stage3/README.md): dataset checks, token caches, method implementations, predictive validation and repeats. |
| Where are comparative and explanatory experiments? | [Stage 4](../Code/stage4/README.md) connects encoder swaps, fusion comparisons and partner tasks. |
| Which notebook implements each step in Mina’s plan? | The [Stage 4 protocol map](../Code/stage4/README.md#organize-the-preparation-notebooks-around-questions) pairs her step names with the notebooks and planning tasks. |
| What produced a saved result? | [Run records](run-records.md), the producing notebook and [artifact policy](../README.md#results-caches-and-intermediate-files). |
| Why is the code structured this way? | [Architecture decision records](../adr/README.md) explain code choices and link their implementation and checks. |
| Where are agent instructions? | [AGENTS.md](../AGENTS.md) routes to maintained workflows; [agent context](agent-context.md) points to research cautions and unresolved questions. |

## Read the Stage 1 analyses

Start with the [Stage 1 guide](../Code/stage1/README.md), then read [stability](../Code/stage1/Stage1_stability.ipynb) before [GTEx](../Code/stage1/Stage1_gtex.ipynb). Stability introduces the shared methods; GTEx changes the input regions and tissue targets. This reading order is not an execution dependency.

| Find | Location |
| --- | --- |
| Encoder settings and findings | [Encoder panel](../Code/stage1/README.md#comparing-the-encoders) and [Stage 1 findings](../Code/stage1/README.md#what-carries-into-the-next-stages). The notebooks hold the saved tables. |
| Row/target meaning and retained examples | [Data overview](../README.md#data), stability's [dataset audit](../Code/stage1/Stage1_stability.ipynb#Dataset-audit-for-published-comparisons), and [GTEx data](../Code/stage1/Stage1_gtex.ipynb#GTEx-data). |
| Comparisons with published studies | The [stability](../Code/stage1/README.md#how-the-stability-data-are-evaluated) and [GTEx](../Code/stage1/README.md#how-gtex-is-evaluated) evaluation sections explain the scope and link to the notebook comparisons. |
| Figures and their numeric inputs | [Figure guide](figures/README.md): saved snapshots and figure regeneration without model reruns. |

Older planning entries name `Stage1_analysis.ipynb`, which the two linked experiment notebooks replaced.

The [mRFP control](../Code/stage1/mrfp_representation_control.ipynb) extends the fixed-protein representation check with calculated controls and residual prediction. The [LucaOne comparison](../Code/stage1/lucaone_representation_comparison.ipynb) evaluates another frozen representation family with matched ridge probes. The separate [GTEx frozen fusion reference](../Code/stage3/gtex_frozen_fusion_reference.ipynb) belongs to Stage 3; it is not a LucaOne–IsoFormer model.

## Understand the methods

| Question | Guide |
| --- | --- |
| What terms do we use across the project? | [Project glossary](../glossary.md) defines recurring labels for inputs, splits, models, comparisons, and saved results. |
| What does each biological target measure? | [Data and biological targets](methods/data-and-targets.md): assays, transformations, source checks and interpretation limits. |
| How do sequences become predictions? | [From sequences to predictions](methods/sequences-to-predictions.md): preparation, tokens, pooling, cache reuse, probes and evaluation, including [calculated controls](methods/sequences-to-predictions.md#calculated-targets-and-controls). |
| How are representations and attention examined? | [Stage 1 representation analysis](../Code/stage1/representation-analysis.md): geometry, composition control, retrieval and exploratory diagnostics. |

Guides hold reusable explanations and examples; notebooks hold the actual experiment settings, outputs and local interpretation. Stage 1 pooled-vector procedures do not automatically describe the token-level fusion used by Stage 3 references and Stage 4 experiments.

## Inspect or run the implementation

Follow [environment setup](../README.md#setup) and the selected notebook's own settings before execution. [Reading implementation code](../README.md#reading-implementation-code) explains source links and `SHOW_IMPLEMENTATION`; [shared code](../Code/shared_code/) contains the reused calculations.

Use [software checks](../tests/README.md) after edits; synthetic checks do not reproduce research results. [Run records](run-records.md) identify producing versions, inputs, evaluation settings and retained evidence. The [Stage 4 runbook](../Code/stage4/RUNBOOK.md) owns execution and recovery routes.

For cluster work, the [common ARCC guide](../execution/arcc/README.md) covers workspace separation, environment/GPU preflight and transfer/evidence handling. Choose the recipe for [encoder swaps](../execution/arcc/encoder_swaps/README.md), [grouped stability](../execution/arcc/grouped_stability/README.md) or [controlled fusion studies](../execution/arcc/fusion_studies/README.md). The [returned-result route](../Code/stage4/RUNBOOK.md#select-a-returned-result-set) covers reading the distinct Newton cohort with canonical dataset files; the [November 16 record](run-records.md#2026-11-16-arcc-recipe-layout-and-returned-input-deduplication) retains verified batch history and the returned-input mapping.

For code changes, consult the [shared engineering workflow](../.agents/skills/multimodal-bio-shared-engineering/SKILL.md). The [documentation retirement record](run-records.md#2026-11-20-retire-the-stage-1-overview-and-coding-proposal) identifies the Git revision with the original coding review and its verification history.

## Follow the research plan

Read the [Research Canvas](planning/Research_Canvas.pptx) for project framing and [Mina’s November protocol](planning/Biological_Fusion_Plan.docx) for the proposed comparisons. The [Stage 4 protocol map](../Code/stage4/README.md#organize-the-preparation-notebooks-around-questions) uses Mina’s names and points to the corresponding notebooks and planning tasks. Earlier records called some of these experiments Stage 5.

In the [Gantt workbook](planning/Research_Project_Plan_Gantt.xlsx), find a task's ID, recorded status and window on `Gantt`, then match that ID in `Details` for prerequisites and expected outputs or review conditions. Cite the task ID when connecting work to the plan. Recorded status is dated; check evidence before treating it as completion.

The workbook keeps its recorded task IDs, statuses and dates. Its revised task names follow Mina’s protocol. Use the current stage READMEs to locate the notebooks, including the experiments formerly listed under Stage 5.

The [research execution and experiment batch plan](planning/research-execution-plan.md) connects Newton result integration, reading-first notebooks and Mina’s protocol. The [Stage 4 guide](../Code/stage4/README.md#organize-the-preparation-notebooks-around-questions) links each step to its notebook and describes the available evidence, including the 504-fit Encoder Swaps cohort, the controlled comparisons and the five seed-0 human half-life fits. Use the Gantt and Details sheets for planned scope and review conditions.

The [Gantt presentation](planning/Research_Project_Plan_Gantt.pptx) is an earlier overview, not updated for the revised protocol. The [planning instructions](../AGENTS.md#research-planning) explain how agents follow the workbook and surface proposed changes.

## Find literature and meeting material

| Material | Location and role |
| --- | --- |
| Bibliography and retained papers | [Team bibliography](literature/Annotated_Bibliography.docx), [paper catalog](literature/papers/README.md) and [selected sources](sources.md), which record reading scope and relevance. |
| Comparative literature review | [Draft v5 PDF](<literature/Literature Review - Biological Foundation Models - Comparative Draft v5.pdf>) and [Word source](<literature/Literature Review - Biological Foundation Models - Comparative Draft v5.docx>), October 14, 2026, by Chase Di Maria Breisinger and Julian McKinley. Unresolved draft notes remain. |
| Earlier annotated review | [October 12 PDF](<literature/annotated-Literature Review - Biological Foundation Models-2.pdf>), preserved with its annotations. |
| Review-writing guidance | [Synthesis, critical comparison and open questions](sources.md#pautasso-and-purdue-owl-writing-a-literature-review). |
| Meeting material | [Slides](meetings/) and the [progress-deck slide guide](meetings/Mina_Progress_Slides_2026-10-22_Guide.md). Historical presentations are not live result inventories. |
| Contributor interpretations | [Individual reviews](literature/reviews/), including Julian's [BioLangFusion](literature/reviews/Julian/BioLangFusion.md) and [alignment-paper](literature/reviews/Julian/Alignment_Theory_Paper_Review.md) reviews. Read attributed interpretations alongside their source papers. |
