# December proposal and report bibliography audit

28 December 2026 · [Library and reading order](papers/README.md) · [Mina’s proposal, Section 10](../planning/Selective_Residual_Block_Cross_Attention_v10.docx)

The latest downloaded project report sources used here were the in-depth and short copies of `main.tex` (local exports `main(50).tex` and `main(48).tex`). All 13 short-report keys have identical bibliography text in the 52-entry in-depth report. This checks bibliography entries, not every in-text attribution or the separate manuscript.

| Source | Works identified | Local PDF | Link only |
| --- | ---: | ---: | ---: |
| In-depth report | 52 | 32 | 20 |
| Short report, included above | 13 | 10 | 3 |
| Proposal, including four works in the reports | 12 | 10 | 2 |
| Distinct works across the three sources | 60 | 38 | 22 |

A repository PDF covers the study even when the citation names a different edition. The [catalog](papers/README.md#versions-and-reuse) records sources and licenses. For the 20 additions we checked title pages, publication or revision identifiers, PDF readability and SHA-256 equality with the downloads. This was a bibliographic check. Existing [reading notes](../sources.md) record which sections have been examined. I²MoE is additional reading and excluded from the counts.

## Email recommendations

These counts are separate from the three bibliographies above. The dates and subjects identify the messages in the UCF mailbox. See [Papers from email](papers/README.md#papers-from-email) for exact editions and access.

| Date in 2026 | Subject | Recommendations and evidence |
| --- | --- | --- |
| September 11 | materials | Forwarded by Julian on September 17. Mina prioritized BioLangFusion, IsoFormer and Central Dogma Transformer, and also linked LucaOne. Coupled Mamba was a code link. |
| October 9 | research draft | MIMIC, COMET, LucaOne (bioRxiv v1), Structure-Aligned Protein Language Model and OmniGenome. Only OmniGenome was given by title alone. The library holds the published LucaOne article. |
| November 9 | next steps | CrossLLM-Mamba, arXiv v1. |
| December 5 | ICML 2027 deadline | R-SIM and Bajusz et al. Both the second URL and the ROBIN label lead to PMC12636511. The GitHub link is software. |

The messages addressed to Chase account for eight distinct works including OmniGenome. The forwarded list contributes three more after deduplicating LucaOne. No standalone paper attachment was identified. References inside attached plans are counted separately. The 11 works include seven repository PDFs and four external records. The recommendations do not imply that all 11 papers belong in either report.

## Proposal

Section 10 groups three Central Dogma Transformer papers together. Its reimplementation study matches the authors, scope and venue label of [Fusion or Confusion? v4](papers/mina-recommended/Fusion_or_Confusion_arxiv_v4.pdf). The separate survey description lacks authors and an identifier. Count the study once pending clarification from Mina about a possible second source. [Version 3](papers/mina-recommended/Fusion_or_Confusion_arxiv_v3.pdf) remains available for earlier notes.

| Proposal reference | Edition or status |
| --- | --- |
| BioLangFusion | [arXiv v1](papers/mina-recommended/BioLangFusion.pdf) |
| IsoFormer | [NeurIPS 2024](papers/mina-recommended/Multi-Modal-Transfer-Learning.pdf) |
| Central Dogma Transformer | [Local copy](papers/mina-recommended/Central_Dogma_Transformer.pdf). The catalog links [v2](https://arxiv.org/abs/2601.01089v2), but the PDF does not establish the revision. |
| CDT II | [arXiv v4](papers/mina-recommended/CDT_II_arxiv_v4.pdf) |
| CDT III | [arXiv v2](papers/mina-recommended/CDT_III_arxiv_v2.pdf) |
| DoGMA | [arXiv v2](https://arxiv.org/abs/2608.08148v2). No redistribution grant verified. |
| Mixture-of-Depths | [arXiv v1](papers/mina-recommended/Mixture_of_Depths_arxiv_v1.pdf) |
| AdaMoE | [Findings of EMNLP 2024](papers/mina-recommended/AdaMoE_Findings_EMNLP_2024.pdf) |
| BlockRoute | [OpenReview submission](https://openreview.net/forum?id=AtMVtFsbnA). Publication and redistribution permission unconfirmed. |
| MoE-ViT | [Yun et al., arXiv v1](papers/mina-recommended/MoE_ViT_arxiv_v1.pdf). Match by imaging topic and workshop, since the proposal gives no identifier. |
| RegBN | [arXiv v2](papers/mina-recommended/RegBN_arxiv_v2.pdf) |
| Reimplementation study | [Fusion or Confusion? v4](papers/mina-recommended/Fusion_or_Confusion_arxiv_v4.pdf), marked NeurIPS 2026 |

## Citation history and use

The earliest tracked [in-depth](../manuscript/overleaf_indepth_2026-11-18.tex) and [short](../manuscript/overleaf_short_2026-11-18.tex) drafts are dated November 18. Julian McKinley imported both on December 1 in `2926cd1`. All 52 and 13 keys were already present. Each report retained its key set across ten dated snapshots and the downloaded exports. Git establishes who imported the files, but the person who selected each reference before that point is unknown.

| Contributor | Evidence after the import |
| --- | --- |
| Julian McKinley | Six in-depth entries corrected in `d34ca85` on December 6, with HELM and mRNABench also corrected in the short report. The keys were mRNABench, CDT, Ding, HELM, MIMIC and MSAlign. No new keys. |
| Chase (Lqvy) | No new bibliography keys in the tracked report revisions. Compared with the December 21 repository drafts, the later exports contain one more in-depth citation to iCodon and identical bibliography text after whitespace normalization. The export does not identify the editor. |

Library acquisitions are separate. Julian’s initial commit `4bb7c4d` supplied six PDFs. The next 18 came through `6bff242` and `9ac976d` under Lqvy. The December 28 catalog update adds 20 PDFs, including I²MoE as optional reading and a later edition of *Fusion or Confusion?*. These downloads add no report citations. There is no evidence here to attribute individual choices to an AI tool.

## Citation decisions

**Short report.** Eight of 13 entries have explicit citations. LucaOne has no citation even in the November 18 snapshot. The November 27 snapshot no longer cites the other four listed below. Keep the eight cited works for their current claims.

| Uncited key | Recommendation for the short report |
| --- | --- |
| `lucaone` | Cite at the first description of the joint model used in comparisons. |
| `mrnabench` | Cite at the description of transcript tasks and metrics. |
| `fusionconfusion` | Restore a citation only if the report attributes the comparison rules to this study. |
| `flamingo` | The brief mention of the gate needs a citation if the mechanism is explained. Otherwise the detailed report covers it. |
| `ogmge` | No gradient modulation discussion found in the short body. Lowest priority for this report. |

**In-depth report.** All 52 entries have citations. Retain 35 for the present analysis, retain 16 while their specific background or proposed work stays in scope, and correct one misattribution. These decisions assess citation use rather than independently reproducing every paper’s findings.

**Source corrections before trimming.** These are recommendations. Both reports remain unchanged.

- **CoV-Vac.** The in-depth report cites Leppek twice for the chemical degradation benchmark. Cite [Wayment-Steele et al.](https://doi.org/10.1038/s42256-022-00571-8) for In-line-seq and [CodonBERT](papers/experimental-foundations/CodonBERT_2024.pdf) for benchmark processing. Leppek’s PERSIST-seq measures a different outcome. See the [assay record](https://rmdb.stanford.edu/detail/RYOS1_MG50_0000/).
- **Ab1.** [HELM](papers/experimental-foundations/HELM_arxiv_v2.pdf) describes 1,200 sequences. The 723 used in the in-depth tables come from [BioLangFusion, Table 2](papers/mina-recommended/BioLangFusion.pdf). Cite both where the count appears. The difference alone does not explain the selection procedure.
- **E. coli.** In the in-depth report, distinguish [Boël’s measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC5054687/) from [Ding’s grouping](papers/experimental-foundations/MPEPE_2022.pdf) and CodonBERT’s benchmark release.
- **Both reports.** Give [RegBN](papers/mina-recommended/RegBN_arxiv_v2.pdf) a citation where the method is introduced. Both name [Muppirala et al.](https://doi.org/10.1186/1471-2105-12-489) in prose for RPI2241. Add a formal entry for consistency. Cite the assay source where either report explains the CoV-Vac target.

## Report references

Every key appears in the in-depth report. Counts are explicit citation mentions per key in the exported source before the bibliography, excluding LaTeX comments. A zero means listed but uncited. A dash means absent from that bibliography. The final column evaluates the current in-depth use. A conditional entry is needed only while its associated discussion remains. For links without a local copy, we could verify access to a record but could not establish permission to redistribute the PDF. The [standard arXiv license](https://info.arxiv.org/help/license/index.html) grants distribution rights to arXiv. A linked preprint can differ from the cited proceedings or journal article.

| Bibliography key | In-depth | Short | Study | Local PDF or external record | In-depth use |
| --- | ---: | ---: | --- | --- | --- |
| `codonbert` | 8 | 1 | CodonBERT · Genome Research 2024, retitled since the 2023 preprint | [PDF](papers/experimental-foundations/CodonBERT_2024.pdf) | Keep for benchmark construction. |
| `nt` | 3 | — | Nucleotide Transformer | [PDF](papers/experimental-foundations/Nucleotide_Transformer.pdf) | Keep for encoder specifications. |
| `dnabert2` | 2 | — | DNABERT-2 · arXiv v2 | [PDF](papers/experimental-foundations/DNABERT-2_arxiv_v2.pdf) | Keep for encoder specifications. |
| `hyenadna` | 1 | — | HyenaDNA | [arXiv 2306.15794v2](https://arxiv.org/abs/2306.15794v2) | Keep for encoder specifications. |
| `rnafm` | 3 | — | RNA-FM · arXiv v5 | [PDF](papers/experimental-foundations/RNA_FM_arxiv_v5.pdf) | Keep for encoder specifications. |
| `rinalmo` | 1 | — | RiNALMo · Nature Communications 2025, report cites arXiv | [PDF](papers/experimental-foundations/RiNALMo.pdf) | Keep for encoder specifications. |
| `calm` | 4 | — | CaLM | [PDF](papers/experimental-foundations/Codon_Language_Embeddings.pdf) | Keep for encoder specifications. |
| `esm2` | 4 | — | ESM-2 · bioRxiv v3, report cites Science | [PDF](papers/experimental-foundations/ESM2_biorxiv_v3.pdf) | Keep for encoder specifications. |
| `protbert` | 1 | — | ProtTrans | [arXiv 2007.06225v3](https://arxiv.org/abs/2007.06225v3) | Keep for encoder specifications. |
| `biolangfusion` | 9 | 1 | BioLangFusion · arXiv v1 | [PDF](papers/mina-recommended/BioLangFusion.pdf) | Keep for the model comparison or its underlying architecture. |
| `alignmenttheory` | 9 | 2 | Emergence of multimodal representation alignment | [PDF](papers/experimental-foundations/Alignment_Theory.pdf) | Keep for the named method or statistical interpretation. |
| `kornblith` | 2 | — | Similarity of neural network representations | [PDF](papers/experimental-foundations/CKA_Representation_Similarity.pdf) | Keep for the named method or statistical interpretation. |
| `clip` | 2 | — | CLIP | [PDF](papers/related-research/CLIP.pdf) | Conditional on the discussion of alignment across modalities. |
| `platonic` | 3 | — | Platonic representation hypothesis | [PDF](papers/related-research/Platonic_Representation_Hypothesis.pdf) | Conditional on the discussion of alignment across modalities. |
| `hotelling` | 2 | — | Relations between two sets of variates | [Publisher](https://doi.org/10.1093/biomet/28.3-4.321) | Keep for the named method or statistical interpretation. |
| `isoformer` | 7 | 1 | IsoFormer · NeurIPS 2024 | [PDF](papers/mina-recommended/Multi-Modal-Transfer-Learning.pdf) | Keep for the model comparison or its underlying architecture. |
| `coupledmamba` | 3 | 1 | Coupled Mamba · arXiv v2, report cites NeurIPS | [PDF](papers/experimental-foundations/CoupledMamba.pdf) | Keep for the model comparison or its underlying architecture. |
| `mamba` | 1 | 1 | Mamba · arXiv v2 | [PDF](papers/experimental-foundations/Mamba_arxiv_v2.pdf) | Keep for the model comparison or its underlying architecture. |
| `flamingo` | 1 | 0 | Flamingo | [arXiv 2204.14198v2](https://arxiv.org/abs/2204.14198v2) | Conditional on the gate and modality imbalance discussion. |
| `ogmge` | 1 | 0 | On-the-fly gradient modulation | [arXiv 2203.15332v1](https://arxiv.org/abs/2203.15332v1) | Conditional on the gate and modality imbalance discussion. |
| `lora` | 1 | — | LoRA | [arXiv 2106.09685v2](https://arxiv.org/abs/2106.09685v2) | Conditional on future fine-tuning plans. |
| `kriegeskorte` | 2 | — | Representational similarity analysis · 2008 | [PDF](papers/experimental-foundations/Representational_Similarity_Analysis_2008.pdf) | Keep for the named method or statistical interpretation. |
| `mantel` | 1 | — | Mantel test | [PubMed](https://pubmed.ncbi.nlm.nih.gov/6018555/) | Keep for the named method or statistical interpretation. |
| `umap` | 1 | — | UMAP | [arXiv 1802.03426v3](https://arxiv.org/abs/1802.03426v3) | Keep for the named method or statistical interpretation. |
| `nussinov` | 1 | — | RNA secondary structure prediction | [Publisher](https://doi.org/10.1073/pnas.77.11.6309) | Keep for the named method or statistical interpretation. |
| `chenshyu` | 1 | — | AU-rich elements and RNA degradation | [Publisher](https://doi.org/10.1016/S0968-0004(00)89102-1) | Keep for the AU-rich sequence definitions. |
| `lagnado` | 1 | — | AUUUA and poly(A) shortening | [Publisher](https://doi.org/10.1128/mcb.14.12.7984-7995.1994) | Keep for the limits of the pentamer alone. Use Zubiaga for the nonamer. |
| `zubiaga` | 1 | — | AU-rich nonamer | [Publisher](https://doi.org/10.1128/mcb.15.4.2219) | Keep for the AU-rich sequence definitions. |
| `dominissini` | 1 | — | m6A methylomes | [Publisher](https://doi.org/10.1038/nature11112) | Keep for methylation background. Verify the precise motif definition separately. |
| `meyer` | 1 | — | mRNA methylation in 3′ UTRs | [Publisher](https://doi.org/10.1016/j.cell.2012.05.003) | Keep for methylation background. Verify the precise motif definition separately. |
| `saluki` | 2 | — | Saluki | [PDF](papers/experimental-foundations/mRNA_Degradation_Determinants.pdf) | Keep for task and dataset provenance. |
| `ribonn` | 3 | — | RiboNN · bioRxiv v2 (2025), citation dates from 2024 | [PDF](papers/additional-references/RiboNN_biorxiv_v2.pdf) | Conditional on retaining the corresponding task inventory. |
| `eraslan` | 2 | — | Protein per mRNA · 2019 | [PDF](papers/additional-references/Eraslan_Protein_per_mRNA_2019.pdf) | Conditional on retaining the corresponding task inventory. |
| `mrnabench` | 8 | 0 | mRNABench · bioRxiv v1 | [PDF](papers/experimental-foundations/mRNABench_biorxiv_v1.pdf) | Keep for task and dataset provenance. |
| `sample2019` | 1 | — | 5′ UTR reporter assay · bioRxiv v1, report cites 2019 article | [PDF](papers/additional-references/Sample_5UTR_biorxiv_v1.pdf) | Conditional on retaining the corresponding task inventory. |
| `beacon` | 3 | — | BEACON | [arXiv 2406.10391v2](https://arxiv.org/abs/2406.10391v2) | Conditional on retaining the corresponding task inventory. |
| `cdt` | 2 | — | Central Dogma Transformer · revision unconfirmed | [PDF](papers/mina-recommended/Central_Dogma_Transformer.pdf) | Conditional on the comparison with other biological models. |
| `wint2022` | 2 | — | Fungal codon usage · 2022 | [PDF](papers/experimental-foundations/Wint_Fungal_Codon_Usage_2022.pdf) | Keep for task and dataset provenance. |
| `ding2022` | 2 | — | MPEPE · 2022 | [PDF](papers/experimental-foundations/MPEPE_2022.pdf) | Keep for class grouping. See Boël above. |
| `diez2022` | 3 | — | iCodon | [PDF](papers/experimental-foundations/iCodon.pdf) | Keep for task and dataset provenance. |
| `yazdani2024` | 2 | 1 | HELM · arXiv v2 marked ICLR 2025 | [PDF](papers/experimental-foundations/HELM_arxiv_v2.pdf) | Keep for Ab1 provenance. Attribute 723 to BioLangFusion. |
| `leppek2022` | 2 | — | mRNA structure, stability and translation · 2022 | [PDF](papers/additional-references/Leppek_mRNA_Stability_2022.pdf) | Reassign both assay citations. See CoV-Vac above. |
| `kudla2009` | 1 | 1 | Coding sequence and E. coli expression | [Publisher](https://doi.org/10.1126/science.1170160) | Keep for the interpretation of folding near the start codon. |
| `lucaone` | 3 | 0 | LucaOne | [PDF](papers/mina-recommended/LucaOne.pdf) | Keep for the model comparison or its underlying architecture. |
| `mimic` | 2 | — | MIMIC · arXiv v1 | [PDF](papers/mina-recommended/MIMIC_arxiv_v1.pdf) | Conditional on the comparison with other biological models. |
| `rkd` | 1 | — | Relational knowledge distillation | [arXiv 1904.05068v2](https://arxiv.org/abs/1904.05068v2) | Conditional on the proposed distillation objective. |
| `fitnets` | 1 | — | FitNets | [arXiv 1412.6550v4](https://arxiv.org/abs/1412.6550v4) | Conditional on the proposed distillation objective. |
| `fusionconfusion` | 2 | 0 | Fusion or Confusion? · arXiv v4 | [PDF](papers/mina-recommended/Fusion_or_Confusion_arxiv_v4.pdf) | Keep for evaluation rules and baseline selection. |
| `msalign` | 3 | — | MSAlign · arXiv v2 | [PDF](papers/related-research/MSAlign_arxiv_v2.pdf) | Keep for the split comparison and alignment rationale. |
| `comet` | 3 | — | COMET | [arXiv 2412.10347v1](https://arxiv.org/abs/2412.10347v1) | Conditional on retaining the corresponding task inventory. |
| `saplm` | 2 | — | Structure-aligned protein language model · arXiv v2 | [PDF](papers/mina-recommended/Structure_Aligned_Protein_Language_Model_arxiv_v2.pdf) | Conditional on the sequence and structure comparison. |
| `omnigenome` | 2 | — | OmniGenome | [arXiv 2407.11242v3](https://arxiv.org/abs/2407.11242v3) | Conditional on the sequence and structure comparison. |

The library retains the editions used for prior reviews. Later records include [mRNABench v2](https://www.biorxiv.org/content/10.1101/2025.07.05.662870v2), [MIMIC v2](https://arxiv.org/abs/2604.24506v2) and [MSAlign v3](https://arxiv.org/abs/2605.19752v3). Check the version before quoting a table or page number.
