# Meeting notes with Mina

- Check esm encoder where it can be part of the similarity in the embedding space where it can be in direction of low and high variance, pca could be applicable here
- hyena couple model; good for very long sequence
- start to use same model in bio lang and use same model they use in alignment since they argue about tokenization.
- sometimes i need to put these together to see which correlation is being shown for a more comprehensive analysis using some of the simpler fusion methods from bioLang with many pre-trained models
- think of some biological use cases, but keep in general
- if there are 3 RNA based models can they be used together since they are trained on different datasets
- DNA and mRNA has huge overlap information wise, so an experiment is surrounding mRNA and proteins
- one thing really want: overleaf project, create GitHub, share it with Mina
- next meeting is october 5th or 7th

## October 22, 2026: Stage 4 round 1 review

Mina's questions on the progress deck (`Slides/Mina_Progress_Slides_2026-10-22.pptx`), as noted in the meeting, and where each is answered. The full answers are in `Slides/Mina_Progress_Slides_2026-10-22_Guide.md` and in the deck's speaker notes; the Overleaf and `Mina_Project_Notes.docx` (Section 13) carry the same.

- Slide 4 (reproduction table): "another table." The table is only the comparison with the paper; the fusion question is slide 5.
- Slide 5 (central claim): interpret why these work better; for example, if someone wants to train a foundation model, train on task-specific datasets. Answer: on each coding-sequence benchmark the strongest single encoder is the one whose pretraining is closest to the task's biology (RNA-FM on CoV-Vac, mRNA-FM and CaLM on E. coli, Nucleotide Transformer on fungal); fusion helps only when the second input is a different molecule or region.
- Slide 6 (gated head): E. coli, why is RNA 0? What is the gated head and how does it work? Is gated MIL attention related? How does it help with fusion and concatenation? Answer: it is the attention-MIL pooling of Ilse et al. 2018 with the three modalities as the bag; softmax plus the entropy penalty is winner-take-all; RNA-FM carries the least codon information and repeats the DNA letters, so it is dropped; the head reweights and does not add information, which is why concatenation and cross-attention beat it.
- Slides 7 and 5 (stability): did BioLangFusion report 1,000 rows or 3,000 rows? Answer: the full 3,579-row published test split (ours match within 0.01); the 1,135 unseen-sequence rows are ours.
- Slide 8 (mRFP): mRNA-FM performs best; maybe fusion against mRNA-FM (DNA or RNA fusion with mRNA-FM); try different mRNA encoders as well. Adopted as a Phase B extension (Gantt 24).
- Slide 9 (Phase B): see whether fusion replaces RNA-FM and whether it works; check RNA-FM; explain the BioLangFusion fusion heads and what they mean; what does "BLF three fused" mean (slide 10); mark whether cross-attention does better; run LucaOne on the other datasets. Answers: a good RNA encoder replaces the fusion, not the other way around; cross-attention is not better on the four swaps run; "BLF three fused" is the three pooled vectors concatenated under the same ridge probe; LucaOne on E. coli, CoV-Vac and fungal adopted (Gantt 41).

Follow-ups adopted, as additions to the plan: an interpretation layer on every result (deck notes, slide guide, both Overleaf versions, project notes Section 14); fusion built around mRNA-FM and the other codon-level RNA encoders; LucaOne on the three coding-sequence benchmarks; cross-attention reported beside every swap.

Still with Mina: Ab1 access; seeds plus a paired bootstrap as the reporting standard; GPU access for Coupled Mamba; the distillation teachers.

## October 29, 2026: follow-up on the Stage 4 round 1 deck

Julian's and Chase's notes, combined. Every item is an addition to the plan, not a replacement.

Resources and contacts
- GPU: ask UCF for access to GPUs on the Stokes cluster (the note says "100", typically a few hundred; confirm the GPU type and allocation). The lab's H100s are not open to students, though access may be possible close to a paper deadline.
- Sean Moore (UCF Burnett School of Biomedical Sciences, lab page med.ucf.edu/semoore; the lab lists an applied industrial microbiology project): ask about E. coli datasets; read his current publications first.

Framing: task and data first
- A well-designed fusion method can still fail on the wrong task, so the first step is the data or the task. Look for task-specific datasets, ideally truly multimodal biology datasets (inputs that are different molecules), to see where fusion works.
- The BioLangFusion benchmarks can still be used for tasks where they make sense. Other fusion papers mostly use their own datasets; we can show this and argue why.
- BioLangFusion is a workshop paper, not a main-track one, which helps explain the leaky stability split.
- Focus now: literature (arXiv, NeurIPS) and Hugging Face. For these datasets, find similar tasks where fusion works and where it does not, spot the differences, and argue why.

Slide 6 (gated head) and new fusion designs
- Training is "lazy": the model takes the easiest signal first, often the protein encoder, which may be why the gated head collapses onto one modality. Cross-attention fuses better because it has no gate, but it weights the modalities in a fixed way; an adaptive gate is sometimes better.
- Flamingo (vision and language) fuses frozen models with gated cross-attention. Gated cross-attention at the codon level could be a real novelty for this project. Coupled Mamba stays in the plan; BioLangFusion applied three methods (concatenation, gated, cross-attention).

Slide 8 (mRFP; mRNA-FM against CaLM)
- mRNA-FM and CaLM both read codons and were trained only on coding sequences, yet mRNA-FM does best. Compare their training data and look for the specific features mRNA-FM has that CaLM lacks. From the model cards: mRNA-FM, 45 million RefSeq coding sequences, about 0.24B parameters; CaLM, about 9.9 million ENA coding sequences clustered at 40% identity, about 86M parameters. Stage 1 CKA between the two is only 0.163.
- Hyperparameter tuning on mRNA-FM: vary how many of its layers are used (more or fewer) and look at a heat map of layer importance.
- Consider fusion together with fine-tuning.

Slide 12 (half-life and translation efficiency)
- Test whether RNA secondary structure helps half-life prediction. Coding and non-coding regions both matter, and structure is heavily involved in regulation, so the proteins involved (RNA-binding proteins) are worth looking into as well. Look for datasets with RNA sequence plus secondary structure, and possibly secondary structure prediction.

Slide 13 (GTEx)
- Rerun the pilot with BioLangFusion's encoders (NT v2 100M, RNA-FM, ESM-2 8M) so the comparison with the BioLangFusion benchmarks is controlled.
- Fine-tune IsoFormer the way the paper does, ourselves if GPU access allows.

## November 19, 2026: three-seed results and the first partner panel

Mina's comments on the progress deck (`Slides/Mina_Progress_2026-11-19.pptx`), in her order of priority, and where each stands as of December 1. The full answers, with their tables, are in the November 19 review section of both Overleaf drafts dated December 1.

- Slide 7 (priority): fuse three new RNA encoders, RNAErnie, ERNIE-RNA and NucleicBERT, and extend the encoder table. Done on E. coli (Gantt 24): all three ran alone and in both fusion heads over three seeds. Fusion adds 3.0 to 6.8 points over each encoder alone; all three score below RiNALMo, alone and fused, and below mRNA-FM alone. CoV-Vac, fungal and stability have not run.
- Slide 16: Table 25 shows only gains over the best single encoder, so the raw accuracies on the slide cannot be compared with it. Answer: the encoder table now gives raw accuracies for every encoder, alone and fused, with the RiNALMo reference beside them and each gain in its last column.
- Slide 9: RiNALMo has three sizes; which was used, with its parameters and training data? Answer: the middle size, mega: 148M parameters, 30 layers, width 640, pretrained on about 36M non-coding RNA sequences, not the 651M giga model the paper headlines.
- Slide 12: secondary structure; were the encoders trained on coding or non-coding sequences? Answer: five of the seven RNA encoders were pretrained on non-coding RNA only, and every benchmark here is protein-coding. Structure features for half-life are scoped and not run.
- Slide 6: why does cross-attention help fungal and not E. coli, both expression tasks? No fusion method works on fungal, E. coli or stability, so a new one is needed. Does LucaOne show the same problem? Answer: the decisive contrast is CoV-Vac, a degradation task, where cross-attention beats concatenation 8 of 8 times, against E. coli, where it is behind 7 of 8; on fungal 6 of 8 are unresolved. The two expression tasks also differ in organism, measurement and task type. On coding sequences her reading is largely right, and fusion helps clearly where the inputs are different molecules. LucaOne has run on stability only.
- Slide 11: "Bottleneck Mamba" is a confusing name; what is the baseline? Compare with cross-attention and other fusion. Answer: the designs are now named by what each adds (no recurrence, separate recurrence, shared recurrence) and set against their two controls, all three BioLangFusion heads and the best single encoder (Gantt 20, 21).
- Slide 15: what is interleaved Mamba, and which fusion and which encoder work best? Answer: it is defined in the partner section of the Overleaf. On rpi2241 over three seeds no fusion arm leads on all three splits: interleaved Mamba has the highest mean where both molecules or the proteins are held out, and cross-attention where the RNAs are (Gantt 47). One encoder per side so far.
- Slide 4: clean up the figures. Answer: every figure in the December 1 deck is drawn at slide size in one style, with its table beside it.

## December 1, 2026: three RNA encoders, the three-seed partner panel and the prepared Newton runs

Prepared for this meeting: the 14-slide deck (`Slides/Mina_Progress_2026-12-01.pptx`) and both Overleaf drafts dated December 1. Mina's comments from the meeting are not written up here yet.

Results since November 19
- Her three RNA encoders on E. coli (slide 3, Gantt 24): fusion adds 3 to 7 points to each of RNAErnie, ERNIE-RNA and NucleicBERT, and none reaches RiNALMo.
- Partner panel on rpi2241 at three seeds (slide 13, Gantt 47): reading both molecules beats reading either one at every seed and on all three splits, by 0.05 to 0.08 AUROC where both sides are held out. No fusion method leads on all three splits. Paired intervals are not computed yet.

Ready for Newton, built and tested, not run (slide 14)
- Coupled Mamba (Gantt 20, 21): three designs on E. coli, CoV-Vac, fungal and stability at three seeds, 36 fits.
- The four partner tables not yet fitted: DNA with its binding protein (`dapseq`), protein with a ligand (`davis` and `kiba`, Gantt 48) and the larger RNA and protein table (`npinter-matched`, Gantt 47), 54 fits each. Mina has approved the DNA with binding protein task, which has no Gantt ID yet.
- Submitted by Chase and queued on Newton as of November 30: the focused half-life batch, 33 fits (Gantt 42). No results have come back.

One decision for Mina: whether the sigmoid gate or all-to-all attention is the one to build on.

Still open: her three RNA encoders on CoV-Vac, fungal and stability; the gated head at the paper's 1,280-channel width; LucaOne on E. coli, CoV-Vac and fungal; the mouse half-life and translation-efficiency scores whose embeddings exist; structure features for half-life.
