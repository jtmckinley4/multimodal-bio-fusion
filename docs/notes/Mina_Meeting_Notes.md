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

Prepared for this meeting: the 14-slide deck (`Slides/Mina_Progress_2026-12-01.pptx`) and both Overleaf drafts dated December 1. Mina's comments on the deck are at the end of this section.

Results since November 19
- Her three RNA encoders on E. coli (slide 3, Gantt 24): fusion adds 3 to 7 points to each of RNAErnie, ERNIE-RNA and NucleicBERT, and none reaches RiNALMo.
- Partner panel on rpi2241 at three seeds (slide 13, Gantt 47): reading both molecules beats reading either one at every seed and on all three splits, by 0.05 to 0.08 AUROC where both sides are held out. No fusion method leads on all three splits. Paired intervals are not computed yet.

Ready for Newton, built and tested, not run (slide 14)
- Coupled Mamba (Gantt 20, 21): three designs on E. coli, CoV-Vac, fungal and stability at three seeds, 36 fits.
- The four partner tables not yet fitted: DNA with its binding protein (`dapseq`), protein with a ligand (`davis` and `kiba`, Gantt 48) and the larger RNA and protein table (`npinter-matched`, Gantt 47), 54 fits each. Mina has approved the DNA with binding protein task, which has no Gantt ID yet.
- Submitted by Chase and queued on Newton as of November 30: the focused half-life batch, 33 fits (Gantt 42). No results have come back.

One decision for Mina: whether the sigmoid gate or all-to-all attention is the one to build on.

Still open: her three RNA encoders on CoV-Vac, fungal and stability; the gated head at the paper's 1,280-channel width; LucaOne on E. coli, CoV-Vac and fungal; the mouse half-life and translation-efficiency scores whose embeddings exist; structure features for half-life.

### Mina's comments on the December 1 deck

Her eleven comments, as Julian typed them into the deck's slide comments on December 2. Spelling is corrected and her wording is kept. Each is followed by where it stands as of December 6. The answers, with their tables, are in the December 9 deck (`Slides/Mina_Progress_2026-12-09.pptx`) and in the December 1 review section of both Overleaf drafts dated December 6. The slide number that opens each item is the December 1 deck's. Slide numbers after "Stands" are the December 9 deck's.

- Slide 3: "We see fusion improves across all encoders however mRNA-FM is still the best single encoder so maybe it has to do with the fusion architecture." Stands: answered in part. On E. coli, two of the three heads score below mRNA-FM alone even with mRNA-FM as an input (slide 3). Her three RNA encoders have since run on CoV-Vac, fungal expression and mRNA stability, 81 fits, and outside E. coli fusion adds little to them (slide 4, Gantt 24). The architecture changes are a plan and have not run (slide 27).
- Slide 4: "Test RiNALMo Micro for fusion and see if we still get good result then it is a rich/good model. Test Giga RiNALMo single encoder. Then update figure B with Mega and Giga after the experiments." Stands: not run. Both checkpoints are public and fit the existing recipe. The run is 18 E. coli fits and needs two registry entries and an extraction first (slide 5).
- Slide 5: "Double check these figures, what's the original mean and what configurations." Stands: answered. All 36 grouped-stability fits recompute exactly from their saved predictions, and every configuration and seed is listed (slide 6, Gantt 28).
- Slide 6: "BioLang uses softmax configuration in gating mechanism. Is sigmoid an original architecture proposal? How did the gating per codon and per sequence work? How's the mechanism applied? What makes the window of a sequence? We did gating per 1 codon? How was this implemented? Does this make sense to do once we figure out the mechanism we used and should we approach it differently? How was sigmoid weights implemented and why the difference, update the Overleafs. Maybe adaptive weights? Why only E. coli and CoV-Vac? What about other datasets/tasks? Which tasks? Is this lined on the codon grid?" Stands: answered from the code, with runs still needed. The softmax gate is BioLangFusion's MIL gate, independent sigmoid gates are Step 3 of her protocol, and the position-wise gate reads one codon on the codon grid, with no window (slides 7 to 9). Both Overleaf drafts carry the description. The gate variants have run on CoV-Vac and E. coli only. Fungal expression and grouped stability are still to run (Gantt 46).
- Slide 7: "Always keep baselines in slides, what is the anchor? This slide needs to be checked." Stands: answered. The anchor is the validation-selected single. It is named in every column, with all baselines beside it (slide 10, Gantt 25).
- Slide 8: "Have columns in this table to see how much adding the residual works and improves the result and what is the result of fusion. Check results and draft and fully understand these experiments. Add E. coli dataset. Add column for fusion." Stands: answered in part. The table has the anchor, the anchor plus correction and the highest fusion head side by side (slide 11, Gantt 45). The E. coli version needs an additive-logit form for its three classes and is not built.
- Slide 9: "We need to clarify which RNA encoder. Why do we see improvement? Is this fusion? We need to update Overleaf with this figure and table and then check the document and code implementation: what does coding-region attention mean? Did we fuse RNA with protein and apply region attention? Apply the best fusion result for this human half-life task to compare with this coding-region attention. We don't know the baseline or what's happening here but we do see improvement. Check what codon-pooled and native token mean. What is position gate and how did we implement codon-region attention? Add to Overleaf and compare between original and baseline. Baseline could be previous fusion or single encoder, but we don't know. Why did we only test on human half-life? Spend a lot of time on this slide and see if we need to run more experiments and explore what's going on here." Stands: explained, with runs under way. The pilot is RNA-FM with ESM-2 8M at seed 0, its baseline is RNA-FM alone, and the five models are models A to E of her Step 6 (slides 12 and 13). Both Overleaf drafts carry the description and the pilot figure. The 33-fit batch with the protein only and plain-concatenation baselines is running on Newton (Gantt 42).
- Slide 10: "Check what mixing positions is. We check concatenation and cross-attention and see how it improves, what does it mean?" Stands: answered, and the December 1 reading is withdrawn. Mixing positions means the fused vector at one codon can use other codons (slide 14). Coupled Mamba's No recurrence design mixes no positions, and no paired interval separates it from cross-attention on any of the four benchmarks. So position mixing does not explain where cross-attention beats concatenation (slides 15 and 19). The hypothesis in its place, how each stream is projected and normalized before the three are joined, is untested.
- Slide 12: "Play with hyperparameters and see if it changes the results or improves. What are the important hyperparameters? Do we need TextCNN for Coupled Mamba? Just add another row with the removed CNN and keep Coupled Mamba as it is and see if the result changes. Don't touch the table, just add rows. Maybe row with/without TextCNN and different parameters and seeds." Stands: answered in part. The settings are listed against the paper's (slide 20). The three designs have run at three seeds on the four benchmarks, 36 fits, with paired intervals from the saved predictions (slides 17 to 19, Gantt 20 and 21). The variants she asks for, without the TextCNN, with state size 64, with three layers and reading in both directions, need code first.
- Slide 13: "How do other papers do these tests? Do they hold out both or only hold out RNA or only hold out proteins? What does this even look like? What is holding out? Research other binding experiments and how other researchers use this dataset. Explain in the draft how we implement the interleaved Mamba and how it's different than Coupled Mamba. Why does Mamba work well when protein is held out? Is it because RNA has more signal and a longer sequence? Do we need more interactions between further positions and interleaved Mamba doesn't work? Can interleaved Mamba be improved for the RNA held out row? Because we can see that RNA held out works well for cross-attention. I need to do this for DNA and binding proteins and proteins and ligand. We need to look into interleaved Mamba for these." Stands: answered in part. Most papers split pairs at random, and ours holds out whole molecules, which is stricter (slides 21 and 22). Both Overleaf drafts explain interleaved Mamba beside Coupled Mamba (slide 26). RPI2241 has paired intervals: no fusion model differs from pooled concatenation on any split, so Mamba's lead with protein held out is not resolved (slide 23, Gantt 47). DAP-seq, DNA with its binding protein, has run, 54 fits (slide 24). Its paired intervals resolve a gain over DNA only for the two pooled models, and only when the transcription factor was seen in training (slide 25). DAVIS, KIBA and NPInter-matched are running on Newton (Gantt 48 and 47).
- Slide 14: "1. In architecture BioLang TextCNN is used as a predictor and uses max pooling. Can we use a better one? 2. Gating uses softmax, when we use sigmoid it's better. Think about other type of gating approach not based on sigmoid approach, one paper uses GELU as gating mechanism, kind of like an activation function. One reason fusion approach might fail is because the architecture might cause some failure within. Can remove TextCNN and replace with something else or replace sigmoid or softmax, which is the better approach? If we have cross-attention and TextCNN do we need both?" Stands: a plan, not run. The plan changes one part at a time, the readout or the gate (slide 27). Nothing is written or run, and which comes first is a question for her on December 9.
