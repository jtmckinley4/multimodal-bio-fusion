# Vendored from Mina, 2026-12-18

Her reference implementation of the protocol in
[Selective Residual Block Cross-Attention v10](../../../../docs/planning/Selective_Residual_Block_Cross_Attention_v10.docx), received by email on 2026-12-18
as two RAR attachments alongside the v10 document.

**These two files are unchanged and are not ours to edit.** They are kept
byte-identical to what she sent so that she can review her own code without
diffing it against our additions. Everything we build goes in sibling modules
that import from here. If one of them has to change, raise it with her first and
record the change in this file.

| File | MD5 | Source attachment |
|------|-----|-------------------|
| `section4_fusion.py` | `26fc08b0f180cdca8632dc6fc947305f` | [section4_fusion (1).rar](<../../../../docs/planning/section4_fusion (1).rar>) |
| `stage0_anchored.py` | `3d77a71e855c6475d933a1c8933f9bd1` | [stage0_anchored.rar](../../../../docs/planning/stage0_anchored.rar) |

The only change made was to the file name: the attachment unpacks as
`section4_fusion (1).py`, and `stage0_anchored.py` imports it as
`section4_fusion`, so the suffix had to go or the import fails.

## What each file holds

`section4_fusion.py` covers Sections 2 to 8 of the document. `Section4` implements
arm A1, as `force_null=True`, and arm D, the routed model, for both the coding
codon grid and the unaligned pair tasks. It also carries the partition helpers
(`uniform`, `partition_constrained`, `legal_codon_cuts`, `check_spans`), the
`Sample` container, `align_cds`, `TextCNN`, and `FrozenEncoders`, which downloads
pinned HuggingFace checkpoints and is reached only through `--pretrained`.

`stage0_anchored.py` covers Section 1.2, the anchored selective correction that
the document says to run before Sections 2 to 8. Arms T0, T2, T3, T4 and T5 are
the `mode` argument plus `aux_shuffle`; T1 is `Section4` with `force_null=True`.
It imports from `section4_fusion`, so the two files have to sit side by side.

## This directory is vendored, not a package

There is deliberately no `__init__.py`. `stage0_anchored.py` imports
`section4_fusion` as a flat module, which is how she wrote it, so code that uses
either file puts this directory on `sys.path` rather than importing it as a
package. Adding `__init__.py` and rewriting her import to a relative one would
make these files no longer hers.

## Checks run on receipt

Both self-tests were run on 2026-12-18 and both pass on synthetic tensors, with
no network access. Neither measures predictive accuracy; they check that the
mechanism behaves as the document says.

```
python section4_fusion.py
python stage0_anchored.py
```

`section4_fusion.py` reports forced-NULL error of 0 under both partition
policies, deterministic inference, router gradients with 24 of 24 attention
matrices updating, and the routing calibration working: at J = 8 the training
NULL rate is 0.509, uncalibrated inference is 1.000, and calibration brings
inference to 0.521.

`stage0_anchored.py` reports T0 and all-NULL both reproducing the anchor with
zero error, the anchor head frozen and unchanged after an optimizer step, the
five arms differing from one another, and the three-class additive-logit form
for E. coli returning the right shape.

That uncalibrated figure of 1.000 is the behaviour the document warns about in
Section 1.2 step 5 and step 10: inference takes an argmax, so without the
calibrated offset every block routes to NULL and the arm silently becomes T0.
Her step 9 calibration is a precondition for any held-out number, not a
refinement.
