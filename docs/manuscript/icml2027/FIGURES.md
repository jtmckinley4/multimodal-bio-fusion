# Figure plan

These are proposed displays for Methods and Results. The numbers refer to [evidence questions](CLAIMS.md). Check the generated files, comparisons and captions before citing them. Result paths start at the repository root.

| # | Section | Figure | Built by | From |
|---|---------|--------|----------|------|
| 1 | Methods | `fusion_architectures.pdf` | [make_fusion_heads_figure.py](../figure-sources/make_fusion_heads_figure.py) | schematic, no data |
| 2 | Question 1 | `seeds_fusion_grid.pdf` | [make_three_seed_figures.py](../figure-sources/make_three_seed_figures.py) | `Code/stage4/results/newton_h100_seeds012` |
| 3 | Question 3 | `partner_panel_rpi2241_newton.pdf` | [make_partner_figures.py](../figure-sources/make_partner_figures.py) | `Code/stage4/results/partner_tasks_newton` |
| 4 | Question 4 | `newton_anchor_correction.pdf` | [make_newton_figures.py](../figure-sources/make_newton_figures.py) | `Code/stage4/results/anchor_correction` |

## Appendix figures

| Figure | From |
|--------|------|
| `partner_splits.pdf` | split construction, schematic |
| `seed_protocol.pdf` | protocol, schematic |
| `newton_grouped_stability.pdf` | `Code/stage4/results/grouped_stability_v1` |
| `attention_tests.pdf` | fusion-variant returns |
| `newton_anchor_attention.pdf` | `Code/stage4/results/anchor_cross_attention_v1` |
| `fig4_layerwise_agreement.pdf` | encoder agreement study |
| `fig5_gain_vs_alignment.pdf` | encoder agreement study |
| `task_coverage.pdf` | schematic |

## Two things to fix before submission

Some saved figures bake wording into the image that the text no longer uses, "disjoint"
and "degree baseline" among them. Those images need regenerating from their sources so the
figure and the caption agree.

Every figure in the main body must be legible in grayscale at one column width, which is
about 3.25 inches. Check each one at that size rather than at the size it was drawn.
