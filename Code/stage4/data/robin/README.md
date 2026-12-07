# ROBIN small-molecule microarray results

These three files are the published screening results of the ROBIN library, copied here
unchanged so that [`pair_robin.py`](../../../shared_code/fusion/pair_robin.py) can rebuild
the `robin-rna` and `robin-rna-signal` pair tables from their sources rather than from saved
copies of its output.

| File | What it holds |
| --- | --- |
| `SMM_Sequence_Table_hit_rates.csv` | 36 nucleic acid targets: sequence, RNA or DNA, structure class, and the published hit rates |
| `SMM_Target_Hits.csv` | 24,572 compounds by 36 targets: the compound's SMILES string, then 1 for a hit, 0 for a screened non-hit, and an empty cell where that pair was not screened |
| `SMM_Zscore_CV.csv` | The same 24,572 compounds by 36 targets as continuous signal, three columns per target: `<target>_Z_final`, the Z-score the hit calls were thresholded on; `<target>_Z_score_treated`, a Z-score of the treated spots alone; and `<target>_CV_treated`, the coefficient of variation of the treated replicate spots in percent |

Source: the ROBIN repository of Yazdani et al. (`github.com/ky66/ROBIN`), under the MIT
license reproduced in `LICENSE`. The screen itself is reported in *Machine learning informs
RNA-binding chemical space* (Yazdani et al.).

`SMM_Biomolecule_Hits.csv` from the same release is not copied here: it rolls the per-target
columns up to any-nucleic-acid, any-RNA, any-DNA and any-G-quadruplex, which the per-target
matrix already carries at finer grain. The compound structure files on Figshare are not
needed either, because the matrix carries each compound's SMILES string.

`SMM_Zscore_CV.csv` is `SMM_full_results/SMM_Zscore_CV.csv` of that repository at commit
`2174e6092885bede8218cba35c31ee35a323fea4`: 31,565,587 bytes, SHA-256
`0a9b3c0d6c8918b3c3d66c6d11b939092118581af94ac048734f2e3f743d7945`. The builder records the
hash of the file it read in the table's `dataset.json`, and the tests compare it with this
one. Its empty cells are the same cells that are empty in the hit matrix.

To rebuild the tables:

```bash
python -B -m shared_code.fusion.pair_robin stage4/data/robin stage4/data/pairs
python -B -m shared_code.fusion.pair_robin signal stage4/data/robin stage4/data/pairs
```

Run them from `Code/`. The first writes `Code/stage4/data/pairs/robin-rna/` and the second
`Code/stage4/data/pairs/robin-rna-signal/`.
