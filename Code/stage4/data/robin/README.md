# ROBIN small-molecule microarray results

These two files are the published screening results of the ROBIN library, copied here
unchanged so that [`pair_robin.py`](../../../shared_code/fusion/pair_robin.py) can rebuild
the `robin-rna` pair table from its sources rather than from a saved copy of its output.

| File | What it holds |
| --- | --- |
| `SMM_Sequence_Table_hit_rates.csv` | 36 nucleic acid targets: sequence, RNA or DNA, structure class, and the published hit rates |
| `SMM_Target_Hits.csv` | 24,572 compounds by 36 targets: the compound's SMILES string, then 1 for a hit, 0 for a screened non-hit, and an empty cell where that pair was not screened |

Source: the ROBIN repository of Yazdani et al. (`github.com/ky66/ROBIN`), under the MIT
license reproduced in `LICENSE`. The screen itself is reported in *Machine learning informs
RNA-binding chemical space* (Yazdani et al.).

`SMM_Biomolecule_Hits.csv` from the same release is not copied here: it rolls the per-target
columns up to any-nucleic-acid, any-RNA, any-DNA and any-G-quadruplex, which the per-target
matrix already carries at finer grain. The compound structure files on Figshare are not
needed either, because the matrix carries each compound's SMILES string.

To rebuild the table:

```bash
python -B -m shared_code.fusion.pair_robin Code/stage4/data/robin Code/stage4/data/pairs
```

Run it from `Code/`. It writes `Code/stage4/data/pairs/robin-rna/`.
