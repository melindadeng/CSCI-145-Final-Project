The data can be downloaded at the following link: https://figshare.com/articles/dataset/Meyer_et_al_2026_Central_T_cell_tolerance_from_sparse_peptide_sampling_ScienceAdvances_-_Datasets/32952404. 

The data was processed and analyzed using mathematical methods from Meyer et al. (2026) and the code in the rest of this project as discussed in the main README.md file.

## Required inputs

Create the folder `data/raw/` in the repository. Download the three files below from the [Meyer et al. dataset](https://doi.org/10.6084/m9.figshare.32952404) and place them directly in that folder, uncompressed, with the filenames unchanged.

- `human_grcg38_GSE201719_netMHCpan4_all_thymic_sixmer_abundance_binding.csv`
- `human_grcg38_netMHCpan4_all_gtex_sixmer_abundance_binding_all.csv`
- `xreact_all_vs_self_r1.15_carl.txt`

Together these files occupy about 7.7 GiB. The other files in the deposit are optional. Run `python run.py` from the repository root to generate the tables in `data/results/` and plots in `figures/`.
