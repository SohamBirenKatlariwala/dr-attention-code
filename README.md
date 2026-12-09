# Windowed vs. Global Attention for Data-Efficient Diabetic Retinopathy Grading

Code and result tables for the paper of the same title. The experiment compares ViT-B/16, Swin-T and a hybrid
(Swin-T plus two global self-attention blocks), with ResNet-50 and EfficientNet-B0 as references. It uses a
deduplicated APTOS split (2,473 / 530 / 531 images), three seeds, training with and without augmentation, and
external testing on IDRiD.

## Contents
| Path | What it is |
|---|---|
| `notebooks/Transformer_Seeds_DR.ipynb` | Training and evaluation notebook (run on Kaggle, GPU T4). It produces every result table below. |
| `vit_seeds_download/vit_seed_results/` | Notebook output: `vit_seed_results.csv` (one row per run), `predictions/` (per-image test predictions), `external/` (per-image IDRiD predictions), `history_*.csv` (per-epoch validation scores), `data_efficiency_summary.csv` |
| `make_vit_paper_v2.py` | Computes every number quoted in the paper (means, s.d., paired bootstrap, per-grade recall, stability, data efficiency) into `vit_seeds_download/vit_numbers.json`, and draws `params_vs_qwk.png`, `data_efficiency.png`, `transformer_cm_seeds.png` |
| `make_vit_calibration.py` | Calibration analysis (ECE, NLL, temperature scaling, IDRiD reliability). Writes `vit_seeds_download/vit_calibration.json`, `reliability_idrid.png`, `idrid_cm.png` |
| `make_page_fill_figures.py` | Draws `training_dynamics.png` (validation QWK per epoch, every seed) and prints the data-efficiency table |
| `leakage_audit.py`, `leakage_audit/` | Split and duplicate audit: exact hashes per split and a vessel-fingerprint scan for near-identical pairs. The script needs the images; its output tables are included. |
| `ieee_vit/figures/` | Where the scripts write the figures |

## Data (not included)
The fundus images are not redistributed here. Download them from Kaggle:
- APTOS 2019, 224 x 224 version: `sovitrath/diabetic-retinopathy-224x224-2019-data`
- IDRiD (external test): `aaryapatel98/indian-diabetic-retinopathy-image-dataset`

The notebook reads both from `/kaggle/input/` and asserts the split sizes (2,473 / 530 / 531), so a wrong dataset
stops it at the start. To run `leakage_audit.py` locally, put the APTOS images in
`dr_dataset_224_2019/colored_images/<grade>/<image>.png`.

## Reproduce
1. Run `notebooks/Transformer_Seeds_DR.ipynb` on Kaggle with a GPU and both datasets attached. Seeds are 42, 43 and 44.
   Download its output into `vit_seeds_download/vit_seed_results/`. The tables from our run are already there, so
   you can skip this step.
2. Install the analysis requirements: `pip install -r requirements.txt`
3. Recompute the numbers and figures:
   ```
   python make_vit_paper_v2.py
   python make_vit_calibration.py
   python make_page_fill_figures.py
   ```

The inference latency in Table I comes from a separate exploratory run (Tesla T4, 50 forward passes) and is not
reproduced by these scripts.
