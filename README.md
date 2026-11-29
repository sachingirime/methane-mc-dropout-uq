<div align="center">

# Beyond Accuracy: A Monte Carlo Dropout Framework for Decomposing Predictive Uncertainty in Multi-Modal Methane Plume Segmentation

**[Sachin Giri](https://github.com/sachingirime), YangQuan Chen**

University of California, Merced

**IEEE International Geoscience and Remote Sensing Symposium (IGARSS) 2026**, pp. 4133–4137

[![Paper](https://img.shields.io/badge/DOI-10.1109%2FIGARSS60577.2026.11730678-blue)](https://doi.org/10.1109/IGARSS60577.2026.11730678)
[![Dataset](https://img.shields.io/badge/Dataset-STARCOP%20(Zenodo)-2C7BB6)](https://zenodo.org/records/7863343)
[![Model](https://img.shields.io/badge/Model-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/models/sachingiri348/multi-modal-methane-detection)
[![Hugging Face](https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/girisachin248/methane-crossattn-fotv)
[![Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1cKmxbpOJteIUZGVqfd_Q12edce_SR5n5?usp=sharing)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

<p align="center">
  <img src="assets/true_positive_gating.jpg" width="100%" alt="Hybrid gating on a true-positive tile"/>
  <br/><em>A true-positive tile. Top: input, ground truth, mean prediction, the gated prediction, and the part the gate rejected. Bottom: total, aleatoric and epistemic uncertainty. The epistemic map forms a halo at the plume boundary; the gate removes that edge noise and keeps the confident core.</em>
</p>

## Abstract

To ensure the trustworthy deployment of deep learning models in critical environmental monitoring tasks, such as methane plume segmentation, quantifying predictive uncertainty is essential. As highlighted in recent comprehensive surveys, Uncertainty Quantification (UQ) provides a vital pathway to model reliability, often achieved through Bayesian approximation or ensemble methods [1]. In this work, we propose a Bayesian Multi-Modal with Fractional-Order Total Variation (FOTV) framework that adapts Monte Carlo (MC) Dropout to treat the deep neural network as a probabilistic model, effectively approximating its posterior predictive distribution. This sampling-based strategy—conceptually analogous to Markov-Chain Monte Carlo (MCMC) techniques used to approximate the Ideal Observer for signal detection—allows us to generate a statistically significant ensemble of predictions from a single model at inference time. Leveraging Information Theory, we compute pixel-wise uncertainty maps that crucially differentiate between aleatoric uncertainty (inherent data noise) and epistemic uncertainty (model ignorance). Furthermore, we introduce a novel object-level hybrid gating mechanism, dynamically calibrated on the uncertainty distribution of false positives, to autonomously filter out-of-distribution artifacts. This approach yields a robust, interpretable measure of model confidence, significantly enhancing reliability for real-world remote sensing applications.

## Method

- **Backbone.** The deterministic multi-modal model from our IFAC 2026 paper ([methane-crossattn-fotv](https://github.com/sachingirime/methane-crossattn-fotv)). AVIRIS-NG and simulated WorldView-3 SWIR streams with Transformer bottlenecks are fused by bi-directional cross-attention, and the model is trained with Beer–Lambert, reaction–diffusion and FOTV losses.
- **MC dropout.** Dropout stays active at test time. *T* stochastic passes approximate the posterior predictive mean $\bar p = \frac{1}{T}\sum_t \hat p_t$.
- **Uncertainty decomposition.** Total uncertainty is the predictive entropy $H[\bar p]$. Aleatoric uncertainty is the expected entropy $\frac{1}{T}\sum_t H[\hat p_t]$. Epistemic uncertainty is the difference: the mutual information between the prediction and the weights.
- **Hybrid gate.** The threshold τ is the 25th percentile of the epistemic uncertainty of false positives. A detection is kept if its mean probability exceeds β = 0.75 or its epistemic uncertainty is below τ.

## Results

STARCOP test set (342 tiles). Values are copied from Table I of the paper. Baseline and HyperSTARCOP values are as published by STARCOP.

| Model | Det. (Strong) ↑ (> 1000 kg/hr) | Det. (Weak) ↑ (≤ 1000 kg/hr) | FPR ↓ (% tiles) | AUPRC ↑ (%) |
|:---|:---:|:---:|:---:|:---:|
| Baseline (mag1c + morpho) | 67.45 | 39.95 | 75.43 | N/A |
| HyperSTARCOP (mag1c) | 74.15 ± 6.10 | 47.57 ± 4.17 | 52.11 ± 10.98 | 49.41 ± 5.49 |
| HyperSTARCOP (mag1c + rgb) | 81.96 ± 3.71 | 43.42 ± 5.72 | 43.66 ± 7.36 | 51.99 ± 2.76 |
| Single-Modality (AVIRIS-NG) | 100.00 | 93.52 | 11.43 | 62.42 |
| Multi-Modality (w/o FOTV) | 98.25 | 91.67 | 4.00 | 73.84 |
| Multi-Modality (Full Framework) | 98.25 | 89.81 | 3.43 | 76.68 |
| Bayesian Multi-Modality (Ours) | 98.25 | 87.04 | 2.29 | 74.47 |

The Bayesian variant reaches a pixel-level F1 of 0.7374 and a Cohen's kappa of 0.7364.

<p align="center">
  <img src="assets/false_positive_gating.jpg" width="100%" alt="Hybrid gating on a false-positive tile"/>
  <br/><em>A false-positive tile. The predicted "ghost plume" has uniformly high epistemic uncertainty, so the gate rejects it entirely.</em>
</p>

## Usage

This repository holds the paper's evaluation and figure notebook, unchanged and with its saved outputs. Training code is not included.

```bash
pip install -r requirements.txt
```

1. Download the [STARCOP dataset](https://zenodo.org/records/7863343) (`STARCOP_test/` and `test.csv`). Point `TEST_ROOTS` and `CSV_PATH` / `TEST_CSV_PATH` in each cell to your copy; the notebook uses `/hdd/starcop`.
2. Download `multimodal_fotv_a_1.2_w_0.05_generator_optimized_v2.pth` from [Kaggle Models](https://www.kaggle.com/models/sachingiri348/multi-modal-methane-detection) or [Hugging Face](https://huggingface.co/girisachin248/methane-crossattn-fotv) and place it next to the notebook.
3. Run [`UQ_final.ipynb`](UQ_final.ipynb), or open it in [Colab](https://colab.research.google.com/drive/1cKmxbpOJteIUZGVqfd_Q12edce_SR5n5?usp=sharing):

| Cell | Output |
|---|---|
| Paper visualization suite | Figs. 3 and 4 (prediction, gating and uncertainty maps for the true-positive and false-positive tiles) |
| Final paper visualization | Figs. 5 and 6 (aleatoric vs epistemic manifold and the gating threshold) |
| FOTV multi-modal evaluation, UQ enhanced | Table I, Bayesian Multi-Modality row |

## Notes on reproducing

We re-ran the notebook on the released checkpoint. The figure cells and the table cell implement the gate differently:

- **Figure cells (Figs. 3–6).** These use object-level gating as described in the paper: connected components, per-object mean epistemic uncertainty, and *T* = 30 passes. τ comes out at about 0.0025.
- **Table I cell.** This gates per pixel with *T* = 10 passes, and its calibration returns **τ = NaN**. Under fp16 autocast some MC samples are exactly 0 or 1, so the entropy terms hit 0·log 0 = NaN, and `np.percentile` returns NaN. Because `epistemic < NaN` is always false, the gate reduces to keeping pixels whose mean probability exceeds 0.75.
- **Re-run values.** The re-run gives FPR 2.29, detection 98.25 (strong) and 87.96 (weak), and AUPRC 74.74. The paper reports 87.04 and 74.47; MC dropout is not seeded, so these vary slightly from run to run.
- **Calibration data.** All cells calibrate τ on STARCOP test tiles (the table cell uses the first 20 test batches), because STARCOP has no separate validation split. The paper describes calibration on a validation set.
- **Colab copy.** The Colab notebook has a single "Final Visualization Suite" cell for Figs. 3 & 4, where this repository's notebook has two "Fused Visualization Suite" cells. The other code cells, including the Table I cell, are identical.
- **Column names.** "Det." is a detection rate: the fraction of plume tiles with more than 10 predicted pixels and at least 1 pixel of overlap with the label. Our IFAC paper reports the same numbers under the name F1s/F1w.

## Citation

```bibtex
@inproceedings{giri2026beyond,
  title     = {Beyond Accuracy: A {Monte Carlo} Dropout Framework for Decomposing Predictive Uncertainty in Multi-Modal Methane Plume Segmentation},
  author    = {Giri, Sachin and Chen, YangQuan},
  booktitle = {IGARSS 2026 - 2026 IEEE International Geoscience and Remote Sensing Symposium},
  pages     = {4133--4137},
  year      = {2026},
  month     = aug,
  publisher = {IEEE},
  doi       = {10.1109/IGARSS60577.2026.11730678}
}
```

## Acknowledgements

This work was supported by the **Center for Methane Emission Research and Innovation (CMERI)** through the University of California, Merced Climate Action Seed Funds grant ([methane.ucmerced.edu](https://methane.ucmerced.edu)).

The AVIRIS-NG and simulated WorldView-3 tiles, labels, mag1c products and evaluation protocol come from **[STARCOP](https://github.com/spaceml-org/STARCOP)** (Růžička *et al.*, *Scientific Reports* 13, 19999, 2023). The metric helper functions in the notebook follow STARCOP's `metrics.py`.
