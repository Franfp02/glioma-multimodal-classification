# Third-Party Notices

The original code in this repository is distributed under the MIT License (see [`LICENSE`](LICENSE)). This document identifies third-party material, dependencies and data sources, which retain their own terms and are **not** relicensed under the MIT License. It does not constitute legal advice. Before any commercial use or clinical deployment, the current terms of each component must be verified.

Last reviewed: December 2026.

---

## 1. Third-party code fragments in this repository

### 1.1 Stabl (BSD-3-Clause-Clear)

`MulticlassALogitLasso.fit`, in `glioma/models/stabl_variants.py`, is adapted from `ALogitLasso.fit` in `stabl/adaptive.py` (lines 304-314, commit `1d07f85` of <https://github.com/gregbellan/Stabl>). Its license notice is reproduced below:

```text
The Clear BSD License

Copyright (c) 2023, SurgeCare
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted (subject to the limitations in the disclaimer
below) provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its contributors may be used
  to endorse or promote products derived from this software without specific
  prior written permission.

NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY THIS
LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.
```

### 1.2 TMM reference sample rule (edgeR, GPL >= 2)

The R function `glioma_tmm_reference`, embedded as text in `glioma/utils/r_bridge.py`, reproduces the mathematical rule documented in `?calcNormFactors` for choosing the TMM reference sample (the column whose CPM upper quartile is closest to the mean of the upper quartiles), because edgeR does not return that index; it also includes edgeR's fallback for the degenerate case. These are a few lines, very close to the original edgeR expression (GPL >= 2 license), and are declared here for transparency and academic attribution.

References: Robinson, M. D., & Oshlack, A. (2010). A scaling normalization method for differential expression analysis of RNA-seq data. *Genome Biology, 11*, R25. Robinson, M. D., McCarthy, D. J., & Smyth, G. K. (2010). edgeR. *Bioinformatics, 26*(1), 139-140.

---

## 2. External repositories (not redistributed)

These are cloned manually into `references/`, which is not tracked in Git.

| Repository | License as read from disk | Use in this project |
|---|---|---|
| [Stabl](https://github.com/gregbellan/Stabl) | BSD-3-Clause-Clear, (c) 2023 SurgeCare | Imported and subclassed, plus the fragment in section 1.1 |
| [MIL-Lab](https://github.com/mahmoodlab/MIL-Lab) | CC BY-NC-ND 4.0, (c) Mahmood Lab. Its `LICENSE` states CC BY-NC-ND 4.0 and its `pyproject.toml` states CC BY-NC 4.0; as a precaution, the more restrictive one (CC BY-NC-ND 4.0) is taken as the reference | Imported and subclassed at runtime (ABMIL, CLAM-SB, DTFD-MIL) |
| [trident](https://github.com/mahmoodlab/trident) | CC BY-NC-ND 4.0 | Invoked from the command line (segmentation, patching and feature extraction) |
| [CLAM](https://github.com/mahmoodlab/CLAM) | GPL-3.0 | No code is redistributed. `glioma/models/clam_mb.py` is a reimplementation based on the paper |
| [DTFD-MIL](https://github.com/hrzhang1123/DTFD-MIL) | MIT, (c) 2022 Hongrun Zhang | No code is redistributed. The explainability code reimplements equations 8-9 of the paper |

CLAM method: Lu, M. Y., et al. (2021). *Nature Biomedical Engineering, 5*, 555-570. <https://doi.org/10.1038/s41551-020-00682-w>

---

## 3. Models and libraries with specific terms

| Component | Status | Use |
|---|---|---|
| [smooth-topk](https://github.com/oval-group/smooth-topk) (`topk`, commit `12c1645`) | **Conflict:** its `LICENSE` file is MIT, (c) 2020 Leonard Berrada, but the package metadata (`setup.py`) declares "GNU General Public License". The discrepancy originates upstream; its code is not redistributed, and verifying the current terms before any commercial use is recommended | Imported and subclassed (`SmoothTop1SVM`) |
| [HEST tissue segmenter](https://huggingface.co/MahmoodLab/hest-tissue-seg) | CC BY-NC-SA 4.0, according to the trident README. Its weights are not redistributed; verify its Hugging Face model card before any commercial use | Tissue segmentation through trident |
| [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) | **Apache-2.0** (verified on its Hugging Face model card and gated access agreement). It is provided *as-is*, without warranties; it has not been reviewed, certified or approved by the FDA, EMA, MHRA or other health authorities; any healthcare use requires independent validation and regulatory compliance; the user assumes responsibility for complying with GDPR/HIPAA. Its weights are not redistributed | Patch feature extractor |
| `modelos_definitivos_v1.0-tfm.zip` (Release `v1.0-tfm`, incl. `abmil_final_model.pt`) | Not covered solely by the MIT License of the code. `abmil_final_model.pt` contains the ABMIL head trained on `bioptimus/H-optimus-0` (Apache-2.0) *embeddings* and TCGA/GDC data. Intended purpose: research and teaching; it is not a medical device and has not been clinically validated | Final models, distributed through GitHub Releases |

H-optimus-0: Saillard, C., Jenatton, R., Llinares-López, F., Mariet, Z., Cahané, D., Durand, E., & Vert, J.-P. (2024). *H-optimus-0* [Software]. Bioptimus. <https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0>

---

## 4. `environment.yml` dependencies (not redistributed)

Licenses as declared in the metadata installed in `bio_multimodal_env`. Transitive dependencies are not covered.

| Declared license | Packages |
|---|---|
| GPL (2 or 3, depending on the package) | r-base, r-statmod, r-lme4, bioconductor-edger, bioconductor-limma, bioconductor-variancepartition, rpy2, scikit-survival (GPLv3+, required by MIL-Lab) |
| LGPL | openslide, openslide-python, bioconductor-pvca |
| Artistic-2.0 | bioconductor-biomart, bioconductor-org.hs.eg.db, bioconductor-annotationdbi, bioconductor-clusterprofiler |
| BSD | pytorch, torchvision, numpy, pandas, scipy, scikit-learn, statsmodels, h5py, umap-learn, seaborn, networkx, psutil, pynvml, joblib, gseapy |
| Apache-2.0 | xgboost, requests, gdc-client, tenacity, timm, transformers, safetensors, pyarrow, opencv-python, huggingface_hub, osqp |
| MIT | pip, openpyxl, pyyaml, adjusttext, shap, pytest, knockpy |
| Other | python (Python-2.0), matplotlib (PSF-2.0), pillow (HPND), tqdm (MPL-2.0 and MIT), mkl (Intel proprietary) |
| Conda metapackage | pytorch-cuda: the NVIDIA CUDA libraries it installs are governed by their own terms/EULA and are not redistributed |

---

## 5. Data and resources

| Source | What is in the repository | Terms |
|---|---|---|
| TCGA-LGG and TCGA-GBM via GDC (Data Release 46.0) | Manifests, data splits, derived metadata, per-patient results and slide crops visible in the figures | Subject to the GDC/TCGA data use policies. The crops visible in the figures come from open-access, de-identified diagnostic slides. The TCGA Research Network (<https://www.cancer.gov/tcga>) must be acknowledged |
| Ceccarelli, M., et al. (2016). *Cell, 164*(3), 550-563. <https://doi.org/10.1016/j.cell.2015.12.028> | Per-patient molecular and clinical annotations in `data/processed/splits/patient_splits.csv` (the original supplementary table is not included) | Citation required; reuse of the original information remains subject to the terms of the publisher and the authors |
| MSigDB 2025.1.Hs (Hallmark and GO BP) | The `.gmt` files are not included; only enrichment results shown in the figures | The `.gmt` files are governed by the MSigDB terms |
