# CCR-GAN-Healthcare-Augs

## Project Description

This repository hosts the official implementation of the **Cycle Counterfactual Residual Generative Adversarial Network (CCR-GAN)** proposed in our manuscript *"Enhancing Predictive Healthcare Models through Counterfactual Data Augmentation: A Novel Approach Leveraging Counterfactual Generative Adversarial Networks"* (submitted to **IEEE Journal of Biomedical and Health Informatics**).

The CCR-GAN addresses the scarcity of high-quality labeled medical data—a critical bottleneck for healthcare prediction models—by generating clinically meaningful counterfactual samples. Unlike traditional data generation methods that merely imitate existing patterns, our framework leverages residual structures and a cyclic architecture to:

1. Generate counterfactual states of real medical instances across diverse clinical outcomes;
2. Reconstruct original real instances from generated counterfactuals.

This dual process ensures the synthetic data is diverse, realistic, and actionable, ultimately enhancing the accuracy, robustness, and generalizability of downstream predictive healthcare models while preserving data privacy.

## Manuscript Information (Submitted)

### Authors

Feng Wang#, Shengqiang Chi#, Weiwei Zhu, Yu Tian, Tianshu Zhou, Jianghua Chen, Jingsong Li*

### Status

The manuscript has been submitted to **IEEE Journal of Biomedical and Health Informatics** and is currently under revision. Upon formal publication, the citation information below will be updated with final details.

### Citation (Placeholder)

To reference this work or use the code, please cite the manuscript as follows (update with final publication details after acceptance):

```bibtex
@article{wang2025ccrgan,
  author    = {Wang, Feng and Chi, Shengqiang and Zhu, Weiwei and Tian, Yu and Zhou, Tianshu and Chen, Jianghua and Li, Jingsong},
  title     = {Enhancing Predictive Healthcare Models through Counterfactual Data Augmentation: A Novel Approach Leveraging Counterfactual Generative Adversarial Networks},
  journal   = {IEEE Journal of Biomedical and Health Informatics},
  year      = {2025},
  volume    = {[To be updated]},
  number    = {[To be updated]},
  pages     = {[To be updated]},
  doi       = {[To be updated]}
}
```

## Environment Setup

### System Requirements

- **Operating System**: Ubuntu 20.04 LTS (recommended) / Windows 10

### Dependencies

- **Python Version**:3.9.17
- Core libraries (full version details are provided in `requirements.txt`)
  - Core framework, e.g., PyTorch 1.11.0
  - Other key libraries, e.g., numpy 1.24.3, pandas 1.5.3

### Installation Steps

1. Clone this repository to your local machine:
   
   ```bash
   git clone https://github.com/wf19920502/CCR-GAN-Healthcare-Augs.git
   cd CCR-GAN-Healthcare-Augs
   ```

2. Install dependencies (choose one method, ensure Python 3.9 is used):
   
   - **Option 1: Pip (simpler)**
     
     ```bash
     # Verify Python 3.9 is active
     python --version  # Should output "Python 3.9.x"
     pip install -r requirements.txt
     ```
   
   - **Option 2: Conda (avoids version conflicts)**
     
     ```bash
     # Create a Conda environment with Python 3.9
     conda create -n ccr-gan-env python=3.9.17
     conda activate ccr-gan-env
     # Install dependencies
     pip install -r requirements.txt
     ```

#### Datasets

The CCR-GAN is evaluated on two healthcare datasets (consistent with the manuscript):

### 1. Stroke Prediction Database (Public)

- **Source**: Publicly available (Kaggle: [Stroke Prediction Dataset](https://www.kaggle.com/fedesoriano/stroke-prediction-dataset))
- **Size**: 4,886 patient records
- **Key Features**: Demographic (age, gender), clinical (hypertension, heart disease), lifestyle (smoking status), and physiological (avg glucose level, BMI) attributes; target: stroke occurrence (binary).

### 2. Hemodialysis (HD) Dataset (Restricted)

- **Source**: Internal/partner dataset (not publicly available due to privacy regulations)
- **Size**: 1,229 patient records
- **Key Features**: Demographic information, diagnoses, medications, examinations, laboratory tests, and surgical records; target: death occurred within one year after the first 90 days(binary).

### Preprocessing

1. Run preprocessing script:
   
   Run cells In[1]-In[27] in Data-preprocessing-Stroke.ipynb to preprocess stroke data.

2. Processed Data Structure:
   
   ```
   CCR-GAN-Healthcare-Augs/
   └── data/
       ├── Data_preprocess/
       │   ├── Data-preprocessing-Stroke.ipynb
       │   └── Stroke/
       │         ├── stroke_header.npy
       │         ├── stroke_train.npy
       │         └── stroke_test.npy
       ├── OriginData/
       │   └── Stroke/
       │          └──healthcare-dataset-stroke-data.csv
       └─ SynData/
              └── onehot_Binary_stroke/
                         └──syndata/
                               ├──cycleRGANTrainer.npy
                               ├──stroke_train.npy
                               └──stroke_test.npy
   ```

## Code Structure

```plaintext
CCR-GAN-Healthcare-Augs/
├── LICENSE               # License file specifying usage terms
├── README.md             # Project documentation (this file)
├── requirements.txt      # Dependencies list (Python 3.9 compatible)
├── data/                 # Data storage directory
│   ├── Data_preprocess/  # Data preprocessing files
│   │   ├── Data-preprocessing-Stroke.ipynb  # Jupyter notebook for stroke data preprocessing
│   │   └── Stroke/       # Preprocessed stroke data
│   │       ├── stroke_header.npy    # Feature name array
│   │       ├── stroke_test.npy      # Test set data
│   │       └── stroke_train.npy     # Training set data
│   ├── OriginData/       # Original raw datasets
│   │   └── Stroke/
│   │       └── healthcare-dataset-stroke-data.csv  # Raw stroke dataset
│   └── SynData/          # Generated synthetic data
│       └── onehot_Binary_stroke/    # One-hot encoded binary stroke synthetic data
│           ├── cycleAE.npy          # Data generated by CycleAE
│           ├── cycleRGANTrainer.npy # Data generated by CycleRGAN
│           ├── stroke_test.npy      # Synthetic test set
│           ├── stroke_train.npy     # Synthetic training set
│           └── syndata/             # Subdirectory for additional synthetic data
│               ├── cycleRGANTrainer.npy
│               ├── stroke_test.npy
│               └── stroke_train.npy
├── model/                # Trained model weights
│   └── stroke/           # Models corresponding to stroke dataset
│       ├── CycleAE.pth   # CycleAE model weights
│       └── classifier.pth # Classifier model weights
└── src/                  # Core source code
    ├── AE.py             # Autoencoder implementation
    ├── CCRGAN.py         # Core implementation of CCR-GAN
    ├── EMRRGAN.py        # Implementation of EMRRGAN (comparison method)
    ├── GAN.py            # Basic GAN implementation
    ├── WGAN.py           # Implementation of WGAN (comparison method)
    ├── cycleModel.py     # Cycle-consistency model components
    └── cyclesetting.py   # Configuration parameters for cycle models
```

## Usage Instructions

### Train the CCR-GAN

Train the model on either dataset using dataset-specific configs (ensure Python 3.9 is active):

#### Example 1: Train on Stroke Dataset and generate Counterfactual Data

```bash
python CCRGAN.py
```

Run cells In[28] to In[49] in Data-preprocessing-Stroke.ipynb to restore the synthetic data to its original dimension and scale.

- Key Arguments stored in cyclesetting.py

### Computational Complexity Analysis

To address concerns about computational cost, we measured total running time and peak memory of CCR-GAN and baseline models (GAN, WGAN, DPGAN, EMR-WGAN, and medGAN) under identical hardware and software conditions. All experiments were conducted on a consistent hardware platform: an Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz, and 32 GB DDR4 RAM, using PyTorch 1.11.0 (CPU version, without CUDA support). Results are summarized in SUPPLEMENTARY TABLE 1:

<h3>SUPPLEMENTARY TABLE 1</h3>
<p>Complexity Analysis Results</p>
<table border="1" cellpadding="6" style="border-collapse: collapse; width: 100%;">
 <thead>
 <tr>
 <th rowspan="2" style="text-align: center;">Methods</th>
 <th colspan="2" style="text-align: center;">Stroke</th>
 <th colspan="2" style="text-align: center;">HD</th>
 </tr>
 <tr>
 <th style="text-align: center;">Total Training Time (min, mm:ss)</th>
 <th style="text-align: center;">Peak Memory (MiB)</th>
 <th style="text-align: center;">Total Training Time (min, mm:ss)</th>
 <th style="text-align: center;">Peak Memory (MiB)</th>
 </tr>
 </thead>
 <tbody>
 <tr>
 <td style="text-align: center;">DPGAN</td>
 <td style="text-align: center;">3:50</td>
 <td style="text-align: center;">239.16</td>
 <td style="text-align: center;">1:22</td>
 <td style="text-align: center;">196.75</td>
 </tr>
 <tr>
 <td style="text-align: center;">EMR-WGAN</td>
 <td style="text-align: center;">5:07</td>
 <td style="text-align: center;">196.36</td>
 <td style="text-align: center;">1:42</td>
 <td style="text-align: center;">197.16</td>
 </tr>
 <tr>
 <td style="text-align: center;">GAN</td>
 <td style="text-align: center;">2:40</td>
 <td style="text-align: center;">195.18</td>
 <td style="text-align: center;">0:51</td>
 <td style="text-align: center;">195.61</td>
 </tr>
 <tr>
 <td style="text-align: center;">medGAN</td>
 <td style="text-align: center;">3:49</td>
 <td style="text-align: center;">195.41</td>
 <td style="text-align: center;">1:21</td>
 <td style="text-align: center;">197.17</td>
 </tr>
 <tr>
 <td style="text-align: center;">WGAN</td>
 <td style="text-align: center;">2:36</td>
 <td style="text-align: center;">195.38</td>
 <td style="text-align: center;">2:31</td>
 <td style="text-align: center;">195.89</td>
 </tr>
 <tr>
 <td style="text-align: center;">CCR-GAN</td>
 <td style="text-align: center;">5:05</td>
 <td style="text-align: center;">207.39</td>
 <td style="text-align: center;">7:44</td>
 <td style="text-align: center;">248.52</td>
 </tr>
 </tbody>
</table>

| Methods  | Stroke                           |                   | HD                               |                   |
| -------- | -------------------------------- | ----------------- | -------------------------------- | ----------------- |
|          | Total Training Time (min, mm:ss) | Peak Memory (MiB) | Total Training Time (min, mm:ss) | Peak Memory (MiB) |
| DPGAN    | 3:50                             | 239.16            | 1:22                             | 196.75            |
| EMR-WGAN | 5:07                             | 196.36            | 1:42                             | 197.16            |
| GAN      | 2:40                             | 195.18            | 0:51                             | 195.61            |
| medGAN   | 3:49                             | 195.41            | 1:21                             | 197.17            |
| WGAN     | 2:36                             | 195.38            | 2:31                             | 195.89            |
| CCR-GAN  | 5:05                             | 207.39            | 7:44                             | 248.52            |

Notes：

1. Total Training Time: Wall time (real elapsed time) for the complete training process (2 000 epochs on full-batch data).
2. Peak Memory: Measured via Python memory_profiler library (v0.61.0) using the %memit IPython magic command. The value represents the maximum system memory (DDR4 RAM) occupied during the entire training cycle (corresponding to the "Total Training Time" in this table) —— including memory consumption by model parameters, computation graph, training data loading, optimizer, and intermediate calculation tensors (no exclusion of training-related components).

**Computational overhead of CCR-GAN**: From SUPPLEMENTARY TABLE 1, CCR-GAN exhibits the highest (or near-highest) total training time across both datasets. Its peak memory footprint also falls into the higher range among all models. Future research may focus on optimizing the model architecture to reduce computational overhead while maintaining performance.
**Factor influencing computational cost**: A notable discrepancy emerges in the cost drivers between CCR-GAN and baseline models: Baseline models (GAN, WGAN, DPGAN, EMR-WGAN, medGAN) require longer training times on the Stroke dataset than on the HD dataset. In contrast, CCR-GAN incurs higher training time and memory cost on the HD dataset. This difference in computational cost can be attributed to the characteristics of the datasets. We uniformly used 70% of the raw data to construct the training sets for both tasks. Specifically, the Stroke training set contains 3,420 samples with a relatively small feature space (3 continuous features and 7 discrete features), while the HD training set has fewer samples (860 in total) but a significantly larger feature dimension (16 continuous features and 26 discrete features).This discrepancy in dataset properties reveals a key distinction in what drives computational costs for different models: baseline models (GAN, WGAN, DPGAN, EMR-WGAN, and medGAN) exhibit greater sensitivity to sample size in terms of computational cost, whereas CCR-GAN’s cost is more strongly influenced by the total number of features (both continuous and discrete).

**Real-World Feasibility**：As shown in SUPPLEMENTARY TABLE 1, all models (including CCR-GAN) have memory requirements within the range of common CPU hardware (peak memory < 250 MiB, well below the 32 GB DDR4 RAM of the test platform). Additionally, the total training time (≤ 8 min for all models) is feasible for real-world deployment—even in resource-constrained environments, such costs are manageable for routine training and application.
We believe the supplementary complexity analysis and detailed rationale above fully address the concerns about computational cost and real-world feasibility.

## License

This code is for **academic research purposes only** and is licensed under Apache 2.0. For commercial use or further development, please contact the authors.

## Contact Information

For questions regarding code usage or manuscript content, please contact:

- Feng Wang
- Email: zjuwf2010@163.com
