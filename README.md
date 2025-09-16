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

### 1. Train the CCR-GAN

Train the model on either dataset using dataset-specific configs (ensure Python 3.9 is active):

#### Example 1: Train on Stroke Dataset and generate Counterfactual Data

```bash
python CCRGAN.py
```

Run cells In[28] to In[49] in Data-preprocessing-Stroke.ipynb to restore the synthetic data to its original dimension and scale.

- Key Arguments stored in cyclesetting.py

## License

This code is for **academic research purposes only** and is licensed under Apache 2.0. For commercial use or further development, please contact the authors.

## Contact Information

For questions regarding code usage or manuscript content, please contact:

- Feng Wang
- Email: zjuwf2010@163.com
