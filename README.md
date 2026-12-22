# AI-Coursework

Coursework implementations, notebooks, and experiments in Deep Learning and AI.

**Author:** **Trần Quang Minh – Meloncheo**

Notes are in English or Vietnamese.

## Repository Structure

```text
AI-Coursework/
├── 01_Python_and_DSA/
├── 02_Data_Analysis/
│   ├── 01_NumPy/
│   ├── 02_Pandas/
│   ├── 03_Visualization_and_EDA/
│   ├── 04_Statistics/
│   └── 05_Medical_Data/
├── 03_Machine_Learning/
│   ├── 01_KNN_and_KMeans/
│   ├── 02_Naive_Bayes/
│   ├── 03_Decision_Tree/
│   ├── 04_Linear_Regression/
│   ├── 05_Logistic_Regression/
│   ├── 06_Softmax_Regression/
│   └── 07_Genetic_Algorithm/
├── 04_Deep_Learning/
│   ├── 01_PyTorch_Basics/
│   ├── 02_Multi_Layer_Perceptron/
│   ├── 03_Convolution/
│   ├── 04_Multi_Label_Classification/
│   ├── 05_Training_CNN/
│   └── 06_CNN_Architectures/
└── 05_Projects/
    ├── 01_Gradient_Vanishing/
    ├── 02_VIC_Stock_Forecasting/
    ├── 03_FastAPI_Iris/
    ├── 04_Customer_Segmentation/
    └── 05_Data_Ingestion/
```

## Contents

### 01_Python_and_DSA

Sorting, recursion, stack, tree, graph and OOP.

### 02_Data_Analysis

- `01_NumPy/`: arrays, slicing, stacking, vectorize
- `02_Pandas/`: Series and DataFrame, retrieval, aggregation, cleaning, transformation
- `03_Visualization_and_EDA/`: plots on 200 orders, EDA on Online Retail
- `04_Statistics/`: confidence interval, mean and median filter, standard deviation, histogram, text retrieval, plagiarism check
- `05_Medical_Data/`: COVID-19 and diabetes

### 03_Machine_Learning

- `01_KNN_and_KMeans/`: KNN by hand and with scikit-learn, KNN regression, KNN on text, K-Means on Iris, customers, text and images
- `02_Naive_Bayes/`: Bernoulli and Gaussian Naive Bayes, central limit theorem, Play Tennis
- `03_Decision_Tree/`: entropy, Gini, credit card fraud, regression trees, SHAP and TreeSHAP
- `04_Linear_Regression/`: gradient descent on x², gold price, stochastic and vectorized versions on Advertising
- `05_Logistic_Regression/`: sigmoid and threshold, BCE and MSE loss, SGD, mini-batch, batch, tanh
- `06_Softmax_Regression/`: SGD and batch versions from scratch, credit card fraud with SMOTE
- `07_Genetic_Algorithm/`: from random search to selection, exploration and elitism

### 04_Deep_Learning

- `01_PyTorch_Basics/`: NumPy, TensorFlow and PyTorch side by side, autograd, regression with `torch.nn`, Twitter sentiment
- `02_Multi_Layer_Perceptron/`: Fashion-MNIST data loading, softmax and MLP on Fashion-MNIST and CIFAR-10
- `03_Convolution/`: output shapes of `nn.Conv2d`, classical filters, first CNNs, downsampling
- `04_Multi_Label_Classification/`: Classifier Chain, Label Powerset, Binary Relevance, C2AE
- `05_Training_CNN/`: a CNN that fails to train on CIFAR-10, then seven ways to fix it
- `06_CNN_Architectures/`: LeNet, VGG16, CNN with and without fully connected layers

### 05_Projects

- `01_Gradient_Vanishing/`: a 7-hidden-layer sigmoid MLP that does not learn, then larger initial weights, activation, optimizer, normalization, skip connection, layer-wise and progressive training
- `02_VIC_Stock_Forecasting/`: Linear, DLinear and NLinear by hand on 5 numbers, then on 5 years of VIC closing prices
- `03_FastAPI_Iris/`: a simple API, an Iris model served with FastAPI, input validation, then architecture, response contract and a multi-model server
- `04_Customer_Segmentation/`: behavioural features, K-Means++ and SHAP on Online Retail (MIT License, see its `LICENSE`)
- `05_Data_Ingestion/`: crawlers for arXiv, YouTube and Unsplash into a local data lake

## Setup & Usage

1. Install Jupyter and the packages used by the notebook you want to run: `numpy`, `pandas`, `openpyxl`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`, `opencv-python`, `torch`, `torchvision`, `torchsummary`, `tensorflow`, `gradio`, `gdown`, `scikit-multilearn`, `fastapi`, `uvicorn`, `shap`, `kagglehub`, `ucimlrepo`.
2. Fashion-MNIST and CIFAR-10 are downloaded into `data/` automatically (excluded via `.gitignore`).
3. The course data files are not included. The first cell of each notebook names the file it needs, and the path in the read cell has to be changed to where you keep it.
4. For the FastAPI folders 01 to 03, run `python train_model.py` first (not needed for `01_Simple_API`), then `python main.py`, and open `/docs` on the printed address. The other FastAPI folders and projects 04 and 05 have their own README.
