# 🧠 Image Classification and Feature Extraction Using CNN with Dimensionality Reduction

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://jiveshai-07-cnn-pca.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-PCA%20%7C%20SVM%20%7C%20LR-F7931E?logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/CNN-built%20from%20scratch%20in%20NumPy-013243?logo=numpy&logoColor=white)

**Live app:** https://jiveshai-07-cnn-pca.streamlit.app

An interactive study of how deep learning feature extraction and dimensionality reduction work together. A convolutional neural network (CNN) extracts features from images, PCA compresses those features, and SVM / Logistic Regression classify using either the original or the reduced features. The two are compared on accuracy, computational cost, and visualization.

## Problem statement

Use an image dataset with multiple categories. Implement a CNN to extract image representations, apply PCA to the extracted features, and train classifiers (SVM, Logistic Regression) on the reduced features. Compare the original CNN features with the PCA-reduced features and analyse the effect of dimensionality reduction on **computational requirements, visualization and classification accuracy**.

## Pipeline

```
8x8 digit image -> CNN (Conv -> Pool -> Conv -> Dense 128) -> 128-D features
                -> StandardScaler -> PCA (k components) -> SVM / Logistic Regression -> prediction
```

| Step | What happens |
|------|--------------|
| 1. Dataset | scikit-learn Digits: 1,797 grayscale images, 10 classes (75% train / 25% test, stratified) |
| 2. CNN | Built from scratch in NumPy (forward and backward pass, Adam optimizer) |
| 3. Feature extraction | 128-D vector from the dense layer before the output |
| 4. PCA | Tested with 2, 3, 5, 10, 16, 32, 64 components and with 95% variance retained |
| 5. Classification | SVM (RBF) and Logistic Regression on original and reduced features |
| 6. Comparison | Accuracy, F1, training time, prediction time, memory, 2-D visualization |

## CNN architecture

| Layer | Output shape |
|-------|--------------|
| Input | 1 x 8 x 8 |
| Conv 3x3 (8 filters) + ReLU | 8 x 8 x 8 |
| Max-pool 2x2 | 8 x 4 x 4 |
| Conv 3x3 (16 filters) + ReLU | 16 x 4 x 4 |
| Flatten | 256 |
| **Dense 128 + ReLU (feature layer)** | **128** |
| Dense 10 + softmax | 10 |

The CNN itself reaches **98.22%** test accuracy.

## Results

| Features | Dimensions | Variance kept | Logistic Regression | SVM (RBF) |
|----------|-----------:|--------------:|--------------------:|----------:|
| Original CNN | 128 | 100% | 98.22% | 98.67% |
| PCA-64 | 64 | 99.75% | 98.22% | 98.67% |
| PCA-32 | 32 | 98.42% | 98.22% | 98.67% |
| **PCA (95% variance)** | **17** | **95.03%** | **98.22%** | **98.44%** |
| PCA-10 | 10 | 89.06% | 98.00% | 98.22% |
| PCA-5 | 5 | 73.00% | 95.56% | 97.11% |
| PCA-2 | 2 | 40.78% | 62.22% | 65.56% |

### Key findings

- **Accuracy:** keeping 95% of the variance (17 of 128 dimensions) costs only about 0.2 percentage points for the SVM and nothing for Logistic Regression.
- **Computation:** the feature matrix shrinks from about 1,347 KB to 179 KB (7.5x smaller). Training and prediction time also drop, although on a dataset this small the differences are only milliseconds.
- **Visualization:** 2-D PCA of the CNN features separates the digit classes slightly better than 2-D PCA of raw pixels (silhouette 0.125 vs 0.104). Two components alone are not enough for good classification, accuracy drops sharply below about 5 components.

## Dashboard

The Streamlit app has five pages:

- **Overview**: pipeline explained step by step, dataset samples, headline result
- **CNN**: architecture and live training curves
- **PCA**: interactive slider to choose the number of components, explained variance curve, 2-D scatter plots
- **Results**: full comparison table and charts for accuracy, time and memory
- **Live Demo**: pick a test image and follow it through the CNN, PCA and classifier

## Run locally

```bash
git clone https://github.com/jiveshai-07/cnn-pca-project.git
cd cnn-pca-project
pip install -r requirements.txt
python train.py          # optional: retrains the CNN and regenerates artifacts/
streamlit run app.py
```

## Project structure

```
app.py               Streamlit dashboard
train.py             Runs the full experiment
src/cnn.py           CNN implemented in NumPy
src/pipeline.py      Feature extraction, PCA, classifiers, plots
artifacts/           Trained model, results.csv, summary.json, figures
.streamlit/          Theme configuration
requirements.txt     Python dependencies
```

## Tech stack

Python, NumPy, scikit-learn, pandas, matplotlib, Altair, Streamlit

## Author

MSc AI project by [@jiveshai-07](https://github.com/jiveshai-07)
