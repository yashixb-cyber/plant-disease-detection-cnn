# 🌿 Plant Disease Detection using Convolutional Neural Networks

**Artificial Neural Networks & Deep Learning — PBL (AI253IA)**

A deep-learning system that looks at a photo of a plant leaf and predicts whether it is **healthy** or which **disease** it has, out of **38 classes across 14 crops**.

The project goes step by step from a **CNN built from scratch**, to **MobileNetV2 transfer learning**, to a final **ensemble of EfficientNetV2 models** trained on both lab photos and **real field photos**. Every model is evaluated with accuracy, precision, recall, F1 and confusion matrices, on lab photos and on real-world photos, and the final system is served in a **web app**.

## 🏆 Final results at a glance

| Test (photos never used in training) | Accuracy |
|---|---|
| **Lab photos** (PlantVillage, 8,146 photos) | **99.4%** |
| **Real field photos** (PlantDoc, 236 photos), user selects the crop (as in the app) | **80.1%** |
| Real field photos, correct disease in the app's top 3 suggestions, crop selected | **96.6%** |
| Real field photos, fully automatic (no crop given) | 68.6% |

**Final system:** ensemble of **EfficientNetV2-B0 + EfficientNetV2-S** (Notebooks 5–6), with test-time augmentation. The web app asks the user to choose the crop and says **"Uncertain"** when confidence is below 60%.

| Stage | Model | Lab accuracy | Real-photo accuracy (crop known) |
|---|---|---|---|
| Phase 2 | Basic CNN (from scratch) | 93.2% | – |
| Phase 2 | MobileNetV2 (transfer learning) | 96.8% | – |
| Phase 3 | MobileNetV2 + real-photo fine-tuning | 97.2%* | 75.0%* |
| Phase 3 | EfficientNetV2-B0 (lab + real photos) | 99.0%* | 78.0%* |
| **Final** | **Ensemble: EfficientNetV2-B0 + EfficientNetV2-S** | **99.4%*** | **80.1%*** |

\*with test-time augmentation. Full details for every stage are in the [Results](#-results) section below.

---

## ▶️ Run it (Google Colab, free GPU)

| Notebook | Phase | Open in Colab |
|---|---|---|
| 1. Dataset & preprocessing | Phase 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashixb-cyber/plant-disease-detection-cnn/blob/main/notebooks/01_dataset_and_preprocessing.ipynb) |
| 2. Training & evaluation | Phase 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashixb-cyber/plant-disease-detection-cnn/blob/main/notebooks/02_train_and_evaluate.ipynb) |
| 3. Web app & field test | Phase 3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashixb-cyber/plant-disease-detection-cnn/blob/main/notebooks/03_web_app_and_field_test.ipynb) |
| 4. Improving accuracy (lab + real photos) | Phase 3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashixb-cyber/plant-disease-detection-cnn/blob/main/notebooks/04_improve_accuracy.ipynb) |
| 5. Maximum accuracy (EfficientNetV2) | Phase 3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashixb-cyber/plant-disease-detection-cnn/blob/main/notebooks/05_maximum_accuracy.ipynb) |
| 6. Final model (ensemble + EfficientNetV2-S) | Phase 3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashixb-cyber/plant-disease-detection-cnn/blob/main/notebooks/06_final_model.ipynb) |

In each notebook: **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. Full step-by-step guide: [`docs/COLAB_GUIDE.md`](docs/COLAB_GUIDE.md).

---

## 📊 Dataset

| | |
|---|---|
| **Name** | PlantVillage (Hughes & Salathé, 2015) |
| **Images** | 54,305 colour photos of individual leaves, 256 × 256 px |
| **Classes** | 38 (healthy + diseases) across 14 crops: apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry, tomato |
| **Source** | [github.com/spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) (`raw/color`), the copy published by Mohanty et al. (2016) |
| **Split** | 70% train / 15% validation / 15% test, stratified, seed 42 |
| **Field test set** | PlantDoc (Singh et al., 2020): ~2,600 real-world photos from 28 matching classes ([github](https://github.com/pratikkayal/PlantDoc-Dataset)) |

<p align="center"><img src="results/figures/sample_images.png" width="640" alt="One example leaf from each of the 38 classes"></p>

<details>
<summary><b>Images per class</b> (the dataset is imbalanced: 152 to 5,507 photos per class)</summary>
<p align="center"><img src="results/figures/class_distribution.png" width="640" alt="Number of images per class"></p>
</details>

The notebooks download both datasets automatically. Nothing needs to be uploaded by hand. Full sources, citations, the class list and a download script are in [`data/`](data/README.md).

---

## 🧠 Method

```
Leaf image → Preprocessing → CNN → Feature extraction → Classification → Prediction + confidence
             (resize 224×224,      (conv layers learn       (softmax over
              normalise, augment)   edges→spots→patterns)    38 classes)
```

| | Model A: Basic CNN | Model B: MobileNetV2 |
|---|---|---|
| Approach | Built and trained from scratch | Transfer learning from ImageNet |
| Architecture | 5 × [Conv → BatchNorm → ReLU → MaxPool] (32→256 filters) → GAP → Dense 256 → Softmax 38 | MobileNetV2 base → GAP → Dropout → Softmax 38 |
| Training | Adam 1e-3, up to 25 epochs, early stopping | Stage 1: head only (Adam 1e-3) · Stage 2: fine-tune top 40 layers (Adam 1e-5) |
| Shared | Augmentation (flip, rotate, zoom, contrast), class weights for imbalance, dropout, ReduceLROnPlateau | |

### How the models improved (Phase 3)

| Notebook | Model | What changed | Why |
|---|---|---|---|
| 4 (Part A) | MobileNetV2 | Longer, deeper fine-tuning (top 100 layers) | Higher lab accuracy |
| 4 (Part B) | MobileNetV2 | Fine-tuned on **real field photos** (PlantDoc train) + lab photos | Fixes the lab-vs-field gap (domain shift) |
| 5 | **EfficientNetV2-B0** | Newer backbone, trained on lab + real photos together, all layers fine-tuned (cosine learning rate), stronger augmentation, mixed precision | Better accuracy on both |
| 6 | **EfficientNetV2-S** at 256×256 | Larger backbone at full image resolution | More detail, better on look-alike diseases |
| 6 | **Ensemble** | Averages EfficientNetV2-B0 + EfficientNetV2-S, combination chosen on **validation** photos only | Combines the strengths of both |

**Prediction:** test-time augmentation (average over the photo and its flipped copies). The app asks for the **crop**, then compares only that crop's diseases, and shows **"Uncertain"** with the two most likely diseases below 60% confidence.

**Evaluation:** accuracy, top-3 accuracy, precision, recall, F1 (macro and weighted), per-class report, normalised confusion matrix, most-confused pairs, lab vs field accuracy, and accuracy with the crop known.

---

## 📈 Results

Test set: 8,146 PlantVillage images never seen during training (full numbers in [`results/`](results/)).

| Model | Test accuracy | Top-3 accuracy | Macro precision | Macro recall | Macro F1 | Parameters | Training time (T4) |
|---|---|---|---|---|---|---|---|
| Basic CNN (scratch) | 93.24% | 99.55% | 92.49% | 92.70% | 92.03% | 1.06 M | 59 min |
| **MobileNetV2 (transfer)** | **96.80%** | **99.63%** | **96.32%** | **96.48%** | **96.32%** | 2.31 M | 23 min |

**Key findings**
- Transfer learning wins: **+3.6 points accuracy and +4.3 points macro F1**, in **less than half the training time**.
- MobileNetV2 scores **F1 ≥ 0.96 on 27 of 38 classes**, and 4 classes are perfect (1.00).
- The hardest classes are diseases with **similar-looking symptoms on the same crop**, exactly the challenge in our problem statement:

| Hardest classes (MobileNetV2) | F1 | Basic CNN F1 |
|---|---|---|
| Tomato – Early blight | 0.815 | 0.824 |
| Tomato – Target spot | 0.829 | 0.740 |
| Corn – Cercospora / Gray leaf spot | 0.871 | 0.725 |
| Tomato – Septoria leaf spot | 0.903 | 0.920 |
| Tomato – Late blight | 0.908 | 0.877 |

- Top-3 accuracy is above 99.5% for both models. When the top prediction is wrong, the correct disease is almost always among the next two guesses, so the app shows the top 3.

### Lab vs real-world field test (PlantDoc)
We tested both models, **without retraining**, on PlantDoc: real photos from fields and the internet with soil, hands, shadows and several leaves per photo.

| Model | Lab accuracy (PlantVillage) | Field accuracy (PlantDoc) | Field top-3 | Field macro F1 | Correct crop |
|---|---|---|---|---|---|
| Basic CNN | 93.24% | 7.29% | 22.65% | 6.03% | 24.67% |
| **MobileNetV2** | **96.80%** | **20.09%** | **39.45%** | **18.57%** | **46.16%** |

- Accuracy falls sharply on field photos (**domain shift**). The models partly learned the *lab photo style* (one leaf, plain grey background, even lighting), not only the disease. Mohanty et al. (2016) reported the same effect.
- Transfer learning **generalises far better**: MobileNetV2 is **2.8× more accurate** than the scratch CNN on field photos (20.1% vs 7.3%), because its ImageNet features were learned from varied, real-world images.
- Both are well above random guessing (1 in 38 = 2.6%). MobileNetV2 identifies the crop correctly 46% of the time and has the right disease in its top 3 for 39% of photos.
- **Conclusion:** the system is a strong lab-validated prototype. Real farm deployment needs field images in training.

### Improving accuracy (Notebook 4)
| Part | Goal | Method |
|---|---|---|
| **A** | Higher lab accuracy | Longer, deeper fine-tuning of MobileNetV2 on the full PlantVillage training set (top 100 layers unfrozen, learning rate 1e-5, early stopping) |
| **B** | Higher real-photo accuracy | Fine-tune the Part A model on a mix of **PlantDoc training photos** (real field/internet images) and **150 PlantVillage photos per class** (so lab knowledge is kept) |

Both are re-tested on the PlantVillage test set and the **separate PlantDoc test folder**, which is never used for training.

**Results** (field = 236 real photos in PlantDoc's test folder, never used for training):

| Model | Lab accuracy | Lab macro F1 | Field accuracy | Field top-3 | Field macro F1 | Correct crop | Field (tomato only) |
|---|---|---|---|---|---|---|---|
| MobileNetV2 (original, Notebook 2) | 96.80% | 96.32% | 28.39% | 52.97% | 25.79% | 58.90% | 27.54% |
| **Part A**: + longer fine-tuning | **97.57%** | **97.23%** | 29.66% | 52.54% | 28.83% | 59.75% | 27.54% |
| **Part B**: + field fine-tuning | 96.75% | 96.29% | **55.08%** | **83.47%** | **54.07%** | **75.85%** | **34.78%** |

- **Part A** raised lab accuracy from 96.80% to **97.57%** (+0.77 points) and lab macro F1 to 97.23%.
- **Part B** nearly **doubled real-photo accuracy**, from 28.39% to **55.08%**, while lab accuracy stayed at 96.75%. The correct disease is now in the top 3 for **83%** of real photos, and the crop is identified correctly 76% of the time.
- Tomato remains the hardest crop on real photos (34.78%), because its 10 classes include several look-alike diseases.
- Part B was the app's default model until Notebook 5 (below) produced a better one.

_Note: the earlier 20.1% field figure used all ~2,600 PlantDoc photos (train + test folders). Here only the 236 test-folder photos are used, because Part B trains on the train folder, so the original model scores 28.39% on this set._

### Maximum accuracy (Notebook 5)
A stronger backbone, **EfficientNetV2-B0**, is trained on **all lab photos plus real field photos together**, with full fine-tuning (cosine learning-rate schedule), stronger augmentation, mixed precision and test-time augmentation. It is evaluated in three modes: **direct** (any of 38 classes), **crop-first** (most likely crop, then disease) and **crop known** (the user selects the plant, as in the app).

**Results** (lab = 8,146 PlantVillage test photos; field = 236 real PlantDoc test photos; both never used in training; test-time augmentation applied to both models):

| Model | Lab – direct | Lab – crop known | Field – direct | Field – crop-first | Field – crop known | Field top-3 |
|---|---|---|---|---|---|---|
| MobileNetV2 + field fine-tuning (Notebook 4) | 97.2% | 97.5% | 58.5% | 58.1% | 75.0% | 84.7% |
| **EfficientNetV2-B0 (Notebook 5)** | **99.0%** | **99.1%** | **60.6%** | **62.3%** | **78.0%** | **85.6%** |

- **Lab accuracy reached 99.0%**, in line with published results on PlantVillage.
- On real photos, the best automatic mode is **crop-first (62.3%)**, which an earlier version of the app used as its Auto mode. When the user selects the plant, real-photo accuracy is **78.0%**, and the correct disease is in the top 3 for **85.6%** of real photos.
- Real-photo accuracy stays well below lab accuracy because only ~2,000 real training photos are publicly available (PlantDoc), many with several leaves, hands or watermarks. The PlantDoc authors also reported about 70%. More real field photos are the key to further gains.
- The Notebook 4 numbers here are slightly higher than in the table above because test-time augmentation is applied to both models in this comparison.

### Final model (Notebook 6)
- **Ensemble:** averages the predictions of several trained models. The combination is chosen on **validation photos only**, so test numbers stay fair.
- **EfficientNetV2-S at 256×256:** a larger backbone at the full PlantVillage resolution, trained on lab + real photos (resumable training, saved every epoch).
- **Extra honest metrics:** top-3 accuracy with the crop known, and an optional test on **your own photos** taken with the app's photo guidelines (one leaf filling the frame, plain background, daylight).

**Final results**: ensemble of **EfficientNetV2-B0 (Notebook 5) + EfficientNetV2-S (Notebook 6)**, chosen on validation photos; tested on 8,146 lab photos and 236 real photos never used in training:

| Test | Accuracy |
|---|---|
| **Lab photos** (PlantVillage), direct | **99.4%** |
| Lab photos, crop-first (crop detected automatically) | 99.4% |
| **Real photos** (PlantDoc), direct | **68.6%** |
| Real photos, crop-first (crop detected automatically) | 67.8% |
| **Real photos, crop known (user selects the plant, as the app requires)** | **80.1%** |
| Real photos, correct disease in top 3 | 89.8% |
| **Real photos, correct disease in top 3, crop known** | **96.6%** |

- **Lab accuracy 99.4%**, matching the best published results on PlantVillage.
- On real field photos, top-1 accuracy rose from **28.4%** (original MobileNetV2) to **68.6%**, and to **80.1%** when the user selects the plant, above the ~70% reported by the PlantDoc authors.
- When the user selects the plant, the correct disease is among the app's 3 suggestions for **96.6%** of real photos.
- **The app requires the user to choose the crop**, so its expected real-photo accuracy is the crop-known figure (**80.1%** top-1, **96.6%** top-3). When confidence is below 60%, the app shows **"Uncertain"** with the two most likely diseases instead of a single answer.

**All models, same test photos** (with test-time augmentation; from [`results/final_results.csv`](results/final_results.csv). Numbers can differ by a point from earlier tables because Notebook 6 resizes photos from 256 px):

| Model | Lab | Real photos | Real, crop known | Real, top-3 | Real, top-3, crop known |
|---|---|---|---|---|---|
| MobileNetV2 + longer fine-tuning (Nb 4A) | 98.0% | 29.7% | 52.1% | 51.7% | 85.2% |
| MobileNetV2 + real-photo fine-tuning (Nb 4B) | 97.2% | 58.5% | 75.0% | 84.7% | 93.6% |
| EfficientNetV2-B0 (Nb 5) | 99.0% | 62.3% | 78.0% | 86.4% | 97.0% |
| EfficientNetV2-S (Nb 6) | 99.3% | 68.6% | 78.8% | 90.7% | 95.8% |
| **Final ensemble (B0 + S)** | **99.4%** | **68.6%** | **80.1%** | **89.8%** | **96.6%** |

### 📊 Charts

| Final system | How each stage improved |
|---|---|
| <img src="results/figures/final_results.png" width="420" alt="Final system accuracy"> | <img src="results/figures/improvement_before_after.png" width="420" alt="MobileNetV2 before and after real-photo fine-tuning"> |

<p align="center"><img src="results/figures/maximum_accuracy_comparison.png" width="720" alt="EfficientNetV2-B0 vs MobileNetV2 with real-photo fine-tuning"></p>

<details>
<summary><b>Confusion matrices</b> (Phase 2: Basic CNN and MobileNetV2) and <b>training curves</b> (EfficientNetV2-B0)</summary>

<p align="center"><img src="results/figures/basic_cnn_confusion_matrix.png" width="640" alt="Basic CNN confusion matrix"></p>
<p align="center"><img src="results/figures/mobilenetv2_confusion_matrix.png" width="640" alt="MobileNetV2 confusion matrix"></p>
<p align="center"><img src="results/figures/effnetv2_b0_training_curves.png" width="720" alt="EfficientNetV2-B0 training curves"></p>

Most mistakes sit just off the diagonal between look-alike diseases of the same crop (e.g. corn gray leaf spot vs northern leaf blight; tomato early blight, target spot and spider mites).
</details>

---

## 📁 Repository structure

```
├── notebooks/
│   ├── 01_dataset_and_preprocessing.ipynb   # Phase 1: download, explore, split, preprocess
│   ├── 02_train_and_evaluate.ipynb          # Phase 2: CNN + MobileNetV2, metrics, comparison
│   ├── 03_web_app_and_field_test.ipynb      # Phase 3: Gradio app + PlantDoc real-world test
│   ├── 04_improve_accuracy.ipynb            # Phase 3: improve lab + real-photo accuracy
│   ├── 05_maximum_accuracy.ipynb            # Phase 3: EfficientNetV2 trained on lab + real photos
│   └── 06_final_model.ipynb                 # Phase 3: final ensemble + EfficientNetV2-S + own-photo test
├── app/
│   ├── app.py                               # run the web app on your own laptop
│   └── examples/                            # sample leaf images for the app
├── docs/
│   ├── COLAB_GUIDE.md                       # click-by-click instructions
│   └── PROJECT_EXPLAINED.md                 # the whole project in simple language
├── data/
│   ├── README.md                            # dataset sources, citations, class list
│   └── download_data.py                     # download the datasets into this folder
├── models/      # trained .keras files go here (download from Drive; not stored in git)
├── results/     # metrics CSVs and figures/ (charts shown in this README)
└── requirements.txt
```

## 💻 Run the app locally (optional)

```bash
pip install -r requirements.txt
# copy effnetv2s_best.keras (or effnetv2_best.keras) and class_names.json from
# Google Drive (MyDrive/plant-disease-project/models/) into models/
python app/app.py            # opens http://127.0.0.1:7860 (uses the best model it finds)
```
The laptop app runs one model; the Colab app (Notebook 3) also offers the full ensemble.

## 🔭 Future work
1. **Collect real field photos** from local farms (especially tomato and potato), the biggest remaining lever for real-world accuracy.
2. **Detect and crop the leaf first** (object detection / segmentation), so hands, soil and other leaves don't confuse the classifier.
3. **Out-of-distribution detection**: recognise photos of plants or diseases outside the 38 classes instead of forcing one of them.
4. **Mobile app**: convert the model to TensorFlow Lite so it works offline in the field.
5. Test on a larger set of real photos taken following the app's photo guidelines (Notebook 6, Part 4).

## ⚠️ Limitations
- Real field photos remain harder than lab photos: **99.4%** on lab photos vs **80.1%** on real photos with the crop selected (68.6% fully automatic). Only ~2,000 real training photos are publicly available.
- Some diseases look very similar (e.g. tomato early blight, Septoria leaf spot, target spot and bacterial spot); the model can confuse them, which is why the app shows its top 3 and an "Uncertain" message.
- The real-photo test set (PlantDoc test folder) is small (236 photos), so those percentages have a margin of error of several points.
- The model only knows the 38 classes it was trained on; any other plant or disease is forced into one of them.
- It is a decision-support prototype, not a replacement for an agricultural expert.

## 📚 References
1. Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv:1511.08060*.
2. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. *Frontiers in Plant Science*, 7, 1419.
3. Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). PlantDoc: A Dataset for Visual Plant Disease Detection. *CoDS-COMAD 2020*.
4. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR*.
5. Ferentinos, K. P. (2018). Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in Agriculture*, 145, 311–318.
6. Too, E. C., et al. (2019). A comparative study of fine-tuning deep learning models for plant disease identification. *Computers and Electronics in Agriculture*, 161, 272–279.
7. Tan, M., & Le, Q. V. (2021). EfficientNetV2: Smaller Models and Faster Training. *ICML*.
