# Speaker Guide & Talking Points (12 min + 3 min Q&A)

## Slide 1 — Cover (~15 sec)
- **Say:** "Good [morning/afternoon]. Today our team—Lucas, Arturo, and Omar—will present our integrative project on **Image and Synthetic Text Classification on Fashion-MNIST**. We will walk through our CNN, RNN, and multimodal architectures, run a live inference demo, analyze misclassifications with confusion matrices and Grad-CAM, and wrap up with our key engineering takeaways."

---

## Section 1: Architecture Walkthrough (3 min total — Slides 2 to 5)

### Slide 2 — Data Partitions & Synthetic Text Pipeline (~45 sec)
- **What to know:**
  - Fashion-MNIST has 60,000 train and 10,000 test grayscale images (28×28, normalized by `/255`) across 10 classes (0–9: T-shirt/top through Ankle boot).
  - Why two separate protocols? When we matched pixel arrays between the Kaggle CSV test set and Keras train set, we found **7,918 overlapping rows**. To avoid data leakage, Lucas and Arturo are reported under the **Keras protocol**, while Omar and the team benchmark/RNNs are reported under the **Kaggle CSV protocol**.
  - For text, our generator builds Spanish descriptions using a class-specific shape + detail phrase (without naming the class) plus image brightness (mean of pixels >10, thresholds at 85 and 160). Using separate templates and seeds (42, 43, 44) per split gave **zero exact normalized string overlaps** across train (707 unique), validation (461), and test (460).
- **Say:** "We kept the Keras and Kaggle CSV protocols strictly separated after finding 7,918 overlapping images between them. For the text modality, we generated Spanish descriptions from garment attributes and pixel brightness using isolated templates per split, resulting in zero exact string overlap and a 112-word vocabulary padded to 48 tokens."

### Slide 3 — Convolutional Architectures (~45 sec)
- **What to know:**
  - **Lucas CNN (17,834 params):** 2 Conv2D(32, 3×3) + BatchNorm + GELU + MaxPool + Dropout(0.25) → Dense(10). Compared against an adapted LeNet (61,706 params, 5×5, AvgPool, Sigmoid).
  - **Arturo CNN (148,074 params):** 5 bias-free Conv2D layers (32, 32, 64, 64, 128) + GroupNorm(8) + Swish + SpatialDropout(0.10/0.15) + Global Average Pooling → Dense(64) → 10 logits. Compared against Compact AlexNet (154,506 params, stride-2 downsampling in conv1, ReLU, Dropout 0.50).
  - **Omar CNN (5,583,338 params):** 2 Conv2D(32, 3×3, ReLU) with stride-1 MaxPool (keeps 26×26×32 = 21,632 flattened features), which makes the Dense(256, 128) head hold over 99% of the parameters.
  - **Shared Kaggle Benchmark:** Group LeNet (61.7k, Tanh), Custom Benchmark CNN (1.64M, 1 conv + stride-2 pool), and **Compact VGG (469.1k)** with paired 3×3 conv blocks, BatchNorm, MaxPool, and Dropout (0.25 / 0.40).
- **Say:** "Each team member designed a distinct CNN against an established baseline. Lucas built a lightweight 17.8k-parameter GELU CNN; Arturo built a 5-conv GroupNorm + Swish network with Global Average Pooling; and Omar built a stride-1 pooling CNN. In our shared Kaggle benchmark, we compared LeNet, a Custom CNN, and a Compact VGG."

### Slide 4 — RNN Text Classifiers & Multimodal Fusion (~45 sec)
- **What to know:**
  - All recurrent models map 48 word IDs into a 16-dimensional embedding with zero-masking.
  - **Mean-embedding baseline (2,666 params):** Non-recurrent reference using Global Average Pooling over tokens.
  - **GRU (9,354 params):** 32-unit GRU (input dropout 0.20) → Dense(64, ReLU) + Dropout(0.30) → Softmax.
  - **Stacked LSTM (38,954 params):** 3 LSTM layers (64 → 32 → 16, dropout 0.20) → Dense(32) → Softmax.
  - **Paired MLP–LSTM (253,898 params):** Flattened 784-pixel image goes through an MLP (256 → 128) while the 48-token text goes through an Embedding(16) + LSTM(32). Both branches come from the exact same CSV row and concatenate (160 units) before Dense(64) + Dropout(0.30) → Softmax.
- **Say:** "For text, we tested a non-recurrent mean-embedding baseline, a 32-unit GRU, and a 3-layer stacked LSTM. To test multimodal integration, our Paired MLP–LSTM encodes the 784-pixel image with an MLP and the 48-token description with an LSTM, fusing them via late concatenation."

### Slide 5 — Training Setup & Hyperparameters (~45 sec)
- **What to know:**
  - Loss: Sparse Categorical Cross-Entropy across all models; Learning rate: `1e-3` everywhere.
  - Optimizers: `AdamW` (weight decay `1e-4`) for Arturo; `Adam` for Lucas and shared runs.
  - Early Stopping (`val_loss`, patience 10, min_delta `0.001`, restore best weights) was used in Omar's CNN, the shared image benchmark, and GRU/LSTM.
- **Say:** "All models trained with Sparse Categorical Cross-Entropy and a 10⁻³ learning rate—using AdamW for Arturo and Adam for the rest—with Early Stopping restoring the best validation weights in the shared benchmarks."

---

## Section 2: Live Code & Inference Demo (4 min — Slide 6)

### Slide 6 — DEMO
- **What to do:** Switch to your local notebook/terminal and run a live Fashion-MNIST test sample through:
  1. The CNN image classifier (showing the predicted garment class & confidence).
  2. The RNN text classifier on its corresponding synthetic description (showing predicted class & confidence).
  3. Briefly highlight if both agree or if one catches an upper-body ambiguity.

---

## Section 3: Error & Feature Analysis (3 min total — Slides 7 to 9)

### Slide 7 — Quantitative Results (~1 min)
- **What to know:**
  - **Keras Protocol:** Lucas CNN hit **89.52%** (vs. LeNet 85.54%, +3.98 pp). Arturo CNN hit **90.39%** and 90.46% macro F1 (vs. AlexNet 89.96%), though full-resolution early convs took 444.2 s vs. 48.7 s.
  - **Kaggle CSV Protocol:** **Compact VGG** achieved the highest overall accuracy at **93.88%** (lowest val loss 0.1852 at epoch 13), beating Omar CNN (**92.08%**), Custom CNN (**91.38%**), Paired MLP–LSTM (**90.57%**), LeNet (**89.27%**), and text-only GRU (**51.55%**).
- **Say:** "Quantitatively, Compact VGG led the shared benchmark at 93.88% test accuracy—outperforming Omar's 5.58M-parameter CNN with less than a tenth of the parameters. On the Keras split, Arturo's CNN reached 90.39% and Lucas's CNN reached 89.52%, both beating their baselines."

### Slide 8 — Confusion Matrices (~1 min)
- **What to know:**
  - Lower-body and footwear/accessories (Trouser, Sandal, Sneaker, Bag, Ankle boot) are classified very accurately (>93–98%).
  - Errors concentrate heavily in **upper-body garments** (*T-shirt/top*, *Pullover*, *Coat*, *Shirt*).
  - **Arturo CNN:** 13.4% of *T-shirt/top* misclassified as *Shirt* (vs. 8.4% reverse); *Pullover* confused with *Shirt* (9.2%) and *Coat* (8.6%).
  - **Lucas & Omar CNNs:** Show the reverse dominant error—*Shirt* is most often misclassified as *T-shirt/top* (15.8% in both). Lucas's *Shirt* accuracy drops to 66.6%.
- **Say:** "Across all CNNs, non-upper-body classes exceed 93% accuracy, while errors cluster among T-shirt/top, Pullover, Coat, and Shirt. Interestingly, Arturo's CNN most often confuses T-shirt/top for Shirt (13.4%), whereas Lucas and Omar show the reverse pattern, misclassifying 15.8% of Shirts as T-shirt/top."

### Slide 9 — Grad-CAM Heatmaps (~1 min)
- **What to know:**
  - Grad-CAM computes spatially averaged gradients of the target score on the final convolutional feature maps.
  - In Arturo's test image #19 (correct *T-shirt/top*), both sleeves activate strongly. In error #141 (*T-shirt/top* predicted as *Shirt*), peak activation shifts to the right cuff.
  - In Lucas and Omar's Grad-CAMs, activations cluster around sleeves, shoulders, and outer silhouettes—features that look nearly identical at 28×28 grayscale resolution.
- **Say:** "Grad-CAM explains *why* these errors happen: in 28×28 grayscale images, models rely heavily on sleeves, cuffs, and outer silhouettes. When sleeve boundaries overlap—as seen in Arturo's sample #141 where activation peaks near the right cuff—the CNNs confuse T-shirts, Shirts, and Pullovers."

---

## Section 4: Comparative Takeaways (2 min total — Slides 10 to 11)

### Slide 10 — Training Dynamics, RNNs & Synthetic Text Limits (~1 min)
- **What to know:**
  - **Omar CNN** overfits after epoch 7 (val loss rises from 0.2346 to 0.3308).
  - **Text-only GRU** reaches 99.92% training accuracy but drops to 67.91% validation and **51.55% test** (best val loss at epoch 1), showing sensitivity to split-specific phrasing templates.
  - **Paired MLP–LSTM** reaches **90.57%** (+39.02 pp over GRU, -3.31 pp below Compact VGG), but shows late validation instability after epoch 16 (val loss spikes from 0.000813 to 0.7800).
  - **Crucial limitation:** Because synthetic descriptions are generated from the true class (mean-embedding hits 100% validation accuracy), they cannot prove that real-world text would resolve visual ambiguities.
- **Say:** "Looking at training dynamics, Omar's CNN overfits after epoch 7, and the GRU shows a massive generalization gap—99.9% train vs. 51.55% test—due to template shifts between splits. While the Paired MLP–LSTM reaches 90.57%, our synthetic descriptions come from the true class label, so label-independent text is needed to prove real multimodal gains."

### Slide 11 — Key Engineering Takeaways (~1 min)
- **What to know:**
  - **Complexity vs. Accuracy:** Compact VGG (469k params, 93.88%) beats Omar's CNN (5.58M params, 92.08%) with **11.9× fewer parameters**—showing that stacked 3×3 convs + pooling beat giant dense layers.
  - **Generalization:** Normalization (BN/GroupNorm), Dropout, Global Average Pooling, and Early Stopping are essential to control variance.
  - **CNN vs. RNN & Future Work:** CNNs capture spatial cues robustly; RNNs are sensitive to vocabulary/template shifts. Next step: replace the multimodal MLP image branch with a CNN encoder and evaluate on real, human-written garment descriptions.
- **Say:** "To conclude: first, architectural efficiency matters—Compact VGG beat a 5.58M-parameter model with 11.9 times fewer parameters. Second, normalization and Early Stopping are critical to prevent overfitting. Finally, CNNs dominate spatial classification, and future multimodal work should pair a convolutional image encoder with real, label-independent descriptions. Thank you—we are now open for questions."

---

## Quick Q&A Cheat Sheet (3 min)
- **Q: Why did Compact VGG perform best?**
  - *A:* Paired 3×3 convolutions with BatchNorm and progressive 2×2 max pooling extract hierarchical spatial features while keeping the flattened vector small (3,136 vs. 21,632 in Omar's CNN), avoiding a parameter-heavy dense head that overfits.
- **Q: Why did the text-only GRU get 51.55% on test when mean-embedding got 100% on validation?**
  - *A:* Each split used different sentence templates (seeds 42, 43, 44). The GRU overfit to training word order/templates (99.92% train accuracy, best val loss at epoch 1), whereas test introduced unseen template structures.
- **Q: Why didn't Paired MLP–LSTM beat Compact VGG?**
  - *A:* Its image branch is a flat 784-pixel MLP (no convolutions/spatial invariance), and it trained for 20 epochs without Early Stopping, causing validation loss instability after epoch 16.
