# Interview prep: HelioScan (solar panel fault detection)

Say these in your own words. The numbers are the real results from training, and they're also on the app's **Model** page. If you train again, update them here.

**The 20-second version:** "It's a web app where you upload photos of solar panels. A CNN tells you if the panel is clean or has bird droppings, dust, snow, physical damage or electrical damage. It shows how confident it is, highlights what it looked at, and sorts the panels by how urgent they are."

---

### 1. Explain the architecture.

There are four parts:

```
Browser (upload photo) -> FastAPI backend -> PyTorch CNN -> SQLite database
        ^                                                        |
        +------------ label, confidence, heatmap, priority <-----+
```

1. The browser sends the photo to the backend.
2. The backend resizes and normalises it and runs the CNN.
3. The CNN returns a score for each of the six conditions and a heatmap.
4. The backend adds a priority and a loss estimate, saves it, and the browser shows it.

Training is separate code. It produces a model file, and the app only loads that file.

### 2. What tech did you use, and why?

| Part | Used | Why |
|---|---|---|
| Frontend | HTML, CSS, JavaScript | Only four pages, so no framework or build step was needed |
| Backend | FastAPI (Python) | Same language as the model, and handles file uploads well |
| Model | PyTorch, timm | Easy access to pretrained CNNs |
| Database | SQLite | One local file, no server to set up |
| Online version | ONNX Runtime Web, GitHub Pages | Free, and photos stay on the user's device |

### 3. What is the CNN architecture?

I used **ResNet-18**, a small CNN with 18 layers, already trained on ImageNet. I replaced its last part with my own:

`photo (224x224) -> ResNet-18 -> normalisation -> dropout -> 1x1 convolution -> average -> 6 scores`

ResNet uses skip connections: each block adds its input back to its output, which makes deeper networks easier to train. I picked the smallest ResNet because it's quick on a normal laptop without a graphics card.

### 4. Why transfer learning instead of training from scratch?

The dataset has under a thousand photos, which is small for a CNN. A pretrained model already knows edges, textures and shapes, so it only has to learn what panel faults look like.

### 5. Tell me about the dataset.

It's a public Kaggle dataset of solar panel photos in six classes: bird droppings, clean, dusty, electrical damage, physical damage and snow. The photos were collected from the internet, so there are repeated photos and the classes are uneven. It started with 885 photos, and I had 790 after cleaning.

### 6. How did you clean and split the data?

1. Remove exact copies. There were 87.
2. Remove photos that appear under two different labels. There were 8.
3. Find near-copies using an image hash (67 of them), and keep each group together.
4. Split about 70/15/15, balanced by class: 553 training, 120 validation, 117 test.

Step 3 matters most. If a copy of a training photo is in the test set, the model has already seen the answer and the accuracy looks better than it is. That's called data leakage.

### 7. How did you train it?

- **Augmentation:** random crops, flips, small rotations, and brightness and contrast changes
- **Loss:** cross-entropy with class weights, so small classes aren't ignored, and light label smoothing
- **Optimiser:** AdamW, with a warm-up and then a falling learning rate
- **Fine-tuning:** a low learning rate for the pretrained part and a higher one for my new layers
- **Length:** 25 epochs, about 6 minutes on an Apple M4, keeping the epoch with the best validation score

I don't change colour hue, because brown burn marks and white snow are important clues.

### 8. How did you measure it, and what accuracy did you get?

On test photos that weren't used for training or for choosing the model. There were 117 of them.

| Measure | Result |
|---|---|
| Faulty panels flagged as faulty | **95.5%** (85 of 89) |
| Faulty-panel alarms that were right | **94.4%** (85 of 90) |
| Exact condition right, out of six | **79.5%** (93 of 117) |
| Macro-F1 over six conditions | **0.78** |

So it's very good at telling that something is wrong, and less good at saying exactly what. The test set is small, so the 95% confidence interval for the 79.5% is wide: about 72% to 87%.

I use macro-F1 as well because the classes are uneven. Accuracy can look good even if the model is bad at a small class, and macro-F1 counts every class equally. I also look at the confusion matrix to see which classes get mixed up. The most common mix-up is a clean panel being called dusty (5 of 28). Snow is the easiest (F1 0.91) and physical damage the hardest (F1 0.59), with only 63 photos in the whole dataset.

### 9. What challenges did you face?

- **Repeated photos.** About 1 in 10 photos was an exact copy of another. A random split can leak copies into the test set, so I group near-copies before splitting.
- **Small, uneven dataset.** I used transfer learning, augmentation and class weights.
- **First training run stalled** at about 0.78 validation macro-F1. I raised the learning rate for the pretrained layers and trained a little longer, and it reached 0.87.
- **A bigger model was too slow.** I tried ConvNeXt-Tiny, but each epoch took about 2 minutes instead of 15 seconds, so I stayed with ResNet-18.
- **Overconfident model.** Neural networks often say 99% when they're wrong. I calibrated the confidence and send unsure photos to a person.
- **Training and app must match.** If the app prepares a photo differently from training, accuracy drops silently. Both use the same resize and normalisation steps.

### 10. What does the heatmap show, and how does it work?

It shows which areas pushed the model towards its answer. It's a class activation map. My last layer makes one small map per class, and the class score is the average of that map, so the heatmap comes directly from the decision. It doesn't outline the damage exactly.

### 11. What happens when the model isn't sure?

Two things:

1. **Calibration.** Temperature scaling adjusts the confidence, aiming for 90% to mean right about 9 times in 10. Honestly, it didn't help here: the average gap between confidence and accuracy went from 6% to 10% on the test photos. My validation set is only 120 photos and I'd already used it to pick the best epoch, so it was too optimistic. I'd fix that with more data or a separate calibration set.
2. **A threshold.** Photos below it are marked "Double-check", and a person can confirm or correct the label. The threshold is chosen on validation data, aiming for 95% accuracy on the photos it accepts. On the test photos it accepted 85% of them and was right on 86% of those, so it fell short of the target for the same reason.

### 12. How does the backend work?

It's a REST API. The main endpoint is `POST /api/inspect`, which takes up to 50 photos. Others list, correct and delete inspections, return the totals, and export a CSV. It limits file size, rejects files that aren't images, and one bad file doesn't fail the rest of the batch.

### 13. How is it deployed?

There are two versions with the same frontend:

- **Laptop version:** FastAPI runs the PyTorch model and saves results in SQLite.
- **Online version:** a static site on GitHub Pages. I converted the model to ONNX, and it runs inside the visitor's browser with ONNX Runtime Web (WebAssembly). Results are saved in the browser's own storage.

I did this because hosting a Python server costs money, and this way photos never leave the user's device. I also stored the weights as 16-bit numbers, which cut the model from 46 MB to 22 MB.

The tricky part was getting the same answers in both. Browsers resize photos differently from Python, so I rewrote Python's resize method in JavaScript. On 52 test images, both versions gave the same label every time, with confidence within 0.2%.

### 14. How is the estimated loss calculated?

`panel watts x sun hours x 30 days x assumed loss % x electricity price`

The loss percentage is an assumed range per fault, for example 5 to 25% for dust. It's a planning estimate, not a measurement, and the app says so.

### 15. What are the limitations?

- It always picks one of six conditions, so a photo that isn't a panel still gets an answer.
- It gives one label per photo, even if a panel has two problems.
- It can't detect hotspots, which need a thermal camera.
- The dataset is small, so it may do worse on very different panels or cameras.
- Blurry photos hurt it: accuracy dropped to 61% on artificially blurred test photos.

### 16. What would you improve next?

1. Reject photos that aren't solar panels.
2. Mark the exact location of each fault with object detection.
3. Collect more photos, especially of physical and electrical damage.
4. Retrain using the labels people correct in the app.

---

## If they ask about the numbers

- **95.5%:** 85 of the 89 faulty panels in the test set were flagged as faulty.
- **94.4% precision:** of the 90 panels it flagged, 85 really had a fault.
- **"What about the exact fault type?"** Say **79.5%** across six conditions. Be upfront about this one, because 95.5% only means it spotted that *something* was wrong. The Model page shows both numbers, so an interviewer may notice.
- **95 photos removed:** 87 exact copies and 8 with contradictory labels.
- **Zero server cost:** the model runs on the visitor's device, so there's no server to pay for.

## Quick facts

- **Six classes:** bird droppings, clean, dusty, electrical damage, physical damage, snow
- **Model:** ResNet-18, 11.2 million parameters, 46 MB file
- **Speed:** about 30 ms per photo on a laptop CPU (Apple M4)
- **Input size:** 224 x 224
- **Priority:** electrical = critical, physical = high, droppings and snow = medium, dust = low
- **First version:** a VGG16 notebook with 84.1% validation accuracy. That isn't comparable with 79.5%, because it used a random split that wasn't checked for copies, and it was measured on the photos used to stop training

## Before the interview

- [ ] Upload a few photos so you can demo it
- [ ] Read `ml/models.py` and `ml/train.py` once, since most follow-up questions come from there
