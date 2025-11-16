# machine learning for sound and music

coursework from the machine learning course at upf's smc program. this repository tracks my exploration of ml and deep learning techniques applied to audio, from traditional algorithms to state-of-the-art transformers.

[course website](https://www.upf.edu/web/smc/machine-learning)

## what's in this repository

### week 1: introduction to ml
started with the basics: linear regression, gradient descent, cost functions. implemented everything from scratch in numpy to really understand what's happening under the hood.

key insight: gradient descent is just "rolling downhill" - you compute the slope, take a step in the opposite direction, repeat. learning rate α controls step size. too big and you bounce around, too small and you crawl.

### week 2: traditional machine learning
explored classical ml algorithms: logistic regression, svm, decision trees, knn, random forests. 

compared all algorithms on audio classification task:
- knn: F1=0.494 (simple but slow at test time)
- random forest: F1=0.612 (better but still handcrafted features)
- xgboost with sample weighting: F1=0.668 (best traditional approach)

realized that feature engineering is 80% of the work with traditional ml. computed mfccs, spectral features, zero-crossing rate, etc. the model is only as good as the features you give it.

### week 3: artificial neural networks
moved from linear models to neural networks. implemented backpropagation from scratch to understand how gradients flow through layers.

built simple mlp for mnist-style audio classification. learned that:
- relu works better than sigmoid (no vanishing gradients)
- batch normalization speeds up training significantly
- dropout prevents overfitting

first time seeing deep learning actually work. mind-blowing that stacking simple operations (matrix multiply + nonlinearity) can approximate any function.

### week 4: cnns for audio
discovered that cnns work on spectrograms just like they work on images. convolutional filters learn local patterns in time-frequency space.

implemented genre classification on gtzan dataset. experimented with different architectures:
- shallow cnn: 3 conv layers, 65% accuracy
- deeper with residual connections: 78% accuracy
- added data augmentation (time/freq masking): 82% accuracy

key realization: spectrograms are images, and all the computer vision tricks apply - batch norm, residual connections, data augmentation.

### week 5: supervised learning with spectrograms
deep dive into audio representations. compared raw waveforms vs spectrograms vs mel-spectrograms vs cqt.

worked on music tagging with magnatagatune dataset (25k tracks, 188 tags). multi-label classification is harder than multi-class - each track can have multiple tags.

achieved mAP=0.35 using simple cnn on mel-spectrograms. learned that:
- mel-scale matches human perception better than linear
- log-magnitude helps (humans perceive loudness logarithmically)
- pre-computing and caching spectrograms saves tons of time

### week 6: self-supervised learning
explored contrastive learning for audio. the idea: learn representations by making similar sounds close in embedding space, dissimilar sounds far apart.

implemented simclr-style approach on magnatagatune:
- augmentations: time/freq masking, mixup, pitch shift
- nt-xent contrastive loss
- trained resnet to learn embeddings

results: pretrained model achieved 0.42 mAP on downstream tasks vs 0.35 training from scratch. self-supervised pretraining helps, especially with limited labeled data.

### week 7: metric learning for audio retrieval
learned triplet loss and its variants. the goal: learn embedding space where distance reflects perceptual similarity.

implemented music similarity system:
- trained on triplet loss (anchor, positive, negative)
- used hard negative mining (most confusing examples)
- evaluated on cover song detection task

achieved mean reciprocal rank of 0.68 on covers80 dataset. system works but struggles with extreme key changes and tempo variations.

### week 8: transformers for audio
moved from cnns to attention-based architectures. transformers let the model learn which parts of the input to focus on.

implemented audio spectrogram transformer (ast):
- split spectrogram into patches (like vit for images)
- learned positional embeddings
- stacked transformer encoder blocks

ast matched cnn performance but with more parameters and longer training time. trade-off: transformers are more expressive but need more data.

### week 9: embeddings and transfer learning
explored pretrained models: panns, vggish, openl3, musicnn. these are models trained on huge datasets (audioset, magnatagatune) that you can use as feature extractors.

compared strategies:
- frozen features: use pretrained model as-is
- fine-tuning: update all weights on target task
- linear probe: freeze backbone, train only classifier

found that fine-tuning works best when you have >1k labeled examples, otherwise linear probe or frozen features are safer (less overfitting).

### week 10: text-audio models and music captioning
explored multimodal learning: models that understand both audio and text. 

worked with clap (contrastive language-audio pretraining):
- learned joint embedding space for audio and text
- zero-shot classification using text descriptions
- text-to-audio search

implemented music captioning system that generates natural language descriptions of songs. fine-tuned clap on music captions dataset. results are interesting but often generic ("upbeat pop song with male vocals").

key insight: multimodal models let you do things that weren't possible before - searching music with text queries, generating descriptions, zero-shot classification.

## tools used

- pytorch - deep learning framework
- librosa - audio processing
- torchaudio - pytorch audio i/o
- scikit-learn - traditional ml
- wandb - experiment tracking
- jupyter notebooks - experiments

## installation
```bash
python -m venv .venv
source .venv/bin/activate

pip install torch torchvision torchaudio
pip install librosa soundfile scikit-learn
pip install wandb matplotlib seaborn jupyter
```

## datasets worked with

- magnatagatune: 25k tracks, 188 tags (music tagging)
- gtzan: 1k tracks, 10 genres (genre classification)
- fsd50k: 50k clips, 200 classes (sound event detection)
- nsynth: 300k notes, 1k instruments (instrument recognition)
- covers80: cover song detection
- medleydb: music captioning

## key learnings

**on features vs end-to-end:** traditional ml needs carefully designed features. deep learning learns features automatically. but deep learning needs way more data and compute.

**on data augmentation:** time masking, frequency masking, mixup, pitch shift - these are essential for audio. without augmentation, models memorize training set.

**on model size:** bigger is not always better. with limited data, small models generalize better. regularization (dropout, weight decay) is crucial.

**on pretraining:** transfer learning is powerful. using pretrained models (panns, clap) gives you a huge head start, especially when labeled data is limited.

**on evaluation:** accuracy is not enough. for imbalanced data, use f1-score, precision, recall, map. always look at confusion matrix to understand errors.

**on transformers vs cnns:** transformers are more flexible and can capture long-range dependencies. but they need more data and compute. cnns have strong inductive bias for local patterns, which helps with limited data.

## course context

this course is part of the [master in sound and music computing](https://www.upf.edu/web/smc) at universitat pompeu fabra.

term 1 (september - december 2025)  
5 ects credits

related courses:
- [digital signal processing](https://github.com/lydiakrifka/digital-signal-processing-2025)
- [music perception and cognition](https://github.com/lydiakrifka/music-perception-cognition-2025)
- [research methods](https://github.com/lydiakrifka/research-methods-2025)

---

maintained by lydia krifka-dobes  
academic year 2025-2026
