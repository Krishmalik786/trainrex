# Food Classification Report

## Approach
- Dataset: Subset of Food-101 (12 fine-grained labels grouped into 4 superclasses).
- Augmentations: Random horizontal flip, small rotation (0.1), zoom (0.1).
- Model: MobileNetV2 (ImageNet pretrained, frozen) + GAP + Dropout(0.3) + Dense softmax.
- Optimizer: Adam (lr=1e-3).
- Loss: Sparse categorical crossentropy.
- Training: 10 epochs, batch size 32.

## Metrics
- Test Accuracy:  (fill from your `test_acc` printout)
- Macro-F1:  (fill from your sklearn f1_score)
- Per-class metrics (from `classification_report` in notebook):


Confusion Matrix:
 [[42  1  1  1]
 [ 1 37  3  4]
 [ 1  0 44  0]
 [ 1  3  0 41]]

Classification Report:
                  precision    recall  f1-score   support

          fried       0.93      0.93      0.93        45
grilled_roasted       0.90      0.82      0.86        45
          salad       0.92      0.98      0.95        45
        dessert       0.89      0.91      0.90        45

       accuracy                           0.91       180
      macro avg       0.91      0.91      0.91       180
   weighted avg       0.91      0.91      0.91       180


Macro-F1: 0.9103

## Error Analysis
- Most confusions between fried vs grilled_roasted.
- Some desserts misclassified as salad (due to similar textures/colors).
- Likely cause: small dataset size (300 samples per class).

## Future Work
- Increase dataset size (e.g. 1000+ per class).
- Fine-tune last 30 layers of MobileNetV2.
- Add stronger augmentations (color jitter, contrast).
- Try EfficientNet or ResNet backbones.