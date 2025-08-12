# YOLOv11-Based Classification of Human Postures for Fallen Person Detection

## Overview
This project implements a **YOLOv11n-based deep learning model** for **real-time classification of human postures** into four categories:  
- **Standing**  
- **Sitting**  
- **Lying**  
- **Fallen**  

The goal is to support **posture-aware fall detection systems**, particularly for elderly care and safety monitoring, while maintaining high speed and accuracy on **edge devices**.

---

## Model Architecture
We utilize **YOLOv11n**, a lightweight yet powerful variant of the Ultralytics YOLOv11 family, designed for real-time object detection and classification.  

**Key features:**
- **Single-stage detection** for bounding box regression, class confidence, and posture classification in one pass.  
- **Backbone** for hierarchical feature learning.  
- **Neck** for multi-scale feature aggregation.  
- **Detection head** tailored for bounding boxes, posture categories, and confidence scores.  
- Optimized **feature fusion** and **small-object detection** performance.  

The model was initialized with pretrained weights and fine-tuned to classify 640×640 images into the four defined posture categories.  

---
```
## Performance
**Evaluation Metrics on Test Set:**

| Class    | Precision | Recall | F1-Score | mAP50 | mAP50-95 |
|----------|-----------|--------|----------|-------|----------|
| Fallen   | 0.9840    | 0.9973 | 0.9906   | 0.991 | 0.764    |
| Lying    | 0.9925    | 0.9737 | 0.9830   | 0.982 | 0.711    |
| Sitting  | 0.9083    | 0.8710 | 0.8893   | 0.962 | 0.774    |
| Standing | 0.9215    | 0.9607 | 0.9407   | 0.941 | 0.620    |
| **Overall** | **0.9521** | **0.9511** | **0.9520** | **0.969** | **0.717** |
| **Accuracy** | - | - | - | - | **95.11%** |

The model achieves **95.11% accuracy** with strong mAP@0.5 across all classes, showing robustness in distinguishing between similar postures despite minor confusion between sitting and standing.
```
---

## Dataset
We used a curated subset of the **Falling Person Detection Dataset (FPDS)**, specifically from the **FPDS_v1** and **Elderly** sets.  

**Dataset Source:** [FPDS Dataset Link](http://gram.web.uah.es/data/datasets/fpds/index.html)  

- **Total images:** 2,876  
- **Classes:** standing, sitting, lying, fallen  
- **Split:**  
  - 70% training (2,000 images)  
  - 20% validation (576 images)  
  - 10% testing (300 images)  
- **Preprocessing:**  
  - Resized to **640×640** pixels (stretch-resizing)  
  - Contrast stretching for enhanced silhouettes  
- **Annotation:** Bounding boxes created manually using **Roboflow Annotation Tool**
