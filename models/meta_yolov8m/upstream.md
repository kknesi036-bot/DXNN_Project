<div align="center">

# 🚗 Real-Time Camera-Based Rear Car Signal Detection in ADAS Using Meta-Learning

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=white)](https://ultralytics.com)
[![ROS2](https://img.shields.io/badge/ROS2-Humble-22314E?style=for-the-badge&logo=ros&logoColor=white)](https://docs.ros.org/)
[![Docker](https://img.shields.io/badge/Docker-Containers-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://hub.docker.com/u/tammisetti)
[![ADAS](https://img.shields.io/badge/ADAS-Automotive-FF6F00?style=for-the-badge&logo=tesla&logoColor=white)](https://github.com/)
[![Meta-Learning](https://img.shields.io/badge/Meta--Learning-MAML-8B5CF6?style=for-the-badge)](https://github.com/)

**A meta-learning-enhanced YOLOv8 model for detecting rear car signals — left/right turn indicators and brake lights — enabling safer Advanced Driver Assistance Systems.**

<img width="280" alt="det1" src="https://github.com/user-attachments/assets/77805295-037d-41c4-b19d-bda1688336a6" />

---

</div>

## 🐳 Quick Start — Docker & ROS2

This project is fully containerized using **Docker** and integrated with **ROS2** for real-time robotic/automotive middleware communication. Pre-built Docker images are available on [Docker Hub](https://hub.docker.com/u/tammisetti) for instant reproducibility — no complex environment setup required.

### Available Docker Images

| Image | Description |
|-------|-------------|
| [`tammisetti/car_sign_v4`](https://hub.docker.com/r/tammisetti/car_sign_v4) | **⭐ This project — Rear car signal detection (Meta-YOLOv8)** |
| [`tammisetti/aithena`](https://hub.docker.com/r/tammisetti/aithena) | AI inference engine |
| [`tammisetti/ros2-object-tracker`](https://hub.docker.com/r/tammisetti/ros2-object-tracker) | ROS2 object tracking node |
| [`tammisetti/ros2-object-det-iris`](https://hub.docker.com/r/tammisetti/ros2-object-det-iris) | ROS2 object detection (IRIS) |
| [`tammisetti/ros2-object-detection1`](https://hub.docker.com/r/tammisetti/ros2-object-detection1) | ROS2 object detection node |
| [`tammisetti/ros2-object-det_traff`](https://hub.docker.com/r/tammisetti/ros2-object-det_traff) | ROS2 traffic signal detection |

### Pull & Run

```bash
# Pull the rear car signal detection container
docker pull tammisetti/car_sign_v4

# Run with GPU support
docker run --gpus all -it tammisetti/car_sign_v4
```

> **Reproducibility:** All dependencies, model weights, and ROS2 configurations are baked into the containers. Simply pull and run to replicate our results.

---

## 📋 Abstract

We present an advanced method for detecting rear car signals using a **Meta-Learning-enhanced YOLOv8** model, tailored to identify left and right turn signals and brake lights. This is crucial for **Advanced Driver Assistance Systems (ADAS)** to predict vehicle actions and enhance road safety.

Unlike radar and LiDAR, which lack the ability to recognize color patterns, our camera-based model excels in detecting subtle differences in signals despite challenges like reflectivity. By integrating meta-learning, our YOLOv8 model adapts quickly with minimal data, and a preprocessing layer classifies signals based on geometric properties — leveraging metrics like **distance**, **area**, and **IoU**.

> This innovative approach combines efficiency, adaptability, and real-time reliability, significantly improving situational awareness and safety in driving.

---

## 🔍 Motivation

Advanced Driver-Assistance Systems (ADAS) improve automotive safety by using sensor fusion for real-time environmental perception and collision avoidance.

| Statistic | Detail |
|-----------|--------|
| 🔴 Rear-end collisions | **30%** of global accidents |
| 🟡 Intersection mishaps | **15%** of global accidents |
| 🟢 Collision risk reduction | Up to **35%** with rapid signal detection |

Monocular cameras, unlike radar and LiDAR, excel in decoding visual cues like brake lights, turn signals (Left or Right Indicator Signals — **LIS** or **RIS**), and hazard warnings due to their **cost efficiency** and **semantic interpretation** capabilities. They capture high-resolution chromatic and spatial data, enabling rapid signal detection.

---

## 🏗️ Architecture

Modern CNNs and meta-learning frameworks enhance robustness to challenges like glare, motion blur, and signal occlusion. The proposed **Meta-YOLOv8** model, paired with a task-specific post-processing layer, ensures precise discrimination of LIS, RIS, and brake lights under difficult conditions (e.g., inclement weather).

<div align="center">

![Architecture Overview](https://github.com/user-attachments/assets/422b7d69-0756-4856-b7c9-3d6af9476b48)

*Fig 1: System architecture overview*

</div>

### Key Design Principles

- **Meta-Learning Backbone** — Extracts robust signal color features with limited training data and dynamically adapts to new signal types while retaining prior knowledge.
- **Geometric Post-Processing** — Leverages spatial-temporal analysis to address ambiguities between left and right signals, achieving **89% precision** in controlled tests.
- **Edge-Optimized** — Reduces dependency on large datasets, ensuring high detection accuracy without extensive retraining — ideal for real-time, resource-constrained deployments.

<div align="center">

![Model Pipeline](https://github.com/user-attachments/assets/d257f8a2-e3da-4d52-928b-55f402d3c555)

*Fig 2: Meta-YOLOv8 model pipeline*

</div>

---

## ⚙️ Meta-Learning Training Pipeline

We replicated the training process of **Model Agnostic Meta-Learning (MAML)** using a CNN backbone (Finn et al., 2017; Tammisetti et al., 2024). Instead of cloning models as in traditional MAML, we utilized **two YOLOv8 models** with identical configurations and designed a pipeline for weight sharing:

```
┌─────────────────────────────────────────────────────┐
│                   OUTER LOOP                        │
│  Pre-trained YOLOv8 → Train on target classes       │
│              ↓ (weight transfer)                    │
│                   INNER LOOP                        │
│  Reduced-layer YOLOv8 → Task-specific fine-tuning   │
└─────────────────────────────────────────────────────┘
```

1. **Outer Loop** — Start with a pre-trained YOLOv8 model, trained on a dataset pertinent to the target classes.
2. **Weight Transfer** — Transfer learned weights to a second YOLOv8 model with a reduced number of layers.
3. **Inner Loop** — The second model focuses on task-specific data, leveraging knowledge from the outer loop.

<div align="center">

![Training Pipeline](https://github.com/user-attachments/assets/6fbc7ea7-ee52-4232-a18d-c2f0727e8e94)

*Fig 3: Meta-learning weight sharing pipeline*

</div>

---

## 🏁 Model Comparison & Selection

We evaluated multiple state-of-the-art object detection architectures — all integrated with our Meta-Learning (MAML) framework — to identify the optimal backbone for real-time rear car signal detection. The following models were compared:

| Model | Meta-Learning | Real-Time Speed | MFN 100 Compatible | Selected |
|-------|:---:|:---:|:---:|:---:|
| **DETR** | ✅ | ❌ Slow (transformer overhead) | ❌ | |
| **SSD** | ✅ | ✅ Fast | ❌ | |
| **YOLOv8** | ✅ | ✅ Very Fast | ✅ | ✅ **Final** |
| **YOLOv9** | ✅ | ✅ Fast | ❌ | |
| **YOLOv10** | ✅ | ✅ Fast | ❌ | |
| **YOLOv11** | ✅ | ⚠️ Moderate | ❌ | |
| **YOLO RT-DETR** | ✅ | ⚠️ Moderate (hybrid) | ❌ | |

### Why YOLOv8?

All models were tested with our meta-learning pipeline. While newer YOLO versions (v9–v11) and hybrid architectures like YOLO RT-DETR showed competitive accuracy, **YOLOv8 was selected as the final model** due to:

- **Real-Time Speed** — YOLOv8 delivers the best latency-to-accuracy trade-off, critical for ADAS deployment where milliseconds matter.
- **MFN 100 Compatibility** — YOLOv8 is the only model in our comparison that achieves **100% compatibility with the MFN framework**, ensuring seamless integration into the deployment pipeline.
- **Edge Efficiency** — Its architecture is optimized for resource-constrained edge devices commonly used in automotive systems.
- **Meta-Learning Synergy** — The dual-model weight-sharing pipeline (outer/inner loop) works most efficiently with YOLOv8's layer structure, enabling smooth weight transfer without architectural conflicts.

> **Note:** DETR and RT-DETR, while powerful in accuracy, introduce significant transformer-based overhead that makes them unsuitable for strict real-time requirements in ADAS. SSD, though fast, lacked full MFN 100 compatibility.

---

## 📊 Datasets

The experimental dataset addresses critical requirements for automotive rear signal detection through a multi-criteria framework. We synthesized a fusion dataset from diverse public repositories:

| Dataset | Source | Focus |
|---------|--------|-------|
| **KITTI** | [Link](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d) | 2D object detection benchmark |
| **CARLA** | [Link](https://www.kaggle.com/datasets/sachsene/carla-traffic-lights-images) | Synthetic traffic light images |
| **LISA** | [Link](https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset/code) | Traffic light dataset |
| **CityScapes** | [Link](https://www.cityscapes-dataset.com/login/) | Urban scene understanding |
| **EuroCity** | [Link](https://eurocity-dataset.tudelft.nl/eval/user/login?_next=/eval/downloads/detection) | European urban traffic |

---

## 🚀 Key Features

| Feature | Description |
|---------|-------------|
| 🎯 **High Precision** | 89% precision in controlled tests for signal discrimination |
| ⚡ **Real-Time** | Optimized for edge deployment with low latency |
| 🔄 **Few-Shot Adaptation** | Meta-learning enables quick adaptation with minimal data |
| 🌧️ **Weather Robust** | Handles inclement weather, glare, and motion blur |
| 🔧 **Extensible** | Dynamically adapts to new signal designs without full retraining |

---

## 📚 References

- Finn, C., Abbeel, P., & Levine, S. (2017). *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks.*
- Tammisetti et al. (2024). *Meta-learning approaches for object detection in ADAS.*

---

<div align="center">

**By complementing radar and LiDAR, this system decodes nuanced signal patterns essential for ADAS and autonomous vehicles (SAE Level 4–5), improving situational awareness in mixed-traffic environments.**

---

Made with 🔬 for safer autonomous driving

</div>
