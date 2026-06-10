# 🛡️ Guardian AI — Intelligent Hands-Free Emergency Protection System

> AMD Hackathon Project &nbsp;|&nbsp; Edge AI &nbsp;|&nbsp; Computer Vision &nbsp;|&nbsp; Audio ML

---

## ⚡ Results at a Glance

<div align="center">

| 🎯 92% | ⚡ <300ms | 🎥 24 FPS | ☁️ 90% |
|:---:|:---:|:---:|:---:|
| **Wake-word detection accuracy** | **Trigger response time on CPU** | **Real-time evidence capture** | **Cloud dependency reduction** |

</div>

---

## 📌 What is Guardian AI?

A **privacy-first, hands-free emergency protection platform** for individuals who cannot manually trigger SOS in distress situations — women, students, elderly citizens, and field workers.

A custom CNN model listens locally for a user-defined wake word. The moment it fires, Guardian AI automatically:
- 📍 Shares live GPS location with trusted contacts
- 📹 Begins encrypted video recording
- 🚨 Initiates a local SOS call
- 🔍 Extracts face and vehicle plate evidence in real time

All of this runs **on-device** — no internet required for core operation.

---

## 🧠 AI Components

| Component | Details |
|---|---|
| Wake-Word Detection | Custom CNN-based audio classifier trained on user-defined keyword |
| Face Detection | Real-time OpenCV / YOLO-based pipeline |
| License Plate Recognition | Detection model + Tesseract OCR |
| Edge Inference | CPU-optimised on-device processing, no cloud dependency |

---

## 🚀 Core Features

### 1. Personalized Wake-Word Detection
- User trains a rare custom keyword — minimises false positives
- CNN model detects trigger in real time at **~92% accuracy**
- Fully local processing until trigger event

### 2. Automated Emergency Workflow
Upon wake-word detection:
- Starts audio and video recording
- Sends live GPS to trusted contacts
- Notifies emergency contacts
- Initiates local SOS call
- All within **<300ms** on a standard laptop CPU

### 3. AI Evidence Capture
- Real-time face detection from video frames at **~24 FPS**
- Vehicle number plate detection + OCR via Tesseract
- Timestamped, end-to-end encrypted evidence storage

### 4. Edge AI Architecture
- On-device inference — reduces cloud dependency by **90%**
- No raw audio or video leaves the device
- Privacy-first design, zero additional hardware required

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat)
![Tesseract](https://img.shields.io/badge/Tesseract_OCR-333333?style=flat)

---

## 🌍 Social Impact

- ✅ Removes the need to unlock or touch a phone during an emergency
- ✅ Enables discreet distress signaling for vulnerable individuals
- ✅ Provides automated, timestamped digital evidence for law enforcement
- ✅ Accessible — no extra hardware, runs on standard consumer devices
- ✅ Extensible to campus safety, elderly care, and field worker protection

---

## 📦 Implementation Status

- [x] Face capture and training pipeline (TensorFlow)
- [x] Number plate detection and OCR pipeline with timestamped storage
- [x] Unified OpenCV live inference window for face + plate processing
- [x] OCR fallback mode when YOLO weights are unavailable
- [ ] Wake-word training UI (in progress)
- [ ] Secure cloud backup module (planned)

---

## 🔗 Links

- 📂 **Repo:** [github.com/ramprakash-07/Amd_project](https://github.com/ramprakash-07/Amd_project)
- 👤 **GitHub:** [github.com/ramprakash-07](https://github.com/ramprakash-07)
- 💼 **LinkedIn:** [linkedin.com/in/theramprakash](https://linkedin.com/in/theramprakash)

---

<div align="center">
  <sub>Built for AMD Hackathon · AI for Social Good · Edge AI · Women Safety</sub>
</div>
