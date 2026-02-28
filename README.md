# 🛡 Guardian AI – Intelligent Hands-Free Emergency Protection System

## 📌 Abstract (AI for Social Good)
Guardian AI is an intelligent, hands-free emergency response system designed to enhance personal safety in high-risk situations. Many individuals—especially women, students, elderly citizens, and field workers—are unable to manually activate traditional SOS applications during moments of distress. Guardian AI addresses this limitation by enabling personalized, AI-powered emergency triggering and automated evidence capture.

When Guardian Mode is activated, the system continuously monitors ambient audio locally using a lightweight custom wake-word detection model trained on a user-defined rare keyword. Upon detection, the application automatically initiates emergency protocols including live location sharing, alert notifications to trusted contacts, and activation of local emergency services.

Simultaneously, real-time computer vision models perform face detection and vehicle number plate recognition from recorded video to extract critical evidence. All data is securely stored and timestamped to ensure reliability.

By leveraging edge-based AI inference, Guardian AI ensures fast response times, minimal cloud dependency, and privacy-preserving operation. The system aims to provide accessible, intelligent safety infrastructure that empowers individuals and strengthens community protection.

## 🎯 Problem Statement
- Victims often cannot unlock phones or manually trigger SOS during emergencies.
- Existing safety apps rely entirely on manual activation.
- Evidence collection during incidents is inconsistent or missing.
- Many communities lack accessible real-time safety support tools.

## 💡 Proposed Solution
Guardian AI provides:
- Hands-free emergency activation using personalized AI wake-word detection.
- Automated real-time alert system.
- AI-powered evidence extraction.
- Privacy-conscious, on-device processing.
- Scalable safety solution for vulnerable communities.

## 🚀 Core Features
### 1) Guardian Mode
- Low-power monitoring mode.
- User-controlled activation.
- Fully local processing until trigger.

### 2) Personalized Wake Word Detection
- User trains a rare custom keyword.
- AI audio model detects trigger in real time.
- Minimizes accidental activation.

### 3) Automated Emergency Workflow
Upon trigger:
- Start audio and video recording.
- Send live GPS location.
- Notify trusted contacts.
- Initiate local SOS call.

### 4) AI-Based Evidence Capture
- Face detection from video frames.
- Vehicle number plate detection and OCR.
- Structured evidence storage.

### 5) Secure Evidence Storage
- Timestamp tagging.
- Encrypted storage.
- Optional secure cloud backup.

### 6) Edge AI Architecture
- On-device inference.
- Low-latency response.
- Privacy-first design.

## 🧠 AI Components Used
- Custom Wake Word Detection Model (CNN-based audio classifier).
- Face Detection Model (YOLO/OpenCV-based).
- License Plate Detection Model.
- Optical Character Recognition (OCR).
- Edge inference optimization.

## 🌍 Target Beneficiaries
- Women in urban and rural areas.
- College and school students.
- Elderly individuals.
- Journalists and field professionals.
- Night-shift workers.

## 📊 Social Impact
Guardian AI:
- Reduces response delay in emergencies.
- Enables discreet distress signaling.
- Improves availability of digital evidence.
- Encourages safer mobility.
- Supports community-driven safety networks.

## 🧩 Innovation Highlights
- Hands-free personalized emergency trigger.
- AI-powered real-time evidence extraction.
- Privacy-preserving edge architecture.
- Scalable for public safety ecosystems.

## 🧭 Strategic Positioning (For Social Good Scoring)
You can position Guardian AI in one of three ways:
- Women safety solution.
- Campus safety solution.
- General citizen safety platform.

### Recommended Positioning
**Primary:** Women safety solution.

**Why this is strongest in Social Good themes:**
- Delivers clear emotional framing and urgency.
- Maps directly to measurable safety outcomes for a vulnerable group.
- Strengthens evaluator alignment on impact, inclusion, and accessibility.

### Suggested Framing Line
"Guardian AI is a privacy-first, hands-free emergency protection platform focused on improving women’s safety while remaining extensible to campuses and broader public safety networks."

---

## Implementation Status (Current Repo)
This repository currently includes:
- Face capture and training pipeline (TensorFlow).
- Number plate detection/OCR pipeline with automatic storage.
- Unified OpenCV live inference window for face + plate processing.
- OCR fallback mode for plate capture when YOLO weights are unavailable.

If needed, this README can be further adapted into a one-page hackathon pitch format (problem, solution, demo flow, and impact metrics).