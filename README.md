# 🚗 YOLOv8 Real-Time Object Detection

A real-time object detection project using **YOLOv8** and **OpenCV**, capable of detecting 80+ object classes in images, videos, and live webcam feeds. Built with `ultralytics`, `cvzone`, and PyTorch — GPU accelerated.

---

## 📸 Demo

> Live demo on Hugging Face Spaces 👉 [**Try it here**](https://huggingface.co/spaces/YOUR_USERNAME/yolov8-object-detection)

---

## 🔍 Features

- ✅ Detect 80 COCO classes (cars, persons, trucks, buses, and more)
- ✅ Works on **images**, **video files**, and **webcam**
- ✅ Stylized bounding boxes with confidence scores via `cvzone`
- ✅ GPU accelerated (tested on NVIDIA RTX 4050)
- ✅ Gradio web UI for easy browser-based inference (Hugging Face Spaces)

---

## 📁 Project Structure

```
yolov8-object-detection/
│
├── main.ipynb              # Static image detection
├── yoloWithWebCam.ipynb    # Video / webcam detection
├── app.py                  # Gradio app for Hugging Face Spaces
├── requirements.txt        # Dependencies
├── .gitignore
└── README.md
```

> ⚠️ Model weights (`yolov8n.pt`, `yolov8l.pt`) are **not included** in the repo.  
> They are auto-downloaded by `ultralytics` on first run, or you can download them from [ultralytics.com](https://docs.ultralytics.com/models/yolov8/).

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/yolov8-object-detection.git
cd yolov8-object-detection
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run

**Image detection:**
```bash
jupyter notebook main.ipynb
```

**Video / Webcam detection:**
```bash
jupyter notebook yoloWithWebCam.ipynb
```

**Gradio web app (local):**
```bash
python app.py
```

---

## 🧠 Model

This project uses **YOLOv8** from [Ultralytics](https://github.com/ultralytics/ultralytics).

| Model | Size | Speed | Use Case |
|-------|------|-------|----------|
| `yolov8n.pt` | Nano | ⚡ Fastest | Video / Webcam |
| `yolov8l.pt` | Large | 🎯 Most accurate | Static images |

---

## 📦 Requirements

Key dependencies (see `requirements.txt` for full list):

- `ultralytics`
- `opencv-python`
- `cvzone`
- `torch` + `torchvision`
- `gradio` (for Hugging Face Spaces)

---

## 🤝 Connect

Made by **[Your Name]** — [LinkedIn](https://linkedin.com/in/YOUR_PROFILE) · [GitHub](https://github.com/YOUR_USERNAME)
