import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np
import cvzone
import math
from PIL import Image
import tempfile
import os

# Load model (auto-downloads yolov8n.pt if not present)
model = YOLO("yolov8n.pt")

CLASS_NAMES = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


def annotate_frame(frame, confidence_threshold):
    """Run YOLO on a single BGR frame and return annotated frame + counts."""
    results = model(frame, stream=False, verbose=False)
    counts = {}
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < confidence_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            cls = int(box.cls[0])
            label = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else "unknown"
            conf_rounded = math.ceil(conf * 100) / 100
            cvzone.cornerRect(frame, (x1, y1, w, h), colorR=(0, 200, 255), colorC=(255, 0, 255))
            cvzone.putTextRect(
                frame, f"{label} {conf_rounded}",
                (max(0, x1), max(35, y1)),
                scale=0.8, thickness=1,
                colorR=(0, 0, 0), colorT=(255, 255, 255),
            )
            counts[label] = counts.get(label, 0) + 1
    return frame, counts


def detect_image(image, confidence_threshold):
    """Detect on a PIL image."""
    if image is None:
        return None, "_No image uploaded._"
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    annotated, counts = annotate_frame(img_bgr, confidence_threshold)
    output = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    return output, build_summary(counts)


def detect_video(video_path, confidence_threshold):
    """Process each frame of an uploaded video and return annotated video."""
    if video_path is None:
        return None, "_No video uploaded._"

    cap = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = tempfile.mktemp(suffix=".mp4")
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    out      = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    total_counts = {}
    frame_limit  = 300  # ~10s @ 30fps — avoids timeout on free HF tier

    frame_idx = 0
    while True:
        success, frame = cap.read()
        if not success or frame_idx >= frame_limit:
            break
        annotated, counts = annotate_frame(frame, confidence_threshold)
        for k, v in counts.items():
            total_counts[k] = total_counts.get(k, 0) + v
        out.write(annotated)
        frame_idx += 1

    cap.release()
    out.release()

    summary = build_summary(total_counts)
    if frame_idx >= frame_limit:
        summary += f"\n\n> ⚠️ Only first {frame_limit} frames processed (free HF tier limit)."

    return out_path, summary


def build_summary(counts):
    if not counts:
        return "_No objects detected above the confidence threshold._"
    lines = ["### 📦 Detected Objects"]
    for name, count in sorted(counts.items(), key=lambda x: -x[1]):
        lines.append(f"- **{name}**: {count}")
    return "\n".join(lines)


# ── Examples ───────────────────────────────────────────────────────────────────
# These are the actual filenames from your HF Space examples/ folder.
# Update these if you add/rename files later.

EXAMPLE_IMAGES = [
    ["examples/QsHHClBYme_il3LIpFwdJ.png"],
    ["examples/5UiPmfGRZta6gZFUeC_rv.png"],
    ["examples/OvWLjBEjZRx8Ix-SAU4sb.png"],
]
EXAMPLE_IMAGES = [e for e in EXAMPLE_IMAGES if os.path.exists(e[0])]

EXAMPLE_VIDEOS = [
    ["examples/nd7cI77SoOPdzi90Pej1x.mp4"],
]
EXAMPLE_VIDEOS = [e for e in EXAMPLE_VIDEOS if os.path.exists(e[0])]


# ── Gradio UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="YOLOv8 Object Detection",
    theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate"),
    css="""
        .gradio-container { max-width: 1000px; margin: auto; }
        h1 { text-align: center; font-size: 2rem; margin-bottom: 0.2rem; }
        .subtitle { text-align: center; color: #94a3b8; margin-bottom: 1.5rem; }
    """,
) as demo:

    gr.HTML("<h1>🚗 YOLOv8 Object Detection</h1>")
    gr.HTML('<p class="subtitle">Detect 80 COCO classes in images or videos using YOLOv8n</p>')

    with gr.Tabs():

        # ── IMAGE TAB ────────────────────────────────────────────────────────
        with gr.Tab("🖼️ Image"):
            with gr.Row():
                with gr.Column():
                    img_input   = gr.Image(type="pil", label="Upload Image")
                    img_conf    = gr.Slider(0.1, 1.0, value=0.3, step=0.05, label="Confidence Threshold")
                    img_btn     = gr.Button("🔍 Detect", variant="primary")
                with gr.Column():
                    img_output  = gr.Image(type="pil", label="Detection Result")
                    img_summary = gr.Markdown()

            img_btn.click(detect_image, [img_input, img_conf], [img_output, img_summary])

            if EXAMPLE_IMAGES:
                gr.Examples(examples=EXAMPLE_IMAGES, inputs=img_input, label="📷 Example Images")
            else:
                gr.HTML("<div style='color:#64748b;font-size:0.85rem'>💡 Add images to <code>examples/</code> folder to show examples here.</div>")

        # ── VIDEO TAB ────────────────────────────────────────────────────────
        with gr.Tab("🎬 Video"):
            with gr.Row():
                with gr.Column():
                    vid_input   = gr.Video(label="Upload Video (mp4, avi, mov)")
                    vid_conf    = gr.Slider(0.1, 1.0, value=0.3, step=0.05, label="Confidence Threshold")
                    vid_btn     = gr.Button("🔍 Detect", variant="primary")
                with gr.Column():
                    vid_output  = gr.Video(label="Detection Result")
                    vid_summary = gr.Markdown()

            vid_btn.click(detect_video, [vid_input, vid_conf], [vid_output, vid_summary])

            if EXAMPLE_VIDEOS:
                gr.Examples(examples=EXAMPLE_VIDEOS, inputs=vid_input, label="🎥 Example Videos")
            else:
                gr.HTML("<div style='color:#64748b;font-size:0.85rem'>💡 Add videos to <code>examples/</code> folder to show examples here.</div>")

            gr.HTML("""
                <div style='color:#64748b; font-size:0.85rem; padding:0.5rem 0'>
                    ⚠️ Free HF tier processes only the first <b>300 frames (~10 sec)</b>.
                    For full-length videos, clone and run locally.
                </div>
            """)

    gr.HTML("""
        <div style="text-align:center; margin-top:1.5rem; color:#64748b; font-size:0.85rem;">
            Built with <a href="https://github.com/ultralytics/ultralytics" target="_blank">YOLOv8</a> ·
            <a href="https://github.com/YOUR_USERNAME/yolov8-object-detection" target="_blank">GitHub</a>
        </div>
    """)

if __name__ == "__main__":
    demo.launch()
