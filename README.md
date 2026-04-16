# PotholeAI — Flask Pothole Detection App

YOLOv8-powered road defect detection with priority classification.

## Setup

1. **Clone / copy** this folder to your machine.

2. **Place your trained model** (`best.pt`) in the project root:
   ```
   pothole_app/
   ├── app.py
   ├── best.pt          ← your trained YOLO model here
   ├── requirements.txt
   ├── templates/
   │   └── index.html
   └── static/
       ├── uploads/
       └── outputs/
   ```
   > If `best.pt` is not found, the app falls back to `yolov8n.pt` (downloaded automatically).

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app:**
   ```bash
   python app.py
   ```

5. Open **http://localhost:5000** in your browser.

---

## Priority Classification

| Priority | Size   | Frame Area Ratio | Action           |
|----------|--------|-----------------|------------------|
| LOW      | Small  | < 2%            | Monitor          |
| MEDIUM   | Medium | 2% – 7%         | Schedule Repair  |
| HIGH     | Large  | > 7%            | Urgent Action    |

---

## Supported Formats

- **Images:** JPG, PNG, WEBP, BMP
- **Video:** MP4, AVI, MOV, MKV, WEBM (max 500 MB)

---

## How it Works

1. User uploads image or video via the web UI.
2. Flask saves the file to `static/uploads/`.
3. YOLO model runs inference on each frame.
4. Bounding boxes are drawn with OpenCV; priority label is computed from the box-to-frame area ratio.
5. Processed file is saved to `static/outputs/` and displayed in the browser.
6. Detection stats (total / low / medium / high counts) are shown in the results panel.

---

## Project Structure

```
pothole_app/
├── app.py              # Flask backend + YOLO inference
├── best.pt             # Your trained model
├── requirements.txt
├── templates/
│   └── index.html      # Frontend UI
└── static/
    ├── uploads/        # Incoming files (auto-created)
    └── outputs/        # Processed results (auto-created)
```
