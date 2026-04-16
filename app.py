import os
import cv2
import uuid
import numpy as np
from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename
from ultralytics import YOLO

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

CONF_THRESHOLD = 0.01
IOU_THRESHOLD  = 0.45

MODEL_PATH = 'best.pt'
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = YOLO(MODEL_PATH)
        print(f"✅ Model loaded: {MODEL_PATH}")
    else:
        print(f"⚠️  Model not found at {MODEL_PATH}. Using yolov8n as fallback.")
        model = YOLO('yolov8n.pt')

def allowed_file(filename, file_type='image'):
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    if file_type == 'image':
        return ext in ALLOWED_IMAGE_EXTENSIONS
    return ext in ALLOWED_VIDEO_EXTENSIONS

def get_priority(box_area, frame_area):
    ratio = box_area / frame_area
    if ratio < 0.02:
        return 'LOW', (153, 211, 52), 'Small'
    elif ratio < 0.07:
        return 'MEDIUM', (36, 191, 251), 'Medium'
    else:
        return 'HIGH', (68, 68, 239), 'Large'

def draw_detection(frame, box, priority_label, color, size_label, conf):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    corner_len = max(10, min(25, (x2 - x1) // 5, (y2 - y1) // 5))
    for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx, cy), (cx + dx*corner_len, cy), color, 5)
        cv2.line(frame, (cx, cy), (cx, cy + dy*corner_len), color, 5)
    label = f"Pothole | {size_label} | {priority_label} | {conf:.1%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    tag_y = max(y1 - 8, th + 10)
    cv2.rectangle(frame, (x1, tag_y - th - 8), (x1 + tw + 10, tag_y + baseline), color, -1)
    cv2.putText(frame, label, (x1 + 5, tag_y - 3), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame

def nms_filter(boxes_data, iou_thresh=0.45):
    if not boxes_data:
        return []
    boxes_data.sort(key=lambda x: x[4], reverse=True)
    kept = []
    for cand in boxes_data:
        x1, y1, x2, y2, conf = cand
        discard = False
        for k in kept:
            kx1, ky1, kx2, ky2, _ = k
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = (x2-x1)*(y2-y1) + (kx2-kx1)*(ky2-ky1) - inter
            if union > 0 and inter / union > iou_thresh:
                discard = True
                break
        if not discard:
            kept.append(cand)
    return kept

def process_image(filepath):
    frame = cv2.imread(filepath)
    if frame is None:
        return None, {}
    h, w = frame.shape[:2]
    frame_area = h * w
    results = model(frame, verbose=False, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)[0]
    stats = {'total': 0, 'low': 0, 'medium': 0, 'high': 0}
    boxes_data = [[*box.xyxy[0].tolist(), float(box.conf[0])] for box in results.boxes]
    filtered = nms_filter(boxes_data, iou_thresh=IOU_THRESHOLD)
    for x1, y1, x2, y2, conf in filtered:
        box_area = (x2 - x1) * (y2 - y1)
        priority, color, size_label = get_priority(box_area, frame_area)
        draw_detection(frame, [x1, y1, x2, y2], priority, color, size_label, conf)
        stats['total'] += 1
        stats[priority.lower()] += 1
    out_name = f"{uuid.uuid4().hex}.jpg"
    out_path = os.path.join(OUTPUT_FOLDER, out_name)
    cv2.imwrite(out_path, frame)
    return out_name, stats

def process_video(filepath):
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return None, {}
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_area = width * height
    out_name = f"{uuid.uuid4().hex}.mp4"
    out_path = os.path.join(OUTPUT_FOLDER, out_name)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    stats = {'total': 0, 'low': 0, 'medium': 0, 'high': 0}
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % 2 == 0:
            writer.write(frame)
            continue
        results = model(frame, verbose=False, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)[0]
        boxes_data = [[*box.xyxy[0].tolist(), float(box.conf[0])] for box in results.boxes]
        filtered = nms_filter(boxes_data, iou_thresh=IOU_THRESHOLD)
        for x1, y1, x2, y2, conf in filtered:
            box_area = (x2 - x1) * (y2 - y1)
            priority, color, size_label = get_priority(box_area, frame_area)
            draw_detection(frame, [x1, y1, x2, y2], priority, color, size_label, conf)
            stats['total'] += 1
            stats[priority.lower()] += 1
        writer.write(frame)
    cap.release()
    writer.release()
    return out_name, stats

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    filename = secure_filename(file.filename)
    is_image = allowed_file(filename, 'image')
    is_video = allowed_file(filename, 'video')
    if not is_image and not is_video:
        return jsonify({'error': 'Unsupported file type'}), 400
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    save_path = os.path.join(UPLOAD_FOLDER, unique_name)
    file.save(save_path)
    try:
        if is_image:
            out_name, stats = process_image(save_path)
            file_type = 'image'
        else:
            out_name, stats = process_video(save_path)
            file_type = 'video'
        if out_name is None:
            return jsonify({'error': 'Processing failed'}), 500
        return jsonify({
            'success': True,
            'file_type': file_type,
            'output_url': url_for('static', filename=f'outputs/{out_name}'),
            'stats': stats
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)