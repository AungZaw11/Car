import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import re
from PIL import Image

# ၁။ Page Setup
st.set_page_config(page_title="AI Car Plate Recognizer", layout="centered")
st.title("🚗 Car Plate Detection & OCR")

# ၂။ Load Models (Caching လုပ်ထားခြင်းဖြင့် ခဏခဏ load မလုပ်တော့ဘဲ မြန်ဆန်စေပါသည်)
@st.cache_resource
def load_models():
    model = YOLO("best.pt")
    reader = easyocr.Reader(['en'])
    return model, reader

model, reader = load_models()

# ၃။ OCR Refinement Logic
def refined_plate_reader(ocr_results):
    candidates = []
    for (bbox, text, prob) in ocr_results:
        clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
        # Watermark ရှည်ကြီးများ ဖယ်ထုတ်ရန်
        if 4 <= len(clean_text) <= 12:
            candidates.append((clean_text, prob))
    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]
    return ""

# ၄။ UI Section
uploaded_file = st.file_uploader("Choose a car image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # ပုံကို ဖတ်ပြီး ပြသရန်
    image = Image.open(uploaded_file)
    img_array = np.array(image)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    if st.button("Analyze Plate"):
        with st.spinner("Analyzing..."):
            # Detection လုပ်ခြင်း
            results = model(img_array)
            
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # Crop & Process
                    plate_crop = img_array[max(0, y1-10):min(img_array.shape[0], y2+10), 
                                           max(0, x1-10):min(img_array.shape[1], x2+10)]
                    
                    gray = cv2.cvtColor(plate_crop, cv2.COLOR_RGB2GRAY)
                    ocr_res = reader.readtext(gray)
                    final_text = refined_plate_reader(ocr_res)
                    
                    # ရလဒ်ပြသခြင်း
                    st.success(f"Detected Plate: **{final_text}**")
                    st.write(f"Confidence: {float(box.conf[0])*100:.1f}%")
                    st.image(plate_crop, caption="Cropped Plate")