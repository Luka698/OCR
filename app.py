from io import BytesIO
import audiorecorder
import streamlit as st
import os
from PIL import Image
import math

from image_to_text import image_to_text
from pdf_to_text import pdf_to_text
from scan_to_text import scan_to_text
from speech_to_text import speech_to_text

# ⚙️ Đặt API key Gemini ở đây (đừng commit public)
os.environ["GEMINI_API_KEY"] = "AIzaSyAK5dGtohzS7NpFWPKsLptAHJpOyrq9PDA"

# ============= Import Google GenAI SDK =============
try:
    from google import genai
    from google.genai import types as gem_types
    _gemini_available = True
    _gem_client = genai.Client()
except Exception:
    _gemini_available = False
    _gem_client = None


def _ensure_rgb_jpeg_bytes(file_bytes: bytes, max_side: int = 1800, jpeg_quality: int = 85) -> bytes:
    """Đưa ảnh bytes -> PIL RGB, scale & nén JPEG (tối ưu khi gửi Gemini)."""
    img = Image.open(BytesIO(file_bytes)).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    out = BytesIO()
    img.save(out, format="JPEG", quality=jpeg_quality, optimize=True)
    return out.getvalue()


def _gemini_ocr_image_bytes(image_bytes: bytes, model: str = "gemini-2.5-flash", prompt: str | None = None) -> str:
    """OCR 1 ảnh bằng Gemini (trả về text)."""
    if not _gemini_available:
        raise RuntimeError("Chưa cài google-genai hoặc chưa có GEMINI_API_KEY.")
    jpeg = _ensure_rgb_jpeg_bytes(image_bytes)
    contents = [
        gem_types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
        prompt or "Extract readable text (Vietnamese + English). Keep line breaks. Plain text only."
    ]
    resp = _gem_client.models.generate_content(model=model, contents=contents)
    return (getattr(resp, "text", "") or "").strip()


# ===================== PAGE CONFIG =====================
st.set_page_config(page_title="Universal OCR App", page_icon="🧠", layout="wide")

# ===================== SIDEBAR =====================
st.sidebar.header("⚙️ Settings")
engine = st.sidebar.radio("🧠 OCR Engine", ["Tesseract (local)", "Google AI Studio (Gemini)"], index=1)
gem_model = st.sidebar.selectbox("🤖 Gemini Model", ["gemini-2.5-flash", "gemini-2.5-pro"], index=0)

lang = st.sidebar.radio("🌐 Language / Ngôn ngữ", ["English", "Tiếng Việt"], index=1)

modes_en = ["📸 Image", "📄 PDF", "📷 Scan", "🎤 Speech"]
modes_vi = ["📸 Ảnh", "📄 PDF", "📷 Scan", "🎤 Giọng nói"]
mode = st.sidebar.radio("🧩 " + ("Select Mode" if lang == "English" else "Chọn chế độ"),
                        modes_en if lang == "English" else modes_vi)

st.title("🧠 Universal OCR App (Gemini + Tesseract)")

# ===================== IMAGE =====================
if mode in ["📸 Image", "📸 Ảnh"]:
    uploaded_image = st.file_uploader("📤 " + ("Upload image" if lang == "English" else "Tải ảnh lên"),
                                      type=["png", "jpg", "jpeg"])

    if uploaded_image:
        file_bytes = uploaded_image.read()
        st.image(file_bytes, caption="Preview", use_container_width=True)


        if st.button("🧠 " + ("Recognize Text" if lang == "English" else "Nhận diện chữ")):
            with st.spinner("🔍 " + ("AI is reading image..." if lang == "English" else "AI đang đọc ảnh...")):
                if engine.startswith("Tesseract"):
                    # Lưu file ra đĩa cho pipeline cũ
                    with open("uploaded_image.png", "wb") as f:
                        f.write(file_bytes)
                    result = image_to_text("uploaded_image.png")
                    if result.get("success"):
                        st.text_area("Result", result.get("text", ""), height=320)
                    else:
                        st.error(result.get("message", "Error"))
                else:
                    text = _gemini_ocr_image_bytes(file_bytes, model=gem_model)
                    st.text_area("Result (Gemini)", text, height=320)

# ===================== PDF =====================
elif mode in ["📄 PDF", "📄 Pdf"]:
    uploaded_pdf = st.file_uploader("📁 " + ("Upload PDF file" if lang == "English" else "Tải file PDF"),
                                    type=["pdf"])
    if uploaded_pdf:
        with open("uploaded_file.pdf", "wb") as f:
            f.write(uploaded_pdf.read())

        if st.button("🧠 " + ("Extract Text" if lang == "English" else "Nhận diện chữ từ PDF")):
            with st.spinner("📄 " + ("Processing PDF..." if lang == "English" else "Đang xử lý PDF...")):
                if engine.startswith("Tesseract"):
                    result = pdf_to_text("uploaded_file.pdf", engine="tesseract")
                else:
                    result = pdf_to_text("uploaded_file.pdf", engine="gemini", model=gem_model)

            if result.get("success"):
                st.text_area("Result", result.get("text", ""), height=360)
                st.download_button("💾 " + ("Download text" if lang == "English" else "Tải kết quả"),
                                   result.get("text", ""), file_name="pdf_result.txt")
            else:
                st.error(result.get("message", "Error"))

# ===================== SCAN =====================
elif mode in ["📷 Scan", "📷 Scan"]:
    st.caption("Tip: " + ("Place paper flat, bright lighting, fill the frame."
                           if lang == "English" else "Đặt giấy phẳng, đủ sáng, lấp đầy khung."))
    cam = st.camera_input("📸 " + ("Take a picture" if lang == "English" else "Chụp ảnh"))

    if cam is not None:
        if st.button("🧠 " + ("Scan Text" if lang == "English" else "Nhận diện chữ")):
            with st.spinner("🚀 " + ("Enhancing & reading..." if lang == "English" else "Đang làm sạch & đọc...")):
                img_bytes = cam.getvalue()
                if engine.startswith("Tesseract"):
                    result = scan_to_text(img_bytes, lang=lang)
                    if result.get("success"):
                        st.text_area("Result", result.get("text", ""), height=300)
                    else:
                        st.error(result.get("message", "Error"))
                else:
                    text = _gemini_ocr_image_bytes(
                        img_bytes,
                        model=gem_model,
                        prompt="Extract text from this camera photo. Fix common perspective/blur issues. Keep line breaks."
                    )
                    st.text_area("Result (Gemini)", text, height=300)

# ===================== SPEECH =====================
elif mode in ["🎤 Speech", "🎤 Giọng nói"]:
    choice = st.radio("🎧 " + ("Select method:" if lang == "English" else "Lựa chọn:"),
                      ["🎙️ " + ("Record directly" if lang == "English" else "Ghi âm trực tiếp"),
                       "📁 " + ("Upload audio file" if lang == "English" else "Tải file âm thanh")])

    if "Record" in choice or "Ghi âm" in choice:
        audio = audiorecorder.audiorecorder(
            "🎙️ " + ("Start recording" if lang == "English" else "Bắt đầu ghi"),
            "🛑 " + ("Stop recording" if lang == "English" else "Dừng ghi")
        )
        if len(audio) > 0:
            buf = BytesIO()
            audio.export(buf, format="wav")
            wav_bytes = buf.getvalue()
            st.audio(wav_bytes, format="audio/wav")

            if st.button("🧠 " + ("Recognize Speech" if lang == "English" else "Nhận diện giọng nói")):
                with st.spinner("🚀 " + ("Transcribing..." if lang == "English" else "Đang nhận diện...")):
                    result = speech_to_text(audio_bytes=wav_bytes, lang=lang)
                if result.get("success"):
                    st.text_area("Result", result.get("text", ""), height=280)
                else:
                    st.error(result.get("message", "Error"))

    else:
        up = st.file_uploader("📁 " + ("Upload audio file" if lang == "English" else "Chọn file âm thanh"),
                              type=["wav", "mp3", "m4a", "aac", "ogg", "flac"])
        if up:
            st.audio(up)
            if st.button("🧠 " + ("Recognize Speech" if lang == "English" else "Nhận diện file giọng nói")):
                with st.spinner("🚀 " + ("Transcribing..." if lang == "English" else "Đang nhận diện...")):
                    result = speech_to_text(uploaded_file=up, lang=lang)
                if result.get("success"):
                    st.text_area("Result", result.get("text", ""), height=280)
                else:
                    st.error(result.get("message", "Error"))
