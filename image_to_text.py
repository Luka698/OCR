from PIL import Image
import pytesseract
import cv2
import numpy as np
from io import BytesIO
import os

# ⚙️ Đặt API key Google AI Studio tại đây (đừng chia sẻ public repo)
os.environ["GEMINI_API_KEY"] = "AIzaSyAK5dGtohzS7NpFWPKsLptAHJpOyrq9PDA"

# Kích hoạt cấu hình tesseract_cmd từ config.py (Windows)
try:
    import config  # noqa
except Exception:
    pass

# ============ Tích hợp Gemini (fallback khi Tesseract yếu) ============
try:
    from google import genai
    from google.genai import types as gem_types
    _gemini_available = True
except Exception:
    _gemini_available = False


def _text_ratio(s: str) -> float:
    """Tính độ ‘đầy chữ’ của kết quả OCR"""
    if not s:
        return 0.0
    valid = sum(ch.isalnum() or ch.isspace() for ch in s)
    return valid / max(1, len(s))


def _preprocess_for_ocr(image_path: str) -> str:
    """Tiền xử lý ảnh: grayscale -> OTSU -> median blur"""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        return image_path
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    gray = cv2.medianBlur(gray, 3)
    processed_path = "temp_processed.png"
    cv2.imwrite(processed_path, gray)
    return processed_path


def _tesseract_try_all(pil_img: Image.Image, lang: str = "vie+eng") -> str:
    """Thử nhiều cấu hình Tesseract, chọn kết quả tốt nhất"""
    def _ocr(img, cfg):
        try:
            return pytesseract.image_to_string(img, lang=lang, config=cfg).strip()
        except Exception:
            return ""

    best_text, best_score = "", 0.0
    cfgs = ["--oem 1 --psm 6", "--oem 1 --psm 4"]
    variants = [pil_img]

    # Thêm ảnh đảo màu
    try:
        inv = Image.fromarray(255 - np.array(pil_img.convert("L"))).convert("RGB")
        variants.append(inv)
    except Exception:
        pass

    for v in variants:
        for cfg in cfgs:
            t = _ocr(v, cfg)
            score = _text_ratio(t)
            if score > best_score:
                best_text, best_score = t, score

    return best_text


def _ensure_rgb_jpeg_bytes(pil_img: Image.Image, max_side: int = 1800, quality: int = 85) -> bytes:
    """Đưa PIL -> RGB, scale nhẹ + nén JPEG để gửi Gemini"""
    img = pil_img.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _gemini_ocr_pil(pil_img: Image.Image, model: str = "gemini-2.5-flash") -> str:
    """Gọi Google AI Studio (Gemini) để nhận diện chữ"""
    if not _gemini_available:
        return ""
    try:
        client = genai.Client()  # đọc key ở os.environ
        jpeg = _ensure_rgb_jpeg_bytes(pil_img)
        contents = [
            gem_types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
            "Extract readable text (Vietnamese + English). Keep line breaks. Plain text only."
        ]
        resp = client.models.generate_content(model=model, contents=contents)
        return (getattr(resp, "text", "") or "").strip()
    except Exception:
        return ""


def image_to_text(image_path: str):
    """
    Chuyển ảnh sang văn bản:
      1️⃣ Tiền xử lý + chạy Tesseract
      2️⃣ Nếu kết quả rỗng/yếu → gọi Gemini (Google AI Studio)
    """
    try:
        processed_path = _preprocess_for_ocr(image_path)
        pil_proc = Image.open(processed_path)

        # ---- TESSERACT ----
        tess_text = _tesseract_try_all(pil_proc, lang="vie+eng")
        tess_score = _text_ratio(tess_text)

        # Nếu đọc được kha khá → dùng Tesseract luôn
        if tess_score >= 0.55 and tess_text.strip():
            return {"success": True, "text": tess_text}

        # ---- GEMINI FALLBACK ----
        if _gemini_available and os.environ.get("GEMINI_API_KEY"):
            try:
                pil_orig = Image.open(image_path)
            except Exception:
                pil_orig = pil_proc
            gem_text = _gemini_ocr_pil(pil_orig)
            if gem_text.strip():
                return {"success": True, "text": gem_text}

        # ---- Không ra kết quả ----
        msg = "Không phát hiện được chữ trong ảnh."
        if not _gemini_available:
            msg += " (Chưa cài `google-genai`.)"
        elif not os.environ.get("GEMINI_API_KEY"):
            msg += " (Chưa cấu hình GEMINI_API_KEY.)"
        return {"success": False, "message": msg}

    except Exception as e:
        return {"success": False, "message": f"Lỗi xử lý ảnh: {e}"}
