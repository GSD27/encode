import numpy as np
from PIL import Image
import os
import sys

def get_grayscale(image):
    import cv2
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def remove_noise(image):
    import cv2
    return cv2.bilateralFilter(image, 9, 75, 75)

def thresholding(image):
    import cv2
    return cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

def sharpen(image):
    import cv2
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    return cv2.filter2D(image, -1, kernel)

def preprocess_for_ocr(img):
    """Accurate OCR preprocessing pipeline"""
    gray = get_grayscale(img)
    denoised = remove_noise(gray)
    sharpened = sharpen(denoised)
    thresh = thresholding(sharpened)
    return thresh

def extract_text(path):
    import cv2
    import pytesseract
    
    # Windows-specific Tesseract path configuration
    if sys.platform == "win32":
        tesseract_paths = [
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Users\\' + os.getlogin() + r'\AppData\Local\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe'
        ]
        for t_path in tesseract_paths:
            if os.path.exists(t_path):
                pytesseract.pytesseract.tesseract_cmd = t_path
                break
    
    try:
        # Read image
        img = cv2.imread(path)
        if img is None:
            raise ValueError("Image could not be read. Please ensure it is a valid JPG/PNG.")
        
        # Scaling for better OCR
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        
        # Preprocess
        processed = preprocess_for_ocr(img)
        
        configs = [
            r'--oem 3 --psm 6',
            r'--oem 3 --psm 3',
            r'--oem 3 --psm 11'
        ]
        
        results = []
        for config in configs:
            text = pytesseract.image_to_string(processed, config=config)
            if text.strip():
                results.append(text.strip())
        
        all_text = "\n".join(results)
        lines = [line.strip() for line in all_text.split('\n') if len(line.strip()) > 3]
        unique_lines = []
        for line in lines:
            if line not in unique_lines and not any(other in line for other in unique_lines):
                unique_lines.append(line)
        
        final_text = ' '.join(unique_lines)
        if not final_text or len(final_text) < 5:
            return "No clear ingredient text detected. Please try a more focused image."
            
        return final_text
        
    except Exception as e:
        return f"OCR Accuracy Error: {str(e)}"
