from fastapi import FastAPI, File, UploadFile
import cv2
import pytesseract
import re
import numpy as np

app = FastAPI()

def ocr_area(image):
    _, th = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY)
    return pytesseract.image_to_string(th, lang="por").strip()

def extract_price(txt):
    m = re.search(r"(\d+,\d+)", txt)
    return m.group(1) if m else None

def extract_min_quantity(txt):
    m = re.search(r"(\d+)\s*(?:un|unid|unidade|unidades)", txt, re.IGNORECASE)
    return int(m.group(1)) if m else None

@app.post("/extract")
async def extract_data(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    product_img = gray[0:50, 0:500]
    wholesale_img = gray[80:180, 0:240]
    card_img = gray[80:180, 260:500]
    retail_img = gray[200:300, 0:240]

    product_txt = ocr_area(product_img)
    wholesale_txt = ocr_area(wholesale_img)
    card_txt = ocr_area(card_img)
    retail_txt = ocr_area(retail_img)

    data = {
        "product": product_txt,
        "wholesale_price": extract_price(wholesale_txt),
        "min_wholesale_quantity": extract_min_quantity(wholesale_txt),
        "card_price": extract_price(card_txt),
        "retail_price": extract_price(retail_txt)
    }

    return data
