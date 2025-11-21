"""
Backend Agent using Google Gemini + Function Calling
All extraction logic, OCR, PPT creation, memory handled here.
"""

import os
import re
import tempfile
import easyocr
import fitz
import openpyxl
import cv2
import numpy as np
from pptx import Presentation

# Google Vertex AI SDK
import vertexai
from vertexai.generative_models import (
    GenerativeModel,
    FunctionDeclaration,
    Tool,
)

# ---------- ENV + INITIALIZATION ----------
PROJECT_ID = os.getenv("GOOGLE_PROJECT_ID")
LOCATION = os.getenv("GOOGLE_LOCATION", "us-central1")
vertexai.init(project=PROJECT_ID, location=LOCATION)

MODEL = None


# ---------- MEMORY STORE ----------
class InMemoryStore:
    def __init__(self):
        self.store = {}

    def put(self, namespace, key, value):
        if namespace not in self.store:
            self.store[namespace] = {}
        self.store[namespace][key] = value

    def get(self, namespace, key):
        return self.store.get(namespace, {}).get(key, None)


memory_store = InMemoryStore()
recent_extraction = {}
TEMP_FILE = None


# ---------- MODEL SELECTOR ----------
def choose_model(model_name):
    global MODEL
    MODEL = GenerativeModel(model_name)


# ---------- TOOLS ----------
def easyocr_tool(image_path: str):
    reader = easyocr.Reader(["en"])
    result = reader.readtext(image_path)
    extracted = "\n".join([r[1] for r in result])
    memory_store.put("image_data", "image", extracted)
    recent_extraction.update({"namespace": "image_data", "key": "image"})
    return extracted


def pdfextraction_tool(pdf_path: str):
    doc = fitz.open(pdf_path)
    text = "".join([doc.load_page(i).get_text() for i in range(doc.page_count)])
    memory_store.put("pdf_data", "pdf", text)
    recent_extraction.update({"namespace": "pdf_data", "key": "pdf"})
    return text


def excelextraction_tool(excel_path: str):
    workbook = openpyxl.load_workbook(excel_path)
    sheet = workbook.active
    rows = []
    for row in sheet.iter_rows(values_only=True):
        clean = [c for c in row if c is not None]
        if clean:
            rows.append(clean)
    memory_store.put("excel_data", "excel", rows)
    recent_extraction.update({"namespace": "excel_data", "key": "excel"})
    return rows


def retrieve_previous_data_tool(question: str):
    if not recent_extraction:
        return "No file extracted yet."
    return memory_store.get(recent_extraction["namespace"], recent_extraction["key"])


def extracted_content_response_tool(question: str):
    if not recent_extraction:
        return "No file extracted yet."

    context = memory_store.get(recent_extraction["namespace"], recent_extraction["key"])

    prompt = f"""
Answer strictly based on this context.
If unsure, reply "Unsure about answer".

Context:
{context}

Question: {question}
"""

    response = MODEL.generate_content(prompt)
    return response.text


def ppt_making_tool(question: str):
    global TEMP_FILE
    if not recent_extraction:
        return "No file extracted yet."

    context = memory_store.get(recent_extraction["namespace"], recent_extraction["key"])

    prompt = f"""
Create a 5-slide PPT with Title and Text only.
Format:
Slide 1:
Title: ...
Text: ...
"""

    response = MODEL.generate_content(prompt).text

    # Extract slide structure
    matches = re.findall(r"Title:\s*(.*?)\s*Text:\s*(.*?)(?=Slide|\Z)", response, re.DOTALL)

    prs = Presentation()
    for title, text in matches:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title.strip()
        slide.placeholders[1].text = text.strip()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pptx") as f:
        TEMP_FILE = f.name
        prs.save(TEMP_FILE)

    return response + "\n\nPPT ready for download."


def image_clarity_tool(image_path: str):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    contrast = gray.std()
    clarity = sharp * contrast
    sobel = np.mean(
        np.sqrt(
            cv2.Sobel(gray, 1, 0, 5)**2 +
            cv2.Sobel(gray, 0, 1, 5)**2
        )
    )
    result = "Good Quality Image" if sharp > 2000 and clarity > 100000 else "Bad Quality Image"
    return {
        "Sharpness": sharp,
        "Clarity": clarity,
        "Resolution": sobel,
        "Result": result,
    }


def return_temp_file():
    return TEMP_FILE


# ---------- GEMINI FUNCTION DECLARATIONS ----------
FUNCTIONS = [
    FunctionDeclaration(
        name="easyocr_tool",
        description="Extract text from an image",
        parameters={"type": "object", "properties": {"image_path": {"type": "string"}}},
    ),
    FunctionDeclaration(
        name="pdfextraction_tool",
        description="Extract text from pdf",
        parameters={"type": "object", "properties": {"pdf_path": {"type": "string"}}},
    ),
    FunctionDeclaration(
        name="excelextraction_tool",
        description="Extract data from excel",
        parameters={"type": "object", "properties": {"excel_path": {"type": "string"}}},
    ),
    FunctionDeclaration(
        name="retrieve_previous_data_tool",
        description="Return last extracted content",
        parameters={"type": "object", "properties": {"question": {"type": "string"}}},
    ),
    FunctionDeclaration(
        name="extracted_content_response_tool",
        description="Answer from extracted content",
        parameters={"type": "object", "properties": {"question": {"type": "string"}}},
    ),
    FunctionDeclaration(
        name="ppt_making_tool",
        description="Create PPT",
        parameters={"type": "object", "properties": {"question": {"type": "string"}}},
    ),
    FunctionDeclaration(
        name="image_clarity_tool",
        description="Check image clarity",
        parameters={"type": "object", "properties": {"image_path": {"type": "string"}}},
    ),
]


# ---------- AGENT CALL ----------
def call_agent(prompt: str, selected_model="gemini-1.5-flash"):
    choose_model(selected_model)

    response = MODEL.generate_content(
        [prompt],
        tools=[Tool(function_declarations=FUNCTIONS)],
        tool_config={"enable_function_calling": True},
    )

    fc = response.candidates[0].content.parts[0].function_call

    if fc:
        fn_name = fc.name
        args = dict(fc.args)
        return globals()[fn_name](**args)

    return response.text

