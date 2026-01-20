"""
AI PDF Editor - Multi-feature CLI using Groq LLM + pypdf + reportlab.

Requirements:
    pip install groq pypdf reportlab pillow

Usage:
    - Put this file in the same folder as input.pdf (or supply paths)
    - Set your GROQ_API_KEY in the script or as an environment variable
    - Run: python ai_pdf_agent_menu.py
"""

import os
import tempfile
import sys
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from groq import Groq
from PIL import Image
import pdfplumber

import json
from pathlib import Path

def get_groq_key():
    # 1) Try environment variable
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key

    # 2) Try local config.json next to the EXE or script
    cfg = Path("config.json")   # stored beside exe
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            if data.get("GROQ_API_KEY"):
                return data["GROQ_API_KEY"]
        except:
            pass

    # 3) Ask user once and save it
    key = input("Enter your GROQ API key: ").strip()
    cfg.write_text(json.dumps({"GROQ_API_KEY": key}), encoding="utf-8")
    return key

client = Groq(api_key=get_groq_key())

# Recommended model (current, small/fast)
GROQ_MODEL = "llama-3.1-8b-instant"

# Page layout settings for generated pages
PAGE_WIDTH, PAGE_HEIGHT = letter
LEFT_MARGIN = 50
TOP_MARGIN = PAGE_HEIGHT - 50
LINE_HEIGHT = 14
FONT_NAME = "Helvetica"
FONT_SIZE = 12



def ask_llm(prompt, max_tokens=400, temperature=0.7):
    """Ask Groq LLM. Returns the assistant text or raises Exception."""
    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"LLM request failed: {e}")


# ---------- PDF helpers ----------
def extract_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    text_parts = []
    for i, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        text_parts.append(f"--- PAGE {i} ---\n{page_text}\n")
    return "\n".join(text_parts)


def write_text_to_pdf(text, output_path):
    """Simple PDF writer using ReportLab. Breaks lines and pages when needed."""
    c = canvas.Canvas(output_path, pagesize=letter)
    c.setFont(FONT_NAME, FONT_SIZE)
    x = LEFT_MARGIN
    y = TOP_MARGIN
    for paragraph in text.split("\n\n"):
        for line in paragraph.split("\n"):
            words = line.split(" ")
            cur_line = ""
            for w in words:
                test_line = (cur_line + " " + w).strip()
                if c.stringWidth(test_line, FONT_NAME, FONT_SIZE) > PAGE_WIDTH - 2 * LEFT_MARGIN:
                    c.drawString(x, y, cur_line)
                    y -= LINE_HEIGHT
                    cur_line = w
                else:
                    cur_line = test_line
            if cur_line:
                c.drawString(x, y, cur_line)
                y -= LINE_HEIGHT
            # blank line after paragraph
        y -= LINE_HEIGHT
        if y < 50:
            c.showPage()
            c.setFont(FONT_NAME, FONT_SIZE)
            y = TOP_MARGIN
    c.save()


def merge_pdf_pages(original_pdf_path, pages_to_insert_paths, insert_index=None, output_path="edited.pdf"):
    """
    Merge original PDF with additional generated PDF pages.
    - pages_to_insert_paths: list of paths to PDFs (each may contain 1+ pages)
    - insert_index: page index (0-based) after which to insert; if None append at end
    """
    reader = PdfReader(original_pdf_path)
    writer = PdfWriter()

    total_pages = len(reader.pages)
    # add pages before insert_index (or all if append)
    if insert_index is None:
        # append original then new pages
        for p in reader.pages:
            writer.add_page(p)
    else:
        for i in range(min(insert_index + 1, total_pages)):
            writer.add_page(reader.pages[i])
    # add new pages from provided pdfs
    for path in pages_to_insert_paths:
        r = PdfReader(path)
        for p in r.pages:
            writer.add_page(p)
    # if inserted in middle, add remaining original pages
    if insert_index is not None:
        for i in range(insert_index + 1, total_pages):
            writer.add_page(reader.pages[i])

    # write out
    with open(output_path, "wb") as f:
        writer.write(f)
    return output_path


# ---------- Actions ----------
def append_ai_content(original_pdf, instruction):
    original_text = extract_pdf_text(original_pdf)
    prompt = f"Existing PDF text:\n{original_text}\n\nInstruction: {instruction}\n\nReturn only the new content to append."
    new_content = ask_llm(prompt)
    combined_text = original_text + "\n\n--- AI ADDED CONTENT ---\n\n" + new_content
    write_text_to_pdf(combined_text, "edited.pdf")
    print("Saved edited.pdf (appended AI content).")


def add_new_page_ai(original_pdf, instruction):
    prompt = f"Instruction: {instruction}\nReturn content suitable for a single PDF page (short paragraphs)."
    new_content = ask_llm(prompt)
    # make a temporary pdf page with content
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp.close()
    write_text_to_pdf(new_content, tmp.name)
    merge_pdf_pages(original_pdf, [tmp.name], insert_index=None, output_path="edited.pdf")
    os.unlink(tmp.name)
    print("Saved edited.pdf (new AI page appended).")


def insert_after_page_ai(original_pdf, page_number_1based, instruction):
    # insert new page after page_number_1based
    prompt = f"Instruction: {instruction}\nReturn content suitable for a single PDF page."
    new_content = ask_llm(prompt)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp.close()
    write_text_to_pdf(new_content, tmp.name)
    insert_index = page_number_1based - 1
    merge_pdf_pages(original_pdf, [tmp.name], insert_index=insert_index, output_path="edited.pdf")
    os.unlink(tmp.name)
    print(f"Saved edited.pdf (AI page inserted after page {page_number_1based}).")


def replace_text_rebuild(original_pdf, replace_instruction):
    """Ask the LLM to rewrite the whole PDF (or perform replacements) and rebuild PDF."""
    original_text = extract_pdf_text(original_pdf)
    # instruct model to return full rewritten text
    prompt = (
        f"Existing PDF text:\n{original_text}\n\nInstruction: {replace_instruction}\n\n"
        "Return the full rewritten PDF text. Do not include meta comments."
    )
    new_full_text = ask_llm(prompt, max_tokens=1500)
    write_text_to_pdf(new_full_text, "edited.pdf")
    print("Saved edited.pdf (PDF rebuilt with LLM rewrite).")


def delete_exact_text(original_pdf, text_to_delete):
    original_text = extract_pdf_text(original_pdf)
    new_text = original_text.replace(text_to_delete, "")
    write_text_to_pdf(new_text, "edited.pdf")
    print("Saved edited.pdf (deleted exact matches).")


def summarize_and_append(original_pdf):
    original_text = extract_pdf_text(original_pdf)
    prompt = f"Summarize the following text in a concise paragraph:\n\n{original_text}"
    summary = ask_llm(prompt, max_tokens=300)
    combined_text = original_text + "\n\n--- SUMMARY ---\n\n" + summary
    write_text_to_pdf(combined_text, "edited.pdf")
    print("Saved edited.pdf (summary appended).")


def fix_grammar(original_pdf):
    original_text = extract_pdf_text(original_pdf)
    prompt = f"Correct grammar and improve clarity of the following text while preserving meaning:\n\n{original_text}"
    corrected = ask_llm(prompt, max_tokens=1500)
    write_text_to_pdf(corrected, "edited.pdf")
    print("Saved edited.pdf (grammar-fixed PDF).")


def add_image_new_page(original_pdf, image_path, caption=None):
    # create a PDF with the image centered
    img = Image.open(image_path)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp.close()
    c = canvas.Canvas(tmp.name, pagesize=letter)
    # scale image to fit page
    max_w = PAGE_WIDTH - 2 * LEFT_MARGIN
    max_h = PAGE_HEIGHT - 2 * LEFT_MARGIN
    iw, ih = img.size
    scale = min(max_w / iw, max_h / ih, 1.0)
    new_w = iw * scale
    new_h = ih * scale
    x = (PAGE_WIDTH - new_w) / 2
    y = (PAGE_HEIGHT - new_h) / 2
    c.drawImage(image_path, x, y, width=new_w, height=new_h)
    if caption:
        c.setFont(FONT_NAME, 10)
        c.drawString(LEFT_MARGIN, 30, caption)
    c.save()
    merge_pdf_pages(original_pdf, [tmp.name], insert_index=None, output_path="edited.pdf")
    os.unlink(tmp.name)
    print("Saved edited.pdf (image added as new page).")


def export_text(original_pdf, out_txt="extracted.txt"):
    t = extract_pdf_text(original_pdf)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(t)
    print(f"Extracted text exported to {out_txt}")

# ---------- ADVANCED LAYOUT-PRESERVING EDIT ----------
def replace_text_preserve_layout_multi(original_pdf, target_text, replacement_text, output_path="edited.pdf"):
    import pdfplumber
    from reportlab.pdfgen import canvas
    from pypdf import PdfReader, PdfWriter
    import uuid, os

    reader = PdfReader(original_pdf)
    writer = PdfWriter()
    overlay_files = []

    with pdfplumber.open(original_pdf) as pdf:
        for page_index, page in enumerate(pdf.pages):
            chars = page.chars
            if not chars:
                writer.add_page(reader.pages[page_index])
                continue

            full_text = "".join(c["text"] for c in chars)
            occurrences = []
            start = 0

            while True:
                pos = full_text.find(target_text, start)
                if pos == -1:
                    break
                occurrences.append(pos)
                start = pos + len(target_text)

            if not occurrences:
                writer.add_page(reader.pages[page_index])
                continue

            page_width = page.width
            page_height = page.height

            tmp_overlay = f"overlay_{uuid.uuid4().hex}.pdf"
            overlay_files.append(tmp_overlay)
            c = canvas.Canvas(tmp_overlay, pagesize=(page_width, page_height))

            for occ in occurrences:
                slice_chars = chars[occ: occ + len(target_text)]
                if not slice_chars:
                    continue

                x0 = min(c2["x0"] for c2 in slice_chars)
                x1 = max(c2["x1"] for c2 in slice_chars)
                top = min(c2["top"] for c2 in slice_chars)
                bottom = max(c2["bottom"] for c2 in slice_chars)

                rect_width = x1 - x0
                rect_height = bottom - top
                y_from_bottom = page_height - bottom

                # White rectangle
                c.saveState()
                c.setFillColorRGB(1, 1, 1)
                c.rect(x0, y_from_bottom, rect_width, rect_height, fill=1, stroke=0)
                c.restoreState()

                # Fit replacement text
                font_name = "Helvetica"
                font_size = 12
                c.setFont(font_name, font_size)
                while c.stringWidth(replacement_text, font_name, font_size) > rect_width and font_size > 6:
                    font_size -= 1
                    c.setFont(font_name, font_size)

                text_y = y_from_bottom + (rect_height - font_size) / 2
                c.drawString(x0, text_y, replacement_text)

            c.showPage()
            c.save()

            overlay_reader = PdfReader(tmp_overlay)
            page_obj = reader.pages[page_index]
            page_obj.merge_page(overlay_reader.pages[0])
            writer.add_page(page_obj)

    with open(output_path, "wb") as f:
        writer.write(f)

    for f in overlay_files:
        try:
            os.remove(f)
        except:
            pass

    return output_path
# ---------- NEW PDF TOOLS ----------
def remove_page(pdf_path, page_num, output="edited.pdf"):
    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    index = page_num - 1
    for i, page in enumerate(reader.pages):
        if i != index:
            writer.add_page(page)
    with open(output, "wb") as f:
        writer.write(f)
    return output


def reorder_pages(pdf_path, new_order, output="edited.pdf"):
    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    for n in new_order:
        writer.add_page(reader.pages[n - 1])
    with open(output, "wb") as f:
        writer.write(f)
    return output


def merge_pdfs(pdf1, pdf2, output="merged.pdf"):
    writer = PdfWriter()
    for p in (pdf1, pdf2):
        r = PdfReader(p)
        for page in r.pages:
            writer.add_page(page)
    with open(output, "wb") as f:
        writer.write(f)
    return output


def split_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    outputs = []
    for i, page in enumerate(reader.pages):
        writer = PdfWriter()
        writer.add_page(page)
        out = f"page_{i+1}.pdf"
        with open(out, "wb") as f:
            writer.write(f)
        outputs.append(out)
    return outputs
# ---------- AI EXTRA FEATURES ----------
def translate_pdf(pdf_path, language, output="translated.pdf"):
    original = extract_pdf_text(pdf_path)
    prompt = f"Translate this to {language}:\n\n{original}"
    translated = ask_llm(prompt, max_tokens=1500)
    write_text_to_pdf(translated, output)
    return output


def bullet_pointify(pdf_path, output="bullets.pdf"):
    original = extract_pdf_text(pdf_path)
    prompt = f"Convert this into clear bullet points:\n\n{original}"
    bullets = ask_llm(prompt)
    write_text_to_pdf(bullets, output)
    return output


def rewrite_in_style(pdf_path, style, output="styled.pdf"):
    original = extract_pdf_text(pdf_path)
    prompt = f"Rewrite this in the style of {style}:\n\n{original}"
    styled = ask_llm(prompt, max_tokens=1500)
    write_text_to_pdf(styled, output)
    return output


def summary_key_points(pdf_path, output="summary.pdf"):
    original = extract_pdf_text(pdf_path)
    prompt = "Summarize this and list 5 key points:\n\n" + original
    result = ask_llm(prompt)
    write_text_to_pdf(result, output)
    return output

# ---------- CLI ----------
def print_menu():
    menu = """
AI PDF Editor - Menu
1) Append AI content at end
2) Add a new AI-generated page
3) Insert AI page after a specific page
4) Replace / Rewrite entire PDF (LLM)
5) Delete exact text (simple)
6) Summarize PDF and append
7) Fix grammar (LLM rewrite)
8) Add an image as a new page
9) Export extracted text to .txt
10) More Tools (Advanced)
11) Save & Exit
"""
    print(menu)

def print_more_tools_menu():
    menu = """
More Tools:
a) Layout-Preserving Replace (multi-occurrence)
b) Remove a page
c) Reorder pages
d) Split PDF into single pages
e) Merge two PDFs
f) Translate PDF
g) Convert PDF to bullet points
h) Rewrite in a specific style
i) Summary + Key Points
x) Back to main menu
"""
    print(menu)
def handle_more_tools(pdf_path):
    while True:
        print_more_tools_menu()
        ch = input("Choose option: ").strip().lower()

        try:
            if ch == "a":
                target = input("Text to replace: ")
                repl = input("Replacement: ")
                replace_text_preserve_layout_multi(pdf_path, target, repl, "edited.pdf")
                print("Saved edited.pdf with layout-preserving replacement.")

            elif ch == "b":
                p = int(input("Page number to remove (1-based): "))
                remove_page(pdf_path, p, "edited.pdf")
                print("Saved edited.pdf (page removed).")

            elif ch == "c":
                raw = input("Enter new order (e.g. 3,1,2): ")
                order = [int(x) for x in raw.split(",")]
                reorder_pages(pdf_path, order, "edited.pdf")
                print("Saved edited.pdf (pages reordered).")

            elif ch == "d":
                parts = split_pdf(pdf_path)
                print("Split created:", parts)

            elif ch == "e":
                second = input("Path of second PDF: ")
                merge_pdfs(pdf_path, second, "merged.pdf")
                print("Saved merged.pdf")

            elif ch == "f":
                lang = input("Translate to which language? ")
                translate_pdf(pdf_path, lang, "translated.pdf")
                print("Saved translated.pdf")

            elif ch == "g":
                bullet_pointify(pdf_path, "bullets.pdf")
                print("Saved bullets.pdf")

            elif ch == "h":
                style = input("Rewrite in what style? (e.g. professional, casual): ")
                rewrite_in_style(pdf_path, style, "styled.pdf")
                print("Saved styled.pdf")

            elif ch == "i":
                summary_key_points(pdf_path, "summary.pdf")
                print("Saved summary.pdf")

            elif ch == "x":
                break

            else:
                print("Invalid option.")

        except Exception as e:
            print("Error:", e)

def process_user_instruction(pdf_path, instruction):
    """
    Natural language → structured plan → execute tools.
    """
    system_prompt = """
You are an AI PDF Editing Agent. 
You convert user instructions into actionable JSON.
Supported tools:

1. append_content(text)
2. add_new_page(text)
3. insert_page_after(page, text)
4. rewrite_pdf(instruction)
5. delete_exact(text)
6. summarize()
7. fix_grammar()
8. add_image(path, caption)
9. export_text()
10. replace_layout(target, replacement)
11. remove_page(page)
12. reorder_pages(order_list)
13. split_pdf()
14. merge_pdf(pdf_path)
15. translate(language)
16. bullet_points()
17. rewrite_style(style)
18. summary_keypoints()

Return ONLY valid JSON:
{
  "actions": [
    {"tool": "tool_name", "params": {...}},
    ...
  ]
}
"""

    prompt = f"User instruction:\n{instruction}\n\nConvert this into an action plan."

    plan_str = ask_llm(system_prompt + "\n" + prompt, max_tokens=800)
    
    import json
    try:
        plan = json.loads(plan_str)
    except:
        raise ValueError("LLM returned invalid JSON:\n" + plan_str)

    # Execute the actions
    for action in plan["actions"]:
        tool = action["tool"]
        params = action.get("params", {})

        print(f"🛠️ Running tool: {tool} params={params}")

        if tool == "append_content":
            append_ai_content(pdf_path, params["text"])

        elif tool == "add_new_page":
            add_new_page_ai(pdf_path, params["text"])

        elif tool == "insert_page_after":
            insert_after_page_ai(pdf_path, params["page"], params["text"])

        elif tool == "rewrite_pdf":
            replace_text_rebuild(pdf_path, params["instruction"])

        elif tool == "delete_exact":
            delete_exact_text(pdf_path, params["text"])

        elif tool == "summarize":
            summarize_and_append(pdf_path)

        elif tool == "fix_grammar":
            fix_grammar(pdf_path)

        elif tool == "replace_layout":
            replace_text_preserve_layout_multi(
                pdf_path, params["target"], params["replacement"]
            )

        elif tool == "remove_page":
            remove_page(pdf_path, params["page"])

        elif tool == "reorder_pages":
            reorder_pages(pdf_path, params["order"])

        elif tool == "split_pdf":
            split_pdf(pdf_path)

        elif tool == "merge_pdf":
            merge_pdfs(pdf_path, params["pdf"])

        elif tool == "translate":
            translate_pdf(pdf_path, params["language"])

        elif tool == "bullet_points":
            bullet_pointify(pdf_path)

        elif tool == "rewrite_style":
            rewrite_in_style(pdf_path, params["style"])

        elif tool == "summary_keypoints":
            summary_key_points(pdf_path)

        else:
            print("❌ Unknown tool:", tool)

    print("🎉 Finished processing! Output saved as edited.pdf")
def main():
    print("AI PDF Agent — Natural Language Mode")
    default_pdf = "input.pdf"
    pdf_path = input(f"PDF path (default: {default_pdf}): ").strip() or default_pdf

    while True:
        instruction = input("\nWhat would you like to do? (type 'exit' to quit)\n> ").strip()
        if instruction.lower() == "exit":
            break

        process_user_instruction(pdf_path, instruction)


if __name__ == "__main__":
    main()

