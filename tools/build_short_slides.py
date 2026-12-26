"""Builds the 12-slide deck for a 5-7 minute talk from the full deck; speaker notes come from Ելույթ_կարճ_HY.md.

    <python with python-pptx, pymupdf, pillow> tools/build_short_slides.py
"""
import io
import re
from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw
from pptx import Presentation

FOLDER = Path(__file__).resolve().parents[1] / 'deliverables'
FULL, SHORT = FOLDER / 'Պաշտպանություն_սլայդներ', FOLDER / 'Պաշտպանություն_սլայդներ_կարճ'
KEEP = [1, 2, 3, 4, 5, 8, 9, 12, 15, 16, 17, 19]
COMPARISON = 8                       # its block about political claims is removed: slide 12 of the full deck covers them
BLOCK = (.055, .705, .97, .85)       # left, top, right, bottom as shares of the slide


def notes():
    parts = re.split(r'^## .*$', (FOLDER / 'Ելույթ_կարճ_HY.md').read_text(), flags=re.M)[1:]
    return ['\n'.join(line for line in part.strip().splitlines() if line and not line.startswith('*')) for part in parts]


def scaled(width, height):
    return [share * side for share, side in zip(BLOCK, (width, height, width, height))]


def main():
    texts = notes()
    assert len(texts) == len(KEEP)
    deck = Presentation(f'{FULL}.pptx')
    slides, ids = list(deck.slides), deck.slides._sldIdLst
    picture = slides[COMPARISON - 1].shapes[0]
    image = Image.open(io.BytesIO(picture.image.blob)).convert('RGB')
    background = image.getpixel((5, int(image.height * .5)))
    ImageDraw.Draw(image).rectangle(scaled(*image.size), fill=background)
    buffer = io.BytesIO()
    image.save(buffer, 'PNG')
    slides[COMPARISON - 1].part.related_part(picture._element.blip_rId)._blob = buffer.getvalue()
    for number, entry in reversed(list(enumerate(list(ids), 1))):
        if number not in KEEP:
            deck.part.drop_rel(entry.rId)
            ids.remove(entry)
    for slide, text in zip(deck.slides, texts):
        slide.notes_slide.notes_text_frame.text = text
    deck.save(f'{SHORT}.pptx')

    pdf = pymupdf.open(f'{FULL}.pdf')
    page = pdf[COMPARISON - 1]
    page.add_redact_annot(pymupdf.Rect(*scaled(page.rect.width, page.rect.height)), fill=[c / 255 for c in background])
    page.apply_redactions()
    pdf.select([n - 1 for n in KEEP])
    pdf.save(f'{SHORT}.pdf', garbage=4, deflate=True)


if __name__ == '__main__':
    main()
