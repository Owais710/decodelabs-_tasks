# Project 4: Image or Text Recognition — OCR Path

Optical Character Recognition pipeline using `pytesseract` (Google's
Tesseract engine), built to satisfy the briefing's "Gatekeeper Rule":
error-free library integration, demonstrable pre-processing, an 80%
minimum confidence gate, and clear visual output — not just a bare demo.

This is one of two valid paths the assignment allows (OCR or Object
Detection); only one is required, and this repo contains the OCR path.
Reads `invoice_sample.png`, writes the pre-processed intermediate image to
`invoice_preprocessed.png`, and prints the extracted text with per-word
confidence scores.

## How It Works (IPO Pipeline)

1. **Input** — load the raw image.
2. **Process**
   - Grayscale conversion (drop color data Tesseract doesn't need)
   - Gaussian blur (smooth noise before making a hard black/white call)
   - Otsu adaptive thresholding (auto-computed black/white cutoff, no
     hardcoded number)
   - Tesseract OCR (`--psm 6`, single uniform block of text) via
     `pytesseract.image_to_data`, which returns a confidence score per word
3. **Output** — words below 80% confidence are dropped rather than trusted;
   the rest are printed as the final extracted text.

## Actual Results

```
Extracted text (>= 80% confidence):
INVOICE #0042 Oate: 2026-08-11 Server Rack Unit Quantity: 3
Unit Price: $499.00 Total: $1497.00

14 word(s) passed the 80% gate (avg. confidence 95.2%)
1 word(s) dropped: 'Item:' (confidence=56%)
```

Note "Date:" misread as "Oate:" but still scored 91% — confidence measures
the model's certainty about its own read, not ground-truth correctness.
"Item:" was correctly dropped at 56%, proving the confidence gate performs
real filtering rather than just being decorative.


