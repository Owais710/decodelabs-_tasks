import cv2
import pytesseract
from pytesseract import Output

IMAGE_PATH = "invoice_sample.png"
PREPROCESSED_PATH = "invoice_preprocessed.png"
CONFIDENCE_THRESHOLD = 80          # The 80% Gate, on Tesseract's 0-100 scale
PSM_MODE = 6                       # Single uniform block of text


def preprocess(image):
    """
    Step 2 - Pre-Processing.
    Raw visual data is cluttered with shadows, noise, and uneven lighting.
    This collapses it to clean, high-contrast black-and-white text.
    """
    # Step 1: Grayscale - collapse the 3-channel RGB matrix into 1 channel,
    # removing distracting color data Tesseract doesn't need.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 2: Gaussian Blur - smooth out sensor/scan noise before we make
    # a hard black/white decision, so we don't threshold the noise itself.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 3: Adaptive Thresholding (Otsu's Method) - force every pixel to
    # commit to pure black or white. Otsu automatically computes the
    # cutoff intensity instead of us guessing a fixed number.
    _, thresholded = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return thresholded


def run_ocr(processed_image, psm: int = PSM_MODE):
    """
    Step 3 - the OCR pass itself, plus per-word confidence scores.
    pytesseract.image_to_data gives us both the text AND how confident
    the model is about each individual word (0-100).
    """
    config = f"--psm {psm}"
    data = pytesseract.image_to_data(
        processed_image, config=config, output_type=Output.DICT
    )
    return data


def apply_confidence_gate(data: dict, threshold: int = CONFIDENCE_THRESHOLD):
    """
    Step 3 (continued) - Accuracy Benchmarking.
    Keep only words the model is at least `threshold`% confident about;
    everything else is dropped rather than silently trusted.
    """
    kept, dropped = [], []
    for text, conf in zip(data["text"], data["conf"]):
        text = text.strip()
        if not text:
            continue
        conf = int(conf)
        if conf >= threshold:
            kept.append((text, conf))
        else:
            dropped.append((text, conf))
    return kept, dropped


def main():
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        raise FileNotFoundError(f"Could not read {IMAGE_PATH}")

    processed = preprocess(image)
    cv2.imwrite(PREPROCESSED_PATH, processed)
    print(f"Pre-processed image saved to {PREPROCESSED_PATH}")

    data = run_ocr(processed)
    kept, dropped = apply_confidence_gate(data)

    # Step 4 - Visual Confirmation: display the output clearly
    full_text = " ".join(word for word, _ in kept)
    print(f"\nExtracted text (>= {CONFIDENCE_THRESHOLD}% confidence):\n")
    print(full_text)

    print(f"\n{len(kept)} word(s) passed the {CONFIDENCE_THRESHOLD}% gate:")
    for word, conf in kept:
        print(f"  - '{word}'  confidence={conf}%")

    if dropped:
        print(f"\n{len(dropped)} word(s) dropped (below threshold):")
        for word, conf in dropped:
            print(f"  - '{word}'  confidence={conf}%")

    avg_conf = sum(c for _, c in kept) / len(kept) if kept else 0
    print(f"\nAverage confidence of kept words: {avg_conf:.1f}%")


if __name__ == "__main__":
    main()
