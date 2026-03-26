"""
================================================================
 SHRIMP VLM BENCHMARK - Script 1: benchmark.py
 Perbandingan Vision-Language Models untuk Deteksi Penyakit Udang
 
 Models: Claude, Gemini, DeepSeek (+ LLaVA opsional)
 Prompt levels: Zero-shot, Domain-guided, Few-shot CoT
 Repetisi: 3x per gambar per model per level
 
 Cara pakai:
   1. Buat file .env dengan API keys (lihat README)
   2. pip install anthropic google-genai openai datasets Pillow python-dotenv
   3. python benchmark.py
================================================================
"""

import anthropic
import base64
import csv
import json
import os
import sys
import time
import random
import argparse
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from PIL import Image
import io

load_dotenv()

# ═══════════════════════════════════════════════════════════════
# KONFIGURASI
# ═══════════════════════════════════════════════════════════════

MODELS = {
    "claude": {
        "provider": "anthropic",
        "model_id": "claude-sonnet-4-5-20250929",
        "display_name": "Claude Sonnet 4.5",
    },
    "gemini": {
        "provider": "google",
        "model_id": "gemini-2.0-flash",
        "display_name": "Gemini 2.0 Flash",
    },
    "deepseek": {
        "provider": "deepseek",
        "model_id": "deepseek-chat",
        "display_name": "DeepSeek-V3",
    },
}

DISEASE_CLASSES = ["Healthy", "Black Gill", "WSSV", "BG_WSSV"]

SAMPLES_PER_CLASS = 50  # 50 per kelas x 4 kelas = 200 gambar
REPETITIONS = 3
DELAY_BETWEEN_REQUESTS = 1.0  # detik

# ═══════════════════════════════════════════════════════════════
# PROMPT FRAMEWORK: "ShrimpCoT" (3 level)
# ═══════════════════════════════════════════════════════════════

PROMPT_LEVEL_1_ZEROSHOT = """Analyze this shrimp image. Classify the shrimp's health condition into exactly ONE of these categories:
- Healthy
- Black Gill
- WSSV
- BG_WSSV

Respond with ONLY a valid JSON object, no other text:
{"classification": "<category>", "confidence": "<high|medium|low>", "reasoning": "<brief explanation in 1-2 sentences>"}"""

PROMPT_LEVEL_2_DOMAIN_GUIDED = """You are an expert shrimp pathologist specializing in Penaeus vannamei diseases. 

Disease identification guide:
- Healthy: Clear/transparent shell, bright eyes, normal coloring (grey-green/blue-grey), intact appendages
- Black Gill (BG): Darkened/blackened gills, may have brownish discoloration on gill area, shell may appear darker
- White Spot Syndrome Virus (WSSV): White spots (0.5-2mm) on inner shell surface, especially carapace; may show reddish discoloration; lethargic appearance
- BG_WSSV (co-infection): Combination of black gills AND white spots; often severely deteriorated appearance

Analyze this shrimp image. Classify into exactly ONE category: Healthy, Black Gill, WSSV, or BG_WSSV.

Respond with ONLY a valid JSON object, no other text:
{"classification": "<category>", "confidence": "<high|medium|low>", "reasoning": "<brief explanation in 1-2 sentences>"}"""

PROMPT_LEVEL_3_FEWSHOT_COT = """You are an expert shrimp pathologist. I will show you examples of each disease class, then ask you to classify a new image.

EXAMPLE DIAGNOSES:
1. Healthy shrimp: "I observe a clear, translucent shell with no discoloration. The gills appear clean and light-colored. Eyes are bright. No white spots visible. → Classification: Healthy"
2. Black Gill: "I notice significant darkening in the gill region. The gills appear black/brown instead of the normal light color. The rest of the body may appear normal. → Classification: Black Gill"  
3. WSSV: "I can see small white spots (approximately 1-2mm) on the carapace/shell surface. The shrimp shows reddish discoloration. → Classification: WSSV"
4. BG_WSSV: "I observe BOTH darkened/blackened gills AND white spots on the shell. This indicates co-infection. The shrimp appears severely affected. → Classification: BG_WSSV"

Now analyze the provided shrimp image step by step:
Step 1: Examine the gill region - is it normal or darkened?
Step 2: Examine the shell surface - are there white spots?
Step 3: Check overall coloration and body condition
Step 4: Based on steps 1-3, classify into exactly ONE category

Respond with ONLY a valid JSON object, no other text:
{"classification": "<Healthy|Black Gill|WSSV|BG_WSSV>", "confidence": "<high|medium|low>", "reasoning": "<your step-by-step reasoning in 2-3 sentences>"}"""

PROMPTS = {
    "L1_zeroshot": PROMPT_LEVEL_1_ZEROSHOT,
    "L2_domain_guided": PROMPT_LEVEL_2_DOMAIN_GUIDED,
    "L3_fewshot_cot": PROMPT_LEVEL_3_FEWSHOT_COT,
}


# ═══════════════════════════════════════════════════════════════
# DATASET HANDLING
# ═══════════════════════════════════════════════════════════════

def download_and_prepare_dataset(output_dir="./dataset", samples_per_class=SAMPLES_PER_CLASS):
    """Download dataset dari HuggingFace dan sampling stratified."""
    from datasets import load_dataset

    print("📥 Downloading ShrimpDiseaseBD dataset dari HuggingFace...")
    ds = load_dataset("Saon110/bd-fish-disease-dataset", split="train")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Filter hanya shrimp classes
    shrimp_prefix = "Shrimp_"
    class_mapping = {
        "Shrimp_Healthy": "Healthy",
        "Shrimp_Black_Gill": "Black Gill",
        "Shrimp_White_Spot_Syndrome_Virus": "WSSV",
        "Shrimp_White_Spot_Syndrome_Virus_and_Black_Gill": "BG_WSSV",
    }

    # Cari kolom label
    label_col = None
    for col in ds.column_names:
        if col in ("label", "labels", "class", "category"):
            label_col = col
            break

    # Jika dataset punya label features, gunakan mapping
    if label_col and hasattr(ds.features[label_col], 'names'):
        label_names = ds.features[label_col].names
    else:
        label_names = None

    # Kumpulkan per kelas
    class_images = {cls: [] for cls in DISEASE_CLASSES}
    
    for idx, item in enumerate(ds):
        # Determine label
        if label_names:
            label_str = label_names[item[label_col]]
        else:
            label_str = str(item.get(label_col, ""))

        # Map ke kelas kita
        mapped_class = None
        for prefix, cls_name in class_mapping.items():
            if prefix.lower() in label_str.lower() or cls_name.lower() in label_str.lower():
                mapped_class = cls_name
                break

        if mapped_class and mapped_class in class_images:
            class_images[mapped_class].append((idx, item))

    # Stratified sampling
    ground_truth = []
    saved_count = 0

    for cls_name, items in class_images.items():
        print(f"  📂 {cls_name}: {len(items)} gambar tersedia", end="")
        
        n_sample = min(samples_per_class, len(items))
        sampled = random.sample(items, n_sample)
        print(f" → sampling {n_sample}")

        cls_dir = output_path / cls_name.replace(" ", "_")
        cls_dir.mkdir(parents=True, exist_ok=True)

        for i, (orig_idx, item) in enumerate(sampled):
            # Save image
            img = item["image"]
            if not isinstance(img, Image.Image):
                continue

            filename = f"{cls_name.replace(' ', '_')}_{i+1:03d}.jpg"
            filepath = cls_dir / filename
            img.save(filepath, "JPEG", quality=95)

            ground_truth.append({
                "filename": filename,
                "filepath": str(filepath),
                "ground_truth": cls_name,
                "original_index": orig_idx,
            })
            saved_count += 1

    # Save ground truth CSV
    gt_path = output_path / "ground_truth.csv"
    with open(gt_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "filepath", "ground_truth", "original_index"])
        writer.writeheader()
        writer.writerows(ground_truth)

    print(f"\n✅ Dataset siap: {saved_count} gambar disimpan di {output_path}")
    print(f"   Ground truth: {gt_path}")
    return ground_truth


def create_adversarial_dataset(ground_truth, output_dir="./dataset/adversarial", n_samples=20):
    """Buat dataset adversarial (blur, gelap) dari gambar yang ada."""
    adv_path = Path(output_dir)
    adv_path.mkdir(parents=True, exist_ok=True)

    sampled = random.sample(ground_truth, min(n_samples, len(ground_truth)))
    adv_gt = []

    for item in sampled:
        img = Image.open(item["filepath"])
        filename_base = Path(item["filename"]).stem

        # Blur version
        from PIL import ImageFilter
        img_blur = img.filter(ImageFilter.GaussianBlur(radius=5))
        blur_name = f"{filename_base}_blur.jpg"
        blur_path = adv_path / blur_name
        img_blur.save(blur_path, "JPEG", quality=85)
        adv_gt.append({
            "filename": blur_name,
            "filepath": str(blur_path),
            "ground_truth": item["ground_truth"],
            "adversarial_type": "blur",
        })

        # Dark version
        from PIL import ImageEnhance
        img_dark = ImageEnhance.Brightness(img).enhance(0.3)
        dark_name = f"{filename_base}_dark.jpg"
        dark_path = adv_path / dark_name
        img_dark.save(dark_path, "JPEG", quality=85)
        adv_gt.append({
            "filename": dark_name,
            "filepath": str(dark_path),
            "ground_truth": item["ground_truth"],
            "adversarial_type": "dark",
        })

    # Save adversarial ground truth
    gt_path = adv_path / "adversarial_ground_truth.csv"
    with open(gt_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "filepath", "ground_truth", "adversarial_type"])
        writer.writeheader()
        writer.writerows(adv_gt)

    print(f"✅ Adversarial dataset: {len(adv_gt)} gambar di {adv_path}")
    return adv_gt


# ═══════════════════════════════════════════════════════════════
# API CLIENTS
# ═══════════════════════════════════════════════════════════════

def encode_image(filepath):
    """Encode gambar ke base64."""
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def call_claude(image_b64, prompt, model_id):
    """Kirim gambar ke Claude API."""
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    
    response = client.messages.create(
        model=model_id,
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    )
    return response.content[0].text


def call_gemini(image_b64, prompt, model_id):
    """Kirim gambar ke Gemini API."""
    from google import genai
    
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    # Decode base64 ke bytes
    image_bytes = base64.b64decode(image_b64)

    response = client.models.generate_content(
        model=model_id,
        contents=[
            genai.types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            prompt,
        ],
    )
    return response.text


def call_deepseek(image_b64, prompt, model_id):
    """Kirim gambar ke DeepSeek API (OpenAI-compatible)."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
    )

    response = client.chat.completions.create(
        model=model_id,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        max_tokens=512,
    )
    return response.choices[0].message.content


API_CALLERS = {
    "anthropic": call_claude,
    "google": call_gemini,
    "deepseek": call_deepseek,
}


# ═══════════════════════════════════════════════════════════════
# RESPONSE PARSING
# ═══════════════════════════════════════════════════════════════

def parse_response(raw_text):
    """Parse JSON dari respons model. Handle berbagai format."""
    text = raw_text.strip()

    # Hapus markdown code blocks
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    
    # Coba parse langsung
    try:
        result = json.loads(text)
        return result, True  # (parsed_result, is_valid_json)
    except json.JSONDecodeError:
        pass

    # Coba cari JSON di dalam teks
    import re
    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
            return result, True
        except json.JSONDecodeError:
            pass

    # Gagal parse — return raw text
    return {"classification": "PARSE_ERROR", "raw_response": text[:500]}, False


def normalize_classification(classification):
    """Normalisasi output model ke kelas standar."""
    if not classification:
        return "UNKNOWN"
    
    c = classification.strip().lower()

    # Mapping variasi jawaban ke kelas standar
    mappings = {
        "healthy": "Healthy",
        "normal": "Healthy",
        "sehat": "Healthy",
        "black gill": "Black Gill",
        "black_gill": "Black Gill",
        "blackgill": "Black Gill",
        "bg": "Black Gill",
        "wssv": "WSSV",
        "white spot": "WSSV",
        "white_spot": "WSSV",
        "white spot syndrome": "WSSV",
        "white spot syndrome virus": "WSSV",
        "bg_wssv": "BG_WSSV",
        "bg+wssv": "BG_WSSV",
        "wssv_bg": "BG_WSSV",
        "wssv+bg": "BG_WSSV",
        "co-infection": "BG_WSSV",
        "coinfection": "BG_WSSV",
        "black gill and wssv": "BG_WSSV",
        "wssv and black gill": "BG_WSSV",
        "both": "BG_WSSV",
    }

    for key, value in mappings.items():
        if key in c:
            return value

    return "UNKNOWN"


# ═══════════════════════════════════════════════════════════════
# BENCHMARK ENGINE
# ═══════════════════════════════════════════════════════════════

def run_benchmark(ground_truth, output_csv="results/raw_results.csv", 
                  models=None, prompt_levels=None, repetitions=REPETITIONS):
    """Jalankan benchmark lengkap."""
    
    if models is None:
        models = MODELS
    if prompt_levels is None:
        prompt_levels = PROMPTS

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    results = []
    total_tasks = len(ground_truth) * len(models) * len(prompt_levels) * repetitions
    completed = 0
    errors = 0

    print(f"""
╔════════════════════════════════════════════════════════╗
║          SHRIMP VLM BENCHMARK — ShrimpCoT             ║
╠════════════════════════════════════════════════════════╣
║  Gambar     : {len(ground_truth):<40}║
║  Model      : {', '.join(models.keys()):<40}║
║  Prompt     : {', '.join(prompt_levels.keys()):<40}║
║  Repetisi   : {repetitions:<40}║
║  Total API  : {total_tasks:<40}║
╚════════════════════════════════════════════════════════╝
""")

    # Header CSV
    fieldnames = [
        "timestamp", "filename", "ground_truth", "model_name", "model_id",
        "prompt_level", "repetition", "predicted_class", "normalized_class",
        "confidence", "reasoning", "is_correct", "json_valid",
        "response_time_sec", "raw_response", "error",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for img_item in ground_truth:
            image_b64 = encode_image(img_item["filepath"])
            gt_label = img_item["ground_truth"]

            for model_key, model_info in models.items():
                for prompt_key, prompt_text in prompt_levels.items():
                    for rep in range(1, repetitions + 1):
                        completed += 1
                        progress = f"[{completed}/{total_tasks}]"
                        print(f"  {progress} {model_key} | {prompt_key} | rep {rep} | {img_item['filename']}", end=" ")

                        row = {
                            "timestamp": datetime.now().isoformat(),
                            "filename": img_item["filename"],
                            "ground_truth": gt_label,
                            "model_name": model_info["display_name"],
                            "model_id": model_info["model_id"],
                            "prompt_level": prompt_key,
                            "repetition": rep,
                            "error": "",
                        }

                        try:
                            caller = API_CALLERS[model_info["provider"]]
                            
                            start_time = time.time()
                            raw_response = caller(image_b64, prompt_text, model_info["model_id"])
                            elapsed = time.time() - start_time

                            parsed, json_valid = parse_response(raw_response)
                            predicted = parsed.get("classification", "UNKNOWN")
                            normalized = normalize_classification(predicted)

                            row.update({
                                "predicted_class": predicted,
                                "normalized_class": normalized,
                                "confidence": parsed.get("confidence", ""),
                                "reasoning": parsed.get("reasoning", "")[:300],
                                "is_correct": 1 if normalized == gt_label else 0,
                                "json_valid": 1 if json_valid else 0,
                                "response_time_sec": round(elapsed, 3),
                                "raw_response": raw_response[:500],
                            })

                            status = "✅" if normalized == gt_label else "❌"
                            print(f"→ {normalized} {status} ({elapsed:.1f}s)")

                        except Exception as e:
                            errors += 1
                            row.update({
                                "predicted_class": "ERROR",
                                "normalized_class": "ERROR",
                                "confidence": "",
                                "reasoning": "",
                                "is_correct": 0,
                                "json_valid": 0,
                                "response_time_sec": 0,
                                "raw_response": "",
                                "error": str(e)[:300],
                            })
                            print(f"→ ERROR: {str(e)[:80]}")

                        results.append(row)
                        writer.writerow(row)
                        f.flush()  # Write immediately

                        time.sleep(DELAY_BETWEEN_REQUESTS)

    print(f"\n✅ Benchmark selesai! {completed} tasks, {errors} errors")
    print(f"   Hasil: {output_csv}")
    return results


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Shrimp VLM Benchmark — ShrimpCoT Framework")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download (gunakan yang sudah ada)")
    parser.add_argument("--dataset-dir", default="./dataset", help="Directory dataset")
    parser.add_argument("--output", default="results/raw_results.csv", help="Output CSV")
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_CLASS, help="Samples per kelas")
    parser.add_argument("--reps", type=int, default=REPETITIONS, help="Repetisi per gambar")
    parser.add_argument("--models", nargs="+", default=None, help="Model yang diuji (claude gemini deepseek)")
    parser.add_argument("--prompts", nargs="+", default=None, help="Prompt levels (L1_zeroshot L2_domain_guided L3_fewshot_cot)")
    parser.add_argument("--adversarial", action="store_true", help="Juga jalankan adversarial test")
    parser.add_argument("--delay", type=float, default=DELAY_BETWEEN_REQUESTS, help="Delay antar request (detik)")
    args = parser.parse_args()

    global DELAY_BETWEEN_REQUESTS
    DELAY_BETWEEN_REQUESTS = args.delay

    # Validasi API keys
    missing_keys = []
    if not os.environ.get("ANTHROPIC_API_KEY"):
        missing_keys.append("ANTHROPIC_API_KEY")
    if not os.environ.get("GOOGLE_API_KEY"):
        missing_keys.append("GOOGLE_API_KEY")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        missing_keys.append("DEEPSEEK_API_KEY")

    if missing_keys:
        print(f"❌ API keys belum di-set: {', '.join(missing_keys)}")
        print("   Buat file .env dengan isi:")
        print("   ANTHROPIC_API_KEY=sk-ant-api03-xxxxx")
        print("   GOOGLE_API_KEY=AIzaxxxxx")
        print("   DEEPSEEK_API_KEY=sk-xxxxx")
        sys.exit(1)

    # Filter models
    selected_models = MODELS
    if args.models:
        selected_models = {k: v for k, v in MODELS.items() if k in args.models}

    # Filter prompts
    selected_prompts = PROMPTS
    if args.prompts:
        selected_prompts = {k: v for k, v in PROMPTS.items() if k in args.prompts}

    # Step 1: Download dataset
    gt_path = Path(args.dataset_dir) / "ground_truth.csv"
    if args.skip_download and gt_path.exists():
        print("📂 Menggunakan dataset yang sudah ada...")
        ground_truth = []
        with open(gt_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            ground_truth = list(reader)
    else:
        ground_truth = download_and_prepare_dataset(args.dataset_dir, args.samples)

    # Step 2: Run main benchmark
    print(f"\n🚀 Memulai benchmark utama...")
    results = run_benchmark(ground_truth, args.output, selected_models, selected_prompts, args.reps)

    # Step 3: Adversarial test (opsional)
    if args.adversarial:
        print(f"\n🔥 Memulai adversarial test...")
        adv_gt = create_adversarial_dataset(ground_truth)
        adv_output = args.output.replace(".csv", "_adversarial.csv")
        run_benchmark(adv_gt, adv_output, selected_models, selected_prompts, args.reps)

    print(f"\n🎉 Semua selesai! Selanjutnya jalankan:")
    print(f"   python analyze.py --input {args.output}")


if __name__ == "__main__":
    main()
