"""Interactive Tharu translation web app with feedback loop for training data collection.

A Gradio app that translates Tharu ↔ Nepali/English using:
  - Dictionary lookup (instant, always available)
  - mBART-50 model (when trained model is available)

Every interaction is logged to a CSV file. Users can correct the output — corrections
are saved and can be used to retrain and improve the model.

Reusable: run any time for translation, data collection, or demo.

Usage:
  python -m src.mt.translate_app                                    # dictionary only
  python -m src.mt.translate_app --model-dir checkpoints/mbart-tharu-nepali  # with model
  python -m src.mt.translate_app --share                            # public URL
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Data storage — every interaction is logged for future training
# ---------------------------------------------------------------------------

LOG_COLS = [
    "timestamp", "input_text", "input_lang", "output_lang",
    "dict_translation", "model_translation",
    "user_correction", "is_corrected", "notes",
]


def init_log(log_path: Path) -> Path:
    """Create the interaction log CSV if it doesn't exist."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        with log_path.open("w", encoding="utf-8-sig", newline="") as fh:
            csv.DictWriter(fh, fieldnames=LOG_COLS).writeheader()
    return log_path


def log_interaction(
    log_path: Path,
    input_text: str,
    input_lang: str,
    output_lang: str,
    dict_translation: str,
    model_translation: str,
    user_correction: str = "",
    notes: str = "",
) -> None:
    """Append one interaction to the log CSV."""
    with log_path.open("a", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_COLS)
        w.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input_text": input_text,
            "input_lang": input_lang,
            "output_lang": output_lang,
            "dict_translation": dict_translation,
            "model_translation": model_translation,
            "user_correction": user_correction,
            "is_corrected": "1" if user_correction.strip() else "0",
            "notes": notes,
        })


def export_training_pairs(log_path: Path, out_path: Path) -> int:
    """Export corrected pairs from the log as parallel training data (TSV)."""
    if not log_path.exists():
        return 0

    n = 0
    with log_path.open("r", encoding="utf-8-sig") as fin, \
         out_path.open("w", encoding="utf-8", newline="") as fout:
        for row in csv.DictReader(fin):
            if row.get("is_corrected") != "1":
                continue
            src = row.get("input_text", "").strip()
            correction = row.get("user_correction", "").strip()
            if src and correction:
                fout.write(f"{src}\t{correction}\n")
                n += 1
    return n


# ---------------------------------------------------------------------------
# Dictionary translation (always available)
# ---------------------------------------------------------------------------

def load_dictionary(lexicon_tsv: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Load NFDIN lexicon into lookup dicts."""
    tharu_to_ne: Dict[str, str] = {}
    tharu_to_en: Dict[str, str] = {}

    if not lexicon_tsv.exists():
        return tharu_to_ne, tharu_to_en

    with lexicon_tsv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            hw = row.get("headword", "").strip()
            if not hw:
                continue
            ne = row.get("nepali_gloss", "").strip()
            en = row.get("english_gloss", "").strip()
            if ne and hw not in tharu_to_ne:
                tharu_to_ne[hw] = ne
            if en and hw not in tharu_to_en:
                tharu_to_en[hw] = en

    return tharu_to_ne, tharu_to_en


def dict_translate(text: str, lookup: Dict[str, str]) -> Tuple[str, list]:
    """Word-by-word dictionary translation. Returns (translated_text, unknown_words)."""
    words = text.split()
    translated = []
    unknown = []
    for w in words:
        clean = w.strip("।,. ")
        if clean in lookup:
            translated.append(lookup[clean])
        else:
            translated.append(f"[{w}]")
            if clean:
                unknown.append(clean)
    return " ".join(translated), unknown


def fuzzy_match(word: str, lookup: Dict[str, str], max_dist: int = 2) -> Optional[str]:
    """Find closest dictionary word by edit distance for unknown words."""
    best_match = None
    best_dist = max_dist + 1
    for hw in lookup:
        if abs(len(hw) - len(word)) > max_dist:
            continue
        # Simple character-level edit distance
        n, m = len(word), len(hw)
        prev = list(range(m + 1))
        for i in range(1, n + 1):
            cur = [i] + [0] * m
            for j in range(1, m + 1):
                cost = 0 if word[i - 1] == hw[j - 1] else 1
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            prev = cur
        if prev[m] < best_dist:
            best_dist = prev[m]
            best_match = hw
    if best_match:
        return f"{lookup[best_match]} (~{best_match})"
    return None


def smart_translate(text: str, lookup: Dict[str, str]) -> str:
    """Dictionary + fuzzy matching for unknown words."""
    words = text.split()
    translated = []
    for w in words:
        clean = w.strip("।,. ")
        if clean in lookup:
            translated.append(lookup[clean])
        elif clean:
            fuzzy = fuzzy_match(clean, lookup)
            if fuzzy:
                translated.append(fuzzy)
            else:
                translated.append(f"[{w}]")
        else:
            translated.append(w)
    return " ".join(translated)


# ---------------------------------------------------------------------------
# Model translation (mBART-50 or TharuLLaMA when available)
# ---------------------------------------------------------------------------

_model_cache = {}


def model_translate(
    text: str,
    model_dir: str,
    tgt_lang: str = "ne_NP",
) -> Optional[str]:
    """Translate using mBART-50. Returns None if model not available."""
    try:
        import torch
        from transformers import MBart50TokenizerFast, MBartForConditionalGeneration
    except ImportError:
        return None

    cache_key = (model_dir, tgt_lang)
    if cache_key not in _model_cache:
        try:
            tok = MBart50TokenizerFast.from_pretrained(model_dir)
            tok.src_lang = "ne_NP"
            model = MBartForConditionalGeneration.from_pretrained(model_dir)
            if torch.cuda.is_available():
                model = model.cuda()
            _model_cache[cache_key] = (model, tok)
        except Exception:
            return None

    model, tok = _model_cache[cache_key]
    import torch
    forced_bos = tok.lang_code_to_id.get(tgt_lang)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=200)
    if torch.cuda.is_available():
        enc = {k: v.cuda() for k, v in enc.items()}
    gen = model.generate(**enc, forced_bos_token_id=forced_bos, num_beams=5, max_length=200)
    return tok.batch_decode(gen, skip_special_tokens=True)[0].strip()


# ---------------------------------------------------------------------------
# LLM API translation (ChatGPT, Gemini, Claude) — works everywhere, no GPU
# ---------------------------------------------------------------------------

# API keys: set these in environment variables or update directly here
# export OPENAI_API_KEY=sk-...
# export GOOGLE_API_KEY=AI...
# export ANTHROPIC_API_KEY=sk-ant-...
import os

LLM_SYSTEM_PROMPT = (
    "You are a Tharu language translator. Tharu is an Indo-Aryan language spoken in Nepal's Terai region, "
    "written in Devanagari script, closely related to Nepali, Bhojpuri, and Maithili (~80% lexical similarity "
    "with Nepali). Translate accurately. If unsure, provide your best guess with a note."
)


def llm_translate(text: str, target_lang: str = "English", provider: str = "auto") -> Optional[str]:
    """Translate Tharu using LLM APIs. Tries available providers in order.

    Set API keys as environment variables:
      OPENAI_API_KEY, GOOGLE_API_KEY, ANTHROPIC_API_KEY

    provider: 'openai', 'gemini', 'claude', or 'auto' (tries all in order)
    """
    prompt = f"Translate this Tharu text to {target_lang}. Return ONLY the translation, nothing else.\n\nTharu: {text}"

    if provider == "auto":
        providers = ["openai", "gemini", "claude"]
    else:
        providers = [provider]

    for p in providers:
        result = _call_llm(p, prompt)
        if result:
            return f"[{p.upper()}] {result}"
    return None


def _call_llm(provider: str, prompt: str) -> Optional[str]:
    """Call a specific LLM provider."""
    try:
        if provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", "")
            if not api_key:
                return None
            import httpx
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": LLM_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 300,
                    "temperature": 0.3,
                },
                timeout=30,
            )
            return resp.json()["choices"][0]["message"]["content"].strip()

        elif provider == "gemini":
            api_key = os.environ.get("GOOGLE_API_KEY", "")
            if not api_key:
                return None
            import httpx
            resp = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}",
                json={
                    "contents": [{"parts": [{"text": f"{LLM_SYSTEM_PROMPT}\n\n{prompt}"}]}],
                    "generationConfig": {"temperature": 0.3, "maxOutputTokens": 300},
                },
                timeout=30,
            )
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

        elif provider == "claude":
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            if not api_key:
                return None
            import httpx
            resp = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "claude-haiku-4-5-20251001",
                    "max_tokens": 300,
                    "system": LLM_SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=30,
            )
            return resp.json()["content"][0]["text"].strip()

    except Exception as exc:
        print(f"LLM {provider} error: {exc}")
        return None


# ---------------------------------------------------------------------------
# Gradio app
# ---------------------------------------------------------------------------

def build_app(
    lexicon_tsv: Path,
    model_dir: Optional[str],
    log_path: Path,
):
    import gradio as gr

    tharu_to_ne, tharu_to_en = load_dictionary(lexicon_tsv)
    init_log(log_path)
    has_model = model_dir is not None

    # Check if TharuLLaMA is available (needs GPU)
    has_llama = False
    try:
        import torch
        has_llama = torch.cuda.is_available()
    except ImportError:
        pass

    def translate(text, direction, api_key_openai, api_key_gemini, api_key_claude):
        if not text.strip():
            return "", ""

        lookup = tharu_to_ne if "Nepali" in direction else tharu_to_en
        tgt = "nepali" if "Nepali" in direction else "english"
        tgt_lang_name = "Nepali" if "Nepali" in direction else "English"
        tgt_lang = "ne_NP" if "Nepali" in direction else "en_XX"

        # Layer 1: Dictionary + fuzzy matching (instant)
        smart_result = smart_translate(text, lookup)

        # Layer 2: AI translation (try in order: mBART → LLM APIs)
        ai_result = ""

        # Try mBART fine-tuned model first
        if has_model:
            r = model_translate(text, model_dir, tgt_lang)
            if r:
                ai_result = f"[mBART] {r}"

        # Try LLM APIs if no mBART result
        if not ai_result:
            # Set env vars from UI inputs (if provided)
            if api_key_openai and api_key_openai.strip():
                os.environ["OPENAI_API_KEY"] = api_key_openai.strip()
            if api_key_gemini and api_key_gemini.strip():
                os.environ["GOOGLE_API_KEY"] = api_key_gemini.strip()
            if api_key_claude and api_key_claude.strip():
                os.environ["ANTHROPIC_API_KEY"] = api_key_claude.strip()

            r = llm_translate(text, tgt_lang_name, provider="auto")
            if r:
                ai_result = r

        if not ai_result:
            ai_result = "(No AI model available — add an API key below or train a model)"

        log_interaction(log_path, text, "tharu", tgt, smart_result, ai_result)
        return smart_result, ai_result



    def save_correction(text, direction, correction, notes):
        if not text.strip() or not correction.strip():
            return "Enter a correction first"
        output_lang = "nepali" if "Nepali" in direction else "english"
        log_interaction(
            log_path, text, "tharu", output_lang,
            dict_translation="", model_translation="",
            user_correction=correction, notes=notes,
        )
        # Count total corrections
        n = 0
        with log_path.open("r", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                if row.get("is_corrected") == "1":
                    n += 1
        return f"Saved! Total corrections: {n} (these will improve the model on next training run)"

    def export_pairs():
        out = log_path.parent / "corrected_training_pairs.tsv"
        n = export_training_pairs(log_path, out)
        return f"Exported {n} corrected pairs to {out}"

    def get_stats():
        if not log_path.exists():
            return "No interactions yet"
        total = corrections = 0
        with log_path.open("r", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                total += 1
                if row.get("is_corrected") == "1":
                    corrections += 1
        return f"Total interactions: {total} | Corrections saved: {corrections} | Ready for training: {corrections}"

    with gr.Blocks(title="Tharu Translator") as demo:
        gr.Markdown(
            "# Tharu Translator\n"
            "Translate Tharu ↔ Nepali / English. Every interaction is stored for model improvement.\n"
            f"**Dictionary:** {len(tharu_to_ne):,} Tharu→Nepali, {len(tharu_to_en):,} Tharu→English\n"
            f"**Model:** {'Loaded (' + model_dir + ')' if has_model else 'Dictionary + AI APIs'}"
        )

        with gr.Row():
            input_text = gr.Textbox(label="Tharu text (Devanagari)", lines=2, placeholder="Type Tharu here...")
            direction = gr.Radio(
                ["Tharu → Nepali", "Tharu → English"],
                label="Direction", value="Tharu → Nepali"
            )

        with gr.Accordion("AI API Keys (paste any one for AI translation)", open=True):
            with gr.Row():
                api_openai = gr.Textbox(label="OpenAI Key", type="password", placeholder="sk-...", scale=1)
                api_gemini = gr.Textbox(label="Gemini Key", type="password", placeholder="AI...", scale=1)
                api_claude = gr.Textbox(label="Claude Key", type="password", placeholder="sk-ant-...", scale=1)

        translate_btn = gr.Button("Translate", variant="primary")

        with gr.Row():
            dict_output = gr.Textbox(label="Dictionary + fuzzy match (instant)", lines=2)
            model_output = gr.Textbox(label="AI translation (ChatGPT / Gemini / Claude)", lines=2)

        translate_btn.click(
            translate,
            [input_text, direction, api_openai, api_gemini, api_claude],
            [dict_output, model_output],
        )

        gr.Markdown("### Correct the translation (improves future training)")
        with gr.Row():
            correction = gr.Textbox(label="Your correct translation", lines=2,
                                    placeholder="Type the correct Nepali/English translation here")
            correction_notes = gr.Textbox(label="Notes (optional)", lines=1,
                                          placeholder="e.g. dialect, context")

        save_btn = gr.Button("Save Correction")
        save_status = gr.Textbox(label="Status", interactive=False)
        save_btn.click(save_correction, [input_text, direction, correction, correction_notes], save_status)

        gr.Markdown("### Training data")
        with gr.Row():
            export_btn = gr.Button("Export corrected pairs for training")
            stats_btn = gr.Button("Show stats")
        export_status = gr.Textbox(label="Export/Stats", interactive=False)
        export_btn.click(export_pairs, [], export_status)
        stats_btn.click(get_stats, [], export_status)

        gr.Markdown(
            f"---\n"
            f"**Data saved to:** `{log_path}`\n"
            f"**To retrain with corrections:** `python -m data_acquisition.build_mt_corpus` (include the exported pairs)"
        )

    return demo


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Tharu translation web app with feedback loop."
    )
    ap.add_argument("--model-dir", default=None,
                    help="Fine-tuned mBART model directory (omit for dictionary-only mode)")
    ap.add_argument("--lexicon", default="data_acquisition/dictionary/out/lexicon.tsv")
    ap.add_argument("--log", default="data/translation_log.csv",
                    help="Path to store interaction logs (default: data/translation_log.csv)")
    ap.add_argument("--share", action="store_true", help="Create public Gradio URL")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    demo = build_app(
        lexicon_tsv=Path(args.lexicon),
        model_dir=args.model_dir,
        log_path=Path(args.log),
    )
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
