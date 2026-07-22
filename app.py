"""
Video -> Study app (100% free, runs locally).
Optimized for Apple Silicon (M1/M2/M3).

What it does:
    1. Transcribes a video  (FFmpeg + mlx-whisper, on the M1 GPU)
    2. Summarizes it          (TextRank)
    3. Grabs key picture frames from the video (FFmpeg)
    4. Generates study flashcards (local AI via Ollama)
    5. Lets you chat with the video to test your understanding (local AI)

Everything is open-source and free. No API keys, no cloud, no fees.
Requirements: FFmpeg, and Ollama running with the 'llama3.2:3b' model.
"""

import os
import csv
import json
import glob
import tempfile
import subprocess

import gradio as gr
import mlx_whisper
import ollama

# Summarizer (lightweight, extractive — no large model download)
import nltk
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer


# ---------------------------------------------------------------------------
# Config / one-time setup
# ---------------------------------------------------------------------------

# Whisper model (MLX build, runs on the M1 GPU). Downloaded once, then cached.
#   tiny / base / small / medium / large-v3
WHISPER_REPO = os.environ.get("WHISPER_MODEL", "mlx-community/whisper-small-mlx")

# Local chat/flashcard model served by Ollama.
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2:3b")

# How much transcript to feed the AI at once (chars). Keeps it fast/safe.
MAX_CONTEXT_CHARS = 12000

# NLTK sentence data for the summarizer.
for pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

print(f"Whisper model : {WHISPER_REPO}")
print(f"Chat/flashcard model (Ollama): {LLM_MODEL}")
print("Models download once on first use, then run locally on your Mac.")


# ---------------------------------------------------------------------------
# Step 1-2: transcribe + summarize
# ---------------------------------------------------------------------------

def extract_audio(video_path: str) -> str:
    """FFmpeg: pull a 16kHz mono WAV out of the video."""
    audio_path = tempfile.mktemp(suffix=".wav")
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(audio_path):
        raise RuntimeError(
            "FFmpeg failed to extract audio. Is FFmpeg installed?\n\n"
            + result.stderr[-800:]
        )
    return audio_path


def transcribe(audio_path: str) -> str:
    """mlx-whisper on the M1 GPU -> full transcript text."""
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=WHISPER_REPO)
    return result.get("text", "").strip()


def summarize(text: str, sentences: int = 5) -> str:
    """Extractive TextRank summary — picks the most important sentences."""
    text = text.strip()
    if not text:
        return ""
    if len(text.split()) < 60:
        return text
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        picked = TextRankSummarizer()(parser.document, sentences)
        return " ".join(str(s) for s in picked) or text
    except Exception:
        parts = text.replace("! ", ". ").replace("? ", ". ").split(". ")
        return ". ".join(parts[:sentences]).strip()


# ---------------------------------------------------------------------------
# Step 3: key picture frames from the video
# ---------------------------------------------------------------------------

def extract_frames(video_path: str, max_frames: int = 12):
    """Grab visually distinct frames (scene changes) as images for studying."""
    out_dir = tempfile.mkdtemp()
    pattern = os.path.join(out_dir, "frame_%04d.jpg")

    # First try: scene-change detection (captures meaningful moments).
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", "select='gt(scene,0.3)',scale=640:-1",
        "-vsync", "vfr", pattern,
    ]
    subprocess.run(cmd, capture_output=True, text=True)
    frames = sorted(glob.glob(os.path.join(out_dir, "frame_*.jpg")))

    # Fallback: if too few scene changes, grab evenly spaced frames.
    if len(frames) < 3:
        for f in frames:
            os.remove(f)
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-vf", "fps=1/20,scale=640:-1", pattern,
        ]
        subprocess.run(cmd, capture_output=True, text=True)
        frames = sorted(glob.glob(os.path.join(out_dir, "frame_*.jpg")))

    return frames[:max_frames]


# ---------------------------------------------------------------------------
# Main process: run everything and stash the transcript for chat/flashcards
# ---------------------------------------------------------------------------

def process(video_file, summary_sentences):
    if video_file is None:
        return "Please upload a video first.", "", [], None, None, ""

    audio_path = None
    try:
        audio_path = extract_audio(video_file)
        transcript = transcribe(audio_path)
        if not transcript:
            return "No speech detected in this video.", "", [], None, None, ""

        summary = summarize(transcript, int(summary_sentences))
        frames = extract_frames(video_file)

        out_dir = tempfile.mkdtemp()
        t_path = os.path.join(out_dir, "transcript.txt")
        s_path = os.path.join(out_dir, "summary.txt")
        with open(t_path, "w", encoding="utf-8") as f:
            f.write(transcript)
        with open(s_path, "w", encoding="utf-8") as f:
            f.write(summary)

        # last value (transcript) is saved into gr.State for chat/flashcards
        return transcript, summary, frames, t_path, s_path, transcript

    except Exception as e:
        return f"Error: {e}", "", [], None, None, ""
    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


# ---------------------------------------------------------------------------
# Step 4: flashcards via local AI (Ollama)
# ---------------------------------------------------------------------------

def make_flashcards(transcript, num_cards):
    if not transcript:
        return "<p>Transcribe a video first, then generate flashcards.</p>", None

    num_cards = int(num_cards)
    prompt = (
        f"You are a study assistant. From the transcript below, create exactly "
        f"{num_cards} flashcards that test the key ideas. "
        f'Respond ONLY as JSON: {{"cards": [{{"q": "question", "a": "answer"}}]}}.\n\n'
        f"Transcript:\n{transcript[:MAX_CONTEXT_CHARS]}"
    )
    try:
        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
        )
        data = json.loads(resp["message"]["content"])
        cards = data.get("cards", []) if isinstance(data, dict) else data
    except Exception as e:
        return (
            f"<p>Couldn't generate flashcards. Is Ollama running and is "
            f"'{LLM_MODEL}' installed?<br><code>{e}</code></p>",
            None,
        )

    if not cards:
        return "<p>No flashcards were produced. Try again.</p>", None

    # Flip-style HTML: click a card to reveal the answer.
    html = ['<div style="display:flex;flex-direction:column;gap:10px;">']
    for i, c in enumerate(cards, 1):
        q = str(c.get("q", "")).strip()
        a = str(c.get("a", "")).strip()
        html.append(
            f'<details style="border:1px solid #ccc;border-radius:10px;'
            f'padding:12px 14px;cursor:pointer;">'
            f'<summary style="font-weight:600;">{i}. {q}</summary>'
            f'<div style="margin-top:8px;color:#0a7;">{a}</div></details>'
        )
    html.append("</div>")

    # Anki / CSV export (import into Anki: File > Import).
    csv_path = os.path.join(tempfile.mkdtemp(), "flashcards.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for c in cards:
            writer.writerow([str(c.get("q", "")).strip(), str(c.get("a", "")).strip()])

    return "".join(html), csv_path


# ---------------------------------------------------------------------------
# Step 5: chat with the video
# ---------------------------------------------------------------------------

def chat_respond(message, history, transcript):
    history = history or []
    if not message or not message.strip():
        return history, ""
    if not transcript:
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant",
             "content": "Transcribe a video first, then ask me about it."},
        ]
        return history, ""

    system = (
        "You are a patient tutor helping a student understand a video. "
        "Answer using the transcript below. If something isn't covered in it, "
        "say so honestly. Be clear and concise.\n\n"
        f"TRANSCRIPT:\n{transcript[:MAX_CONTEXT_CHARS]}"
    )
    messages = [{"role": "system", "content": system}]
    messages += history  # prior turns (already in role/content form)
    messages.append({"role": "user", "content": message})

    try:
        resp = ollama.chat(model=LLM_MODEL, messages=messages)
        answer = resp["message"]["content"].strip()
    except Exception as e:
        answer = (
            f"Couldn't reach the local AI. Make sure Ollama is running and "
            f"'{LLM_MODEL}' is installed.\n\n{e}"
        )

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    return history, ""


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="Video Study Buddy") as demo:
    gr.Markdown(
        "# 🎬 Video Study Buddy\n"
        "Upload a video to get a **transcript, summary, key pictures, "
        "flashcards**, and an **AI chat** to test your understanding. "
        "Runs free on your M1 — private, no cloud."
    )

    transcript_state = gr.State("")

    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="Upload video", sources=["upload"])
            sentences_in = gr.Slider(1, 15, value=5, step=1,
                                     label="Summary length (sentences)")
            go = gr.Button("Process video", variant="primary")
        with gr.Column(scale=2):
            with gr.Tab("Transcript"):
                transcript_out = gr.Textbox(lines=14, show_copy_button=True)
                transcript_file = gr.File(label="Download transcript")
            with gr.Tab("Summary"):
                summary_out = gr.Textbox(lines=14, show_copy_button=True)
                summary_file = gr.File(label="Download summary")
            with gr.Tab("Pictures"):
                frames_out = gr.Gallery(label="Key frames from the video",
                                        columns=3, height=420)
            with gr.Tab("Flashcards"):
                num_cards = gr.Slider(3, 20, value=8, step=1,
                                      label="How many flashcards")
                make_cards_btn = gr.Button("Generate flashcards")
                cards_out = gr.HTML()
                cards_file = gr.File(label="Download for Anki (CSV)")
            with gr.Tab("Chat with the video"):
                chatbot = gr.Chatbot(type="messages", height=380)
                chat_in = gr.Textbox(placeholder="Ask anything about the video...",
                                     show_label=False)
                clear_btn = gr.Button("Clear chat")

    go.click(
        process,
        inputs=[video_in, sentences_in],
        outputs=[transcript_out, summary_out, frames_out,
                 transcript_file, summary_file, transcript_state],
    )
    make_cards_btn.click(
        make_flashcards,
        inputs=[transcript_state, num_cards],
        outputs=[cards_out, cards_file],
    )
    chat_in.submit(
        chat_respond,
        inputs=[chat_in, chatbot, transcript_state],
        outputs=[chatbot, chat_in],
    )
    clear_btn.click(lambda: [], outputs=chatbot)


if __name__ == "__main__":
    demo.launch(inbrowser=True)
