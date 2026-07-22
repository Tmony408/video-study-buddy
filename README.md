# 🎬 Video Study Buddy (free, runs on your Mac)

Upload a video and get a **transcript**, a **summary**, **key picture frames**,
AI-generated **flashcards**, and an **AI chat** to test your understanding —
all running locally on your Apple Silicon Mac. No API keys, no subscriptions, no cloud.

**How it works:** FFmpeg pulls the audio out of your video → Whisper (via
`mlx-whisper`, on the M1 GPU) turns speech into text → TextRank makes a summary →
FFmpeg grabs key frames → a local AI model (`llama3.2:3b` via Ollama) writes
flashcards and answers your questions about the video.

---

## One-time setup

You need: **Python**, **FFmpeg**, and **Ollama**. Then install the Python packages.

### 1. Python (3.9+)
Mac usually has it. Check with `python3 --version`. If missing: `brew install python`.

### 2. FFmpeg
```
brew install ffmpeg
```
(Install Homebrew first from https://brew.sh if needed.) Verify: `ffmpeg -version`.

### 3. Ollama (the free local AI engine)
Download the app from https://ollama.com/download — or install via Homebrew:
```
brew install ollama
```
Then start it and pull the model (one-time, ~2 GB):
```
ollama serve        # leave this running, or just open the Ollama app
ollama pull llama3.2:3b
```

### 4. Python packages
In a terminal, from this folder:
```
pip3 install -r requirements.txt
```

---

## Run it

Make sure **Ollama is running** (the app, or `ollama serve`), then:
```
python3 app.py
```
A browser tab opens at **http://127.0.0.1:7860**.

1. Upload a video and click **Process video**.
2. Browse the **Transcript**, **Summary**, and **Pictures** tabs.
3. In **Flashcards**, pick how many and click Generate — study them in-app
   (click a card to flip) or download the CSV to import into Anki.
4. In **Chat with the video**, ask questions to check your understanding.

> First run downloads the Whisper model once; give it a minute. After that it's cached.

---

## Tips

**Speed vs. accuracy (transcription).** Default Whisper model is `small`. Change it:
```
WHISPER_MODEL=mlx-community/whisper-large-v3-mlx python3 app.py
```
Options: `whisper-tiny-mlx`, `whisper-base-mlx`, `whisper-small-mlx`,
`whisper-medium-mlx`, `whisper-large-v3-mlx`. All are fast on M1.

**Lighter AI model.** If you want the flashcards/chat lighter, swap the model:
```
LLM_MODEL=llama3.2:1b python3 app.py     # after: ollama pull llama3.2:1b
```

**Flashcards/chat say they can't reach the AI?** Ollama isn't running, or the
model isn't pulled. Run `ollama serve` and `ollama pull llama3.2:3b`.

**Anki export.** The flashcards CSV is two columns (question, answer). In Anki:
File → Import → choose the CSV → map columns to Front/Back.

---

## Files
- `app.py` — the application
- `requirements.txt` — Python dependencies
- `README.md` — this file
