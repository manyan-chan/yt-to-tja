# 🥁 YT-to-TJA

Convert any YouTube URL (or local audio file) into a playable **Taiko no Tatsujin** simulator folder (`audio.ogg` + `chart.tja`) compatible with **OpenTaiko** and **TJAPlayer3**.

## Features

- **YouTube Audio Extraction (`yt-dlp` + `ffmpeg`):** Downloads highest-quality audio, title, artist/uploader, and thumbnail, then strictly encodes `audio.ogg` as **44100 Hz stereo Ogg Vorbis**.
- **Precision Beat & Spectral Analysis (`librosa`):**
  - Detects global `BPM` with phase-verified integer snapping to prevent long-song timing drift.
  - Detects first-beat onset timestamp and computes accurate OpenTaiko/TJAPlayer3 `OFFSET:` (negative seconds when audio starts before beat 1).
  - Quantizes onset strength, RMS energy, spectral centroid, spectral bandwidth, and high/low frequency ratios onto a 16th-note 4/4 grid.
  - Detects peak chorus / climax measures for automatic **Go-Go Time** (`#GOGOSTART` / `#GOGOEND`).
- **Arcade-Fun Procedural `.tja` Generation:**
  - Models proven fun-factors from popular Taiko charts (*Senbonzakura*, *Saitama 2000*, *Bad Apple!!*):
    - Iconic readable, alternating-hand cluster motifs (`DDD`, `DDK`, `KKD`, `DKD`, `DDKK`, `DDDKD`) instead of random color soup.
    - Dynamic Verse vs. Go-Go Chorus contrast & breathing rests between fast bursts.
    - Isolated Big Don (`3`) / Big Ka (`4`) finishers on peak accents and Go-Go downbeats.
    - Sustained high-energy Drumrolls (`5`...`8`) on holds and pre-chorus buildups.
  - Generates **Easy, Normal, Hard, and Oni** courses in a single `.tja` file.
  - Includes a strict OpenTaiko/TJAPlayer3 syntax validator (`validate_tja`).
- **CLI & Local Web UI:**
  - CLI: `python main.py --url "<YOUTUBE_URL>"`
  - Gradio Web UI (`python app.py`) with interactive sliders, visual Taiko note-lane preview, audio preview, and one-click `.zip` download.

## Setup

### 1. System Requirement: FFmpeg
Ensure `ffmpeg` and `ffprobe` are installed and on your `PATH`:
- **Ubuntu/Debian:** `sudo apt-get install ffmpeg`
- **macOS:** `brew install ffmpeg`
- **Windows:** `winget install Gyan.FFmpeg`

### 2. Python Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### CLI
```bash
# Convert a YouTube URL (all 4 difficulties + .zip archive)
python main.py --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Convert with custom style and sensitivity
python main.py --url "https://www.youtube.com/watch?v=..." --style "Arcade Fun" --sensitivity 0.65

# Convert a local audio file
python main.py --input my_song.wav --title "My Track" --artist "Me"
```

### Local Web UI
```bash
python app.py
```
Then open `http://127.0.0.1:7860` in your browser.

## Installing into OpenTaiko / TJAPlayer3
Unzip the downloaded `.zip` (or copy the generated song folder containing `audio.ogg` and `chart.tja`) into your simulator's `Songs/` directory and refresh the song list.

## Running Tests
```bash
pytest -v
```
