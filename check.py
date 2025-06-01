import os
from pathlib import Path
import librosa
import csv
from pydub import AudioSegment # ffmpeg

def extract_audio_features(file_path):

    y, sr = librosa.load(file_path, sr=None)
    duration = librosa.get_duration(y=y, sr=sr)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr).mean()
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr).mean()
    zero_crossing_rate = librosa.feature.zero_crossing_rate(y=y).mean()
    chroma_features = librosa.feature.chroma_stft(y=y, sr=sr).mean()
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    return {
        "Filename": os.path.basename(file_path),
        "Duration (s)": duration,
        "Tempo (BPM)": tempo,
        "Spectral Centroid": spectral_centroid,
        "Spectral Contrast": spectral_contrast,
        "Spectral Roll-off": spectral_rolloff,
        "Zero Crossing Rate": zero_crossing_rate,
        "Chroma Features": chroma_features,
        **{f"MFCC_{i+1}": mfccs[i].mean() for i in range(13)}
    }

def split_audio(file_path, segment_length=30):
   
    audio = AudioSegment.from_file(file_path)
    duration_ms = len(audio)
    segments = []

    for start_ms in range(0, duration_ms, segment_length * 1000):
        end_ms = min(start_ms + segment_length * 1000, duration_ms)
        segment = audio[start_ms:end_ms]

        segment_file = f"{file_path.stem}_segment_{start_ms // 1000}-{end_ms // 1000}.mp3"
        segment_path = file_path.parent / segment_file
        segment.export(segment_path, format="mp3")
        segments.append(segment_path)

    return segments

def process_videos(playlist_url, genre, times=100, save_dir="musics"):
    genre_dir = Path(save_dir) / genre
    genre_dir.mkdir(parents=True, exist_ok=True)
    csv_file = genre_dir / f"audio_features_{genre}.csv"

    command = (
        f'yt-dlp -x --audio-format mp3 --playlist-items 1-{times} '
        f'-o "{genre_dir}/{genre}-%(playlist_index)03d.%(ext)s" "{playlist_url}"'
    )

    os.system(command)

    files = list(genre_dir.glob("*.mp3"))

    with open(csv_file, mode="w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "Filename", "MusicName", "Genre", "Duration (s)", "Tempo (BPM)", "Spectral Centroid",
            "Spectral Contrast", "Spectral Roll-off", "Zero Crossing Rate", "Chroma Features",
            *[f"MFCC_{i+1}" for i in range(13)]
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for file in files:
            try:
                segments = split_audio(file)
                for segment in segments:
                    features = extract_audio_features(segment)
                    features["MusicName"] = genre
                    features["Genre"] = genre
                    writer.writerow(features)


            except Exception as e:
                print(f"ошибка -> {file}: {e}")

Playlists = {
    #"Hip-Hop4" :"https://youtu.be/fy7wR8qGNfo?si=dm8NhL_6omO-84la",
    "Hip-Hop5" :"https://youtu.be/m9k7SJmPAAQ?si=SIsfcFak4d_zPJhu",
    "Rock2": "https://youtu.be/lijFuLFI9RQ?si=UqVcz-NrkOYpl7mD",

    # "Hip-Hop2" : "https://youtu.be/hnIYsIDz-PE?si=Q5sbBh2sx9sKgRv4",
    # "Hip-Hop3" : "https://youtu.be/FpHQz2RXchY?si=RWOC3on2dLjmT1u3"
    # "Pop": "https://youtu.be/GXTbT4ZB-EQ?si=9aWOuR2uDEvqP2Si"
    # "Rock": "https://youtu.be/lXjdt4C5HHA?si=iHLOQJmc6iIYv1at",
    # "Ambient" : "https://www.youtube.com/live/7A2YmgCOImc?si=GS5S02c62RWvc-zy",
    # "Classical" : "https://youtu.be/ZKFwQFBwQFU?si=l2WBt5He1hStUWzS",
    # "Jazz" : " https://youtu.be/-bBzIgIaPS4?si=EEeMmAnWSo1umj9g",
}

for genre, url in Playlists.items():
    process_videos(url, genre)
