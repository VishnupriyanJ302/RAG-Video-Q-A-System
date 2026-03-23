import os
import whisper
import json

model = whisper.load_model("medium")

audios = os.listdir("audios")
# print(audios)


for audio in audios:
    audio_number = audio.split("_")[0]
    audio_name = audio.split("_")[1].replace(".mp3", "")
    print(audio_number, audio_name)

    result = model.transcribe(audio = f"audios/{audio}",
                          language= "hi",
                          task = "translate",
                          word_timestamps=False)
    
    chunk = []

    for segment in result['segments']:
        chunk.append({
            "number" : audio_number,
            "title" : audio_name,
            "start" : segment['start'],
            "end" : segment['end'],
            "text" : segment['text']
        })

    chunk_metadata = {
        "chunks" : chunk,
        "text" : result['text']
    }

    with open(f"jsons/{audio}.json", "w") as f:
        json.dump(chunk_metadata, f, indent=4)

    print(f"saved: json/{audio}.json\n")
