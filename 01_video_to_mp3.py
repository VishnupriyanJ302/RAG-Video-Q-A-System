import os
import subprocess

files = os.listdir("videos")
# print(files)

for file in files:
    # print(file)
    tutorial_number = file.split("l_")[1].split("_")[0]
    tutorial_name = file.split("l_")[0].replace("_", " ").split(" - Tutoria")[0]
    print(tutorial_number, tutorial_name)
    subprocess.run(["ffmpeg", "-i", f"videos/{file}", f"audios/{tutorial_number}_{tutorial_name}.mp3"])
