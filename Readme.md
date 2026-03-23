# Steps to use this Edu RAG system:

## STEP 1 - COLLECT VIDEO FILES
Move all files to json

## STEP 2 - CONVERT VIDEOS TO MP3
Convert using "ffmpeg"

## STEP 3 - CONVERT MP3 TO JSON
Convert using "open ai whisper"

## STEP 4 - CONVERT THE JSON FILES TO VECTORS
Use the file preprocess_json to convert the json files to a dataframe with Embeddings using "bge-m3" and save it as a joblib pickle

## STEP 5 - PROMPT GENERATION AND FEEDING TO LLM MODEL
Read the joblib files and load it into the memory. Then create a revelant prompt as per user request and feed them to llm model "llama 3.2" 