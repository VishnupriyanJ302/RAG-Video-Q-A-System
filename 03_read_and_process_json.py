import requests
import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json=({
        "model":"bge-m3",
        "input": text_list
}))
    
    response = r.json()
    return response['embeddings']

# prompt = create_embedding(["I am hero", "I am villan"])
# print(prompt)

jsons = os.listdir("jsons")
# print(json_files)

my_dict = []
chunk_id = 0

for json_file in jsons:
    with open(f"jsons/{json_file}", "r") as f:
        content = json.load(f)

    print(f"embedding for {json_file}")

    embeddings = create_embedding([c['text'] for c in content['chunks']])

    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dict.append(chunk)
        
# print(mydict)

df = pd.DataFrame.from_records(my_dict)
# print(df)

# save the dataframe
joblib.dump(df, "embeddings.joblib")



