import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import requests

def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json=({
        "model":"bge-m3",
        "input": text_list
}))
    response = r.json()
    return response['embeddings']

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
    "model": "llama3.2",
    "prompt": prompt,
    "stream": False
})
    response = r.json()
    return response

df = joblib.load("embeddings.joblib")

incoming_query = input("Ask a question: ")
question_embedding = create_embedding([incoming_query])[0]
# print(question_embedding)


# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape)

# Find cosine_similarity of question_embedding with other embeddings
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# print(similarities)

top_result = 3
max_indx = similarities.argsort()[::-1][0:top_result]
# print(max_indx)

new_df = df.loc[max_indx]
# print(new_df[['title', 'number', 'text']])

prompt = f'''This video is taken from an web devlopment course named Sigma web devlopment course. Here is video subtitle chunks containing video title, video numbers, video text, start time in seconds, end time in seconds, the text at that time:

{new_df[['title', 'number', 'text', 'start', 'end']].to_json(orient="records")}

-------------------------------------------------------------
"{incoming_query}"
User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught where (in which video and what timestamp) and guide the user to go to that particular video, If user asked unrelated question, tell him that you can only answer question related to the course
'''

# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])

with open("prompt.txt", "w") as f:
    f.write(prompt)


response = inference(prompt)["response"]
print(response.strip())

with open("response.txt", "w") as f:
    f.write(response)