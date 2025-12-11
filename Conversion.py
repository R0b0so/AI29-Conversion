from PIL import Image
import json
import requests
from config import HF_API_KEY
import io
import os

def query_hf_api(api_url,payload=None,files=None,method="post"):
        headers={"Authorization":f"Bearer {HF_API_KEY}"}
        if method.lower()=="post":
                    response = requests.post(api_url,headers=headers,json=payload,files=files)
        else:
            response = requests.post(api_url,headers=headers,params=payload)
        if response.status_code !=200:
                raise Exception (f"status {response.status_code} : {response.text}")
        return response.content
        #except Exception as e:
        #print("Error",e)
        #return
def get_basic_caption(image, model = "nlpconnect/vit-gpt2-image-captioning"):
        print("generating basic image")
        api_url = f"https://api-inference.huggingface.co/models/{model}"
        buffer = io.BytesIO()
        image.save(buffer,format="JPEG")
        buffer.seek(0)
        headers={"Authorization":f"Bearer {HF_API_KEY}"}
        response=requests.post(api_url,headers=headers,data=buffer.read())
        result = response.json()
        if isinstance(result,dict) and "error" in result:
                return f"Error {result['error']}"
        caption = result[0].get("generated_text","no caption found")
        return caption
def generate_text(prompt,model="gpt-2",max_new_tokens = 60):
        print("Generating Text......", prompt)
        api_url = f"https://api-inference.huggingface.co/models/{model}"
        payload = {input:prompt,parameters:{"max_new_tokens":max_new_tokens}}
        text_bytes = query_hf_api(api_url,payload=payload)
        try:
            result=json.loads(text_bytes.decode("utf-8"))
        except Exception as e:
                raise Exception("failed to decode")
        if isinstance(result,dict) and "error" in result:
                raise Exception(f"Error {result['error']}")
        generated = result[0].get("generated_text","")
        return generated
        





