import unicodedata
import re
from datasets import DatasetDict, load_from_disk

RAW_PATH='data/raw/'
OUTPUT_PATH='data/processed/'

def clean_english(text:str)->str:
    text=unicodedata.normalize('NFKC',text)
    text=re.sub(r'\s+',' ',text).strip()

    return text

def clean_urdu(text:str)->str:
    text=unicodedata.normalize('NFKC',text)
    text=re.sub(r'\s+'," ",text).strip()

    return text
def preproces_batch(batch):
    eng_batch=[]
    urdu_batch=[]
    for item in batch['translation']:
        eng_batch.append(clean_english(item['en']))
        urdu_batch.append(clean_urdu(item['ur']))

    return {'en':eng_batch,'ur':urdu_batch}

def is_valid_pair(examaple):
    en,ur=examaple['en'],examaple['ur']

    if not en or not ur:
        return False
    if len(en.split())>100 or len(ur.split())>100:
        return False
    return True

def main():
    dataset=load_from_disk(RAW_PATH)
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected a DatasetDict at {RAW_PATH!r}, got {type(dataset).__name__}")

    print(f"Loaded Examples : {dataset}")
    print(f"Dataset Row : {dataset['train'][0]}")    

    dataset=dataset.map(preproces_batch,batched=True,remove_columns=['translation'],desc='Cleaning Text')

    dataset=dataset.filter(is_valid_pair,desc='Filtering invalid pairs')
    print("Sample cleaned row:", dataset["train"][0])
    print("Final dataset sizes:", {k: len(v) for k, v in dataset.items()})

    dataset.save_to_disk(OUTPUT_PATH)
    print(f"Saved Dataset to : {OUTPUT_PATH}.")

if __name__ == "__main__":
    main()