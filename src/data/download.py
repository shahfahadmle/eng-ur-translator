from datasets import load_dataset

DOWNLOAD_PATH = "data/raw"
dataset_name='Helsinki-NLP/opus-100'

def download_dataset(dataset_name: str, output_path: str = DOWNLOAD_PATH):
    """Download a Hugging Face dataset and save it locally."""
    dataset = load_dataset(dataset_name,name='en-ur')
    dataset.save_to_disk(output_path)
    return dataset

if __name__=='__main__':
    download_dataset(dataset_name=dataset_name,output_path=DOWNLOAD_PATH)
    print('='*15)
    print('Dataset Downloaded...')

