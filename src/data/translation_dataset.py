from torch.utils.data import Dataset,DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch
from tokenizers import  Tokenizer 
from datasets import load_from_disk

PAD_IDX,SOS_IDX,EOS_IDX,UNK_IDX=0,1,2,3

class TranslationDataset(Dataset):
    def __init__(self,hf_split,en_tokenizer,ur_tokenizer,max_len=64):
        super().__init__()
        self.data=hf_split
        self.en_tokenizer=en_tokenizer
        self.ur_tokenizer=ur_tokenizer
        self.max_len=max_len

    def _len_(self):
        return len(self.data)

    def __getitem__(self,idx):
        en_sent=self.data[idx]['en']
        ur_sent=self.data[idx]['ur']

        en_ids=[SOS_IDX]+self.en_tokenizer.encode(en_sent).ids[:self.max_len-2]+[EOS_IDX]
        ur_ids=[SOS_IDX]+self.ur_tokenizer.ecode(ur_sent).ids[:self.max_len-2]+[EOS_IDX]

        return torch.tensor(en_ids,dtype=torch.long),torch.tensor(ur_ids,dtype=torch.long)

def collate_fn(batch):
    src_batch,trg_batch=zip(*batch)
    src_padded=pad_sequence(list(src_batch),batch_first=True,padding_value=PAD_IDX)
    trg_padded=pad_sequence(list(trg_batch),batch_first=True,padding_value=PAD_IDX)

    return src_padded,trg_padded

def get_dataloader(prc_path='data\processed',tok_path='tokenizers',batch_size=128):
    dataset=load_from_disk(prc_path)
    en_tok=Tokenizer.from_file(f"{tok_path}/en_tokenizer")
    ur_tok=Tokenizer.from_file(f"{tok_path}/ur_tokenizer")

    train_split=dataset['train']
    test_split=dataset['test']
    val_split=dataset['validation']

    train_ds=TranslationDataset(train_split,en_tok,ur_tok)
    test_ds=TranslationDataset(test_split,en_tok,ur_tok)
    val_ds=TranslationDataset(val_split,en_tok,ur_tok)

    train_laoder=DataLoader(train_ds,batch_size=batch_size,collate_fn=collate_fn,pin_memory=True)
    test_loader=DataLoader(test_ds,batch_size=batch_size,collate_fn=collate_fn,pin_memory=True)
    val_loader=DataLoader(val_ds,batch_size=batch_size,collate_fn=collate_fn,pin_memory=True)

    return train_laoder,test_loader,val_loader,en_tok,ur_tok


