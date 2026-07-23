# lstm-vs-transformer
Implemented a BPE tokenizer and LSTM/BiLSTM classifiers from scratch in PyTorch, then fine-tuned DistilBERT on AG News, comparing full fine-tuning, frozen-encoder, and LoRA (94.6% test accuracy with 1% of parameters trained at 33% lower training cost).
