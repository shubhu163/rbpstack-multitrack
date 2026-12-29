from multimolecule import RnaTokenizer

tokenizer = RnaTokenizer.from_pretrained("multimolecule/rinalmo-giga")

# Example: get ids
vocab = tokenizer.get_vocab()       # dict: token_string -> id
id_A = vocab["A"]
id_C = vocab["C"]
id_G = vocab["G"]
id_U = vocab["U"]   # remember T → U
id_mask = vocab["<mask>"]  # often the mask token

tok = RnaTokenizer.from_pretrained("multimolecule/rinalmo-giga")

print("IDs:", id_A, id_C, id_G, id_U, id_mask)
print("T:", tok("T")["input_ids"])
print("U:", tok("U")["input_ids"])
print("ATGC:", tok("ATGC")["input_ids"])
print("AUGC:", tok("AUGC")["input_ids"])