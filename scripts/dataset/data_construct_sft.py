import json
import os

def load_json(path):
    with open(path, 'r', encoding='UTF_8') as f:
        return json.load(f)

def save_json(data, path, indent=4):
    with open(path, 'w', encoding='UTF_8') as f:
        json.dump(data, f, indent=indent)

def save_parquet(data, path):
    import pandas as pd
    df = pd.DataFrame(data)
    df.to_parquet(path, index=False)

if __name__ == "__main__":
    root_path = ""
    sft_data = []
    for file in os.listdir(root_path):
        if "round" not in file:
            data = load_json(os.path.join(root_path, file))
            for item in data:
                sft_data.append({"message": item['message'][:-1]})
    save_json(sft_data, os.path.join("outputs/sft_data", "train.json"), indent=4)
    save_parquet(sft_data, os.path.join("outputs/sft_data", "train.parquet"))