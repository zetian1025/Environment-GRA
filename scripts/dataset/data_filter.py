import os
from datasets import load_dataset
from datetime import datetime
import docker

client = docker.from_env()
tags = sum([image.tags for image in client.images.list(all=True)], [])
# print(tags)

def filter_date(data):
    date_format = "%Y-%m-%d %H:%M:%S%z"
    timestamp_str = data['created_at']
    try:
        # Attempt to parse directly
        dt_object = datetime.strptime(timestamp_str, date_format)
    except ValueError:
        # If the direct parse fails due to the colon in +00:00 for %z,
        # we can try to handle it by first replacing it.
        # Alternatively, you might use a library like `dateutil.parser.parse` for more flexibility.
        fixed_timestamp_str = timestamp_str.replace('+00:00', '+0000')
        dt_object = datetime.strptime(fixed_timestamp_str, date_format)

    if dt_object.year >= 2023:
        return True
    else:
        return False

def filter_success(data):
    instance_id = data['instance_id']
    image_name = f"swebench/sweb.eval.x86_64.{instance_id.lower().replace('/', '_').replace('.', '_')}"
    image_name = image_name.replace("__", "_1776_")
    image_name = image_name + ":latest"
    if image_name not in tags:
        return False
    return True

def main():
    dataset = load_dataset("path_to_SWE-bench_Extra", split="train")

    dataset = dataset.filter(filter_date)
    dataset = dataset.filter(filter_success)

    print(len(dataset))

    dataset.to_parquet("")


if __name__ == "__main__":
    main()
