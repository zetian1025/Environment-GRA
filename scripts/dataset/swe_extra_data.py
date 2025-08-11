from datasets import load_dataset
from datetime import datetime
import os
import subprocess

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

if __name__ == "__main__":
    dataset = load_dataset("path_to_SWE-bench_Extra", split="train")
    filtered_dataset = dataset.filter(filter_date)
    print(f"Filtered dataset size (year >= 2023): {len(filtered_dataset)}")
    repo_list = filtered_dataset.map(lambda x: {"repo": x["repo"]}, remove_columns=filtered_dataset.column_names)["repo"]
    unique_repos = set(repo_list)
    num_unique_repos = len(unique_repos)
    print(f"\nTotal number of unique repositories in the filtered dataset: {num_unique_repos}")

    if num_unique_repos > 0:
        # Create the destination directory if it doesn't exist
        clone_destination_dir = "path_to_swe_cloned_repos"
        os.makedirs(clone_destination_dir, exist_ok=True)
        print(f"\nCloning repositories into: {clone_destination_dir}")

        for i, repo_name in enumerate(unique_repos):
            repo_url = f"https://github.com/{repo_name}.git"
            repo_local_path = os.path.join(clone_destination_dir, repo_name.replace('/', '__')) # Replace / with _ for local folder name

            print(f"\n--- Cloning {i+1}/{num_unique_repos}: {repo_name} ---")
            print(f"URL: {repo_url}")
            print(f"Local path: {repo_local_path}")

            # Check if the repository already exists locally to avoid re-cloning
            if os.path.exists(repo_local_path):
                print(f"Repository already exists at {repo_local_path}. Skipping clone.")
                continue

            try:
                # Use subprocess.run to execute the git clone command
                # capture_output=True to get stdout/stderr, text=True for string output
                # check=True will raise CalledProcessError if the command fails
                result = subprocess.run(
                    ["git", "clone", repo_url, repo_local_path],
                    capture_output=True,
                    text=True,
                    check=True
                )
                print("Clone successful.")
                if result.stdout:
                    print("STDOUT:", result.stdout)
                if result.stderr:
                    print("STDERR:", result.stderr)
            except subprocess.CalledProcessError as e:
                print(f"Error cloning {repo_name}:")
                print(f"Command: {e.cmd}")
                print(f"Return Code: {e.returncode}")
                print(f"STDOUT: {e.stdout}")
                print(f"STDERR: {e.stderr}")
            except Exception as e:
                print(f"An unexpected error occurred while cloning {repo_name}: {e}")
    else:
        print("No repositories to clone after filtering.")
