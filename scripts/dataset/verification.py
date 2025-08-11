import traceback
from swebench.harness.test_spec.test_spec import make_test_spec
from swebench.harness.run_evaluation import run_instance
from swebench.harness.constants import SWEbenchInstance
import docker
from datasets import load_dataset
from datetime import datetime

import time
from pathlib import Path
import os

# --- Import from new build_img module ---
from build_image import build_and_evaluate_instance

import sys
#导入父目录
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOCAL_REPO_CACHE_BASE_PATH = "path_to_swe_cloned_repos"

LOCAL_SWE_REX_PATH = "./SWE-ReX"
# --- Global for command logs directory (remains here as rewards.py might initiate it) ---
COMMAND_LOGS_DIR = Path("./logs/build_and_evaluate_logs")


"""
    parameters:
    patch: str, 
    instance: dict,

    return:
    correctness: float
"""

def reward_correctness_swebench(patch: str, node_id: str, rank_id: str, process_id: str, instance: dict, run_id: str) -> float:
    client = docker.from_env()
    instance = SWEbenchInstance(**instance)
    test_spec = make_test_spec(
        instance, namespace="swebench", instance_image_tag="latest"
    )
    tags = sum([image.tags for image in client.images.list(all=True)], [])
    if test_spec.instance_image_key not in tags:
        raise FileNotFoundError(
            f"Image {test_spec.instance_image_key} not found in local docker images."
        )
    pred = {
        "model_name_or_path": f"{node_id}-{rank_id}-{process_id}",
        "model_patch": patch,
        "instance_id": test_spec.instance_id
    }
    try:
        instance_id, report = run_instance(
            test_spec=test_spec,
            pred=pred,
            client=client,
            rm_image=False,
            force_rebuild=False,
            run_id=run_id,
            timeout=1800,
            rewrite_reports=False
        )
    except Exception as e:
        return 0.0
    if instance_id == None or report == None:
        return 0.0
    status = report[instance_id]['tests_status']
    for _, value in status.items():
        if len(value['failure']) > 0:
            return 0.0
    return 1.0


# --- 新的评估函数 (Simplified: Calls build_and_evaluate_instance) ---
def reward_correctness_dynamic_env(
    container: docker.models.containers.Container,
    client: docker.DockerClient,
    patch: str,
    instance: dict, # Instance dictionary from dataset
    process_id: str,
    proxy_url: str,
    timeout_seconds: int = 1800
    ) -> float:
    """
    Wrapper function that prepares inputs and calls the main evaluation logic
    in build_img.py.
    """
    # Ensure the global COMMAND_LOGS_DIR is created if not already
    COMMAND_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    swe_instance_obj = instance
    test_spec_obj = None
    instance_id_for_log = instance.get("instance_id", f"unknown_instance_for_log_{process_id}")
    temp_log_path_rewards = COMMAND_LOGS_DIR / f"rewards_py_log_{instance_id_for_log.replace('/','_')}_{process_id}.txt"

    try:
        # Note: namespace and instance_image_tag for make_test_spec here might be placeholders
        # if build_and_evaluate_instance doesn't strictly need them from a pre-built image perspective.
        # The TestSpec is primarily used for script lists, python_version etc.
        test_spec_obj = make_test_spec(swe_instance_obj, namespace="dynamic_env", instance_image_tag="dynamic_env_base")
    except Exception as e_spec:
        # Log this initial failure to a temporary rewards.py specific log for this instance
        # This helps debug if TestSpec creation itself fails before build_img is even called.
        with open(temp_log_path_rewards, "a", encoding="utf-8") as f_log_rewards:
            f_log_rewards.write(f"Failed to create SWEbenchInstance or TestSpec for {instance_id_for_log}: {e_spec}\\n{traceback.format_exc()}\\n")
        # print(f"[rewards.py] Error creating TestSpec for {instance_id_for_log}: {e_spec}")
        return None, 0.0 # Cannot proceed if spec creation fails


    # Call the main logic in build_img.py
    try:
        committed_image, eval_result = build_and_evaluate_instance(
            docker_client=client,
            base_container=container,
            # patch_content=patch,
            process_id_str=process_id,
            local_repo_cache_base=LOCAL_REPO_CACHE_BASE_PATH, # Global from this file
            local_swe_rex_repo_path=LOCAL_SWE_REX_PATH,       # Global from this file
            http_proxy_url=proxy_url,
            cmd_logs_base_dir=COMMAND_LOGS_DIR,               # Global from this file
            instance=instance, # Parsed instance
            test_spec=test_spec_obj,         # Parsed TestSpec
            eval_timeout_seconds=timeout_seconds
        )
        
        return committed_image, eval_result

    except Exception as e_build_eval:
        # Log exceptions from build_and_evaluate_instance itself if they weren't caught and handled (e.g. programming errors)
        with open(temp_log_path_rewards, "a", encoding="utf-8") as f_log_rewards:
            f_log_rewards.write(f"Exception during call to build_and_evaluate_instance for {instance_id_for_log}: {e_build_eval}\\n{traceback.format_exc()}\\n")
        # print(f"[rewards.py] Critical error during build_and_evaluate_instance for {instance_id_for_log}: {e_build_eval}")
        # traceback.print_exc() # For debugging
        return committed_image, 0.0 # Return default failure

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

def image_existence_check(image_name: str) -> bool:
    """
    Check if a Docker image with the given name exists.
    """
    client = docker.from_env()
    try:
        client.images.get(image_name)
        return True
    except docker.errors.ImageNotFound:
        return False
    except Exception as e:
        print(f"Error checking image existence: {e}")
        return False

def run_image_get_id(image_name: str, detach: bool = True, **kwargs):
    """
    Runs a Docker image and returns the ID of the created container.

    Args:
        image_name (str): The name of the image to run (e.g., 'ubuntu:latest', 'nginx').
        detach (bool): If True, run container in detached mode (background).
                       If False, the function blocks until container stops and returns logs.
                       For getting ID, detached is usually preferred.
        **kwargs: Additional arguments to pass to client.containers.run(),
                  e.g., command='ls -l', ports={'80/tcp': 8080}, name='my_container'.
    """
    client = None
    try:
        # 1. Connect to the Docker daemon
        client = docker.from_env()
        print(f"Attempting to run image: {image_name}")

        # 2. Run the container
        # client.containers.run() returns a Container object (if detached)
        # or logs (if not detached)
        container = client.containers.run(
            image_name,
            detach=detach,
            **kwargs # Pass any extra arguments (e.g., command, ports, environment)
        )
        print(f"Successfully started container from '{image_name}'. Container ID: {container.id}")
        return container

    except docker.errors.ImageNotFound:
        print(f"Error: Image '{image_name}' not found. Please ensure it's built or pulled.")
    except docker.errors.ContainerError as e:
        print(f"Error: Container '{image_name}' exited with non-zero status.")
        print(f"  Exit code: {e.exit_status}")
        print(f"  Command: {e.command}")
        print(f"  Logs: {e.stderr.decode('utf-8') if e.stderr else 'N/A'}")
    except docker.errors.APIError as e:
        print(f"Docker API error while running image '{image_name}': {e}")
        if "conflict" in str(e).lower() and "name already in use" in str(e).lower():
            print("This usually means you're trying to run a container with a name")
            print("that's already in use. Try a different 'name' argument or remove the old container.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
    finally:
        if client:
            client.close()
    return None


def stop_and_remove_docker_container(container_id_or_name: str, timeout: int = 10):
    """
    Stops a Docker container and then removes it.

    Args:
        container_id_or_name (str): The ID or name of the container to stop and remove.
        timeout (int): The number of seconds to wait for the container to stop
                       before forcing its termination (default is 10 seconds).
    """
    client = None
    try:
        # 1. Connect to the Docker daemon
        client = docker.from_env()
        print(f"Attempting to stop and remove container: '{container_id_or_name}'")

        # 2. Get the Container object
        # This will raise a ContainerNotFound exception if the container doesn't exist
        container = client.containers.get(container_id_or_name)

        # 3. Stop the container
        print(f"Stopping container '{container.name}' ({container.id[:12]})...")
        container.stop(timeout=timeout) # Tries to stop gracefully within 'timeout' seconds
        print(f"Container '{container.name}' stopped.")

        # 4. Remove the container
        print(f"Removing container '{container.name}' ({container.id[:12]})...")
        container.remove()
        print(f"Container '{container.name}' removed successfully.")

    except docker.errors.NotFound:
        # This covers both ContainerNotFound and ImageNotFound,
        # but specifically for containers, it means it doesn't exist.
        print(f"Error: Container '{container_id_or_name}' not found.")
    except docker.errors.APIError as e:
        print(f"Docker API error for container '{container_id_or_name}': {e}")
        if "conflict" in str(e).lower() and "running" in str(e).lower():
            print("The container might be stuck. Consider forcing its removal (not implemented in this function).")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
    finally:
        if client:
            client.close()


if __name__ == "__main__":
    print("\n--- Running New reward_correctness_dynamic_env Test (Refactored) ---")
    
    dataset_main = load_dataset("path_to_SWE-bench_Extra", split="train") # Example, use your actual path or HF identifier
    filtered_dataset = dataset_main.filter(filter_date)
    for idx, test_instance_dict_main in enumerate(filtered_dataset):
        if idx < 739:
            continue
        test_patch_content_main = test_instance_dict_main.get('patch', '') 
        instance_id_to_test_main = test_instance_dict_main.get('instance_id', 'N/A')
        print(f"\n--- Building {idx+1}/{len(filtered_dataset)}: {instance_id_to_test_main} ---")

        new_image_name_base = f"swebench/sweb.eval.x86_64.{instance_id_to_test_main.lower().replace('/', '_').replace('.', '_')}"
        new_image_name_base = new_image_name_base.replace("__", "_1776_")  # Ensure double underscores are replaced
        new_image_tag = "latest" # Consider making tag more unique, e.g., with a timestamp or run_id
        full_image_name = f"{new_image_name_base}:{new_image_tag}"

        if image_existence_check(full_image_name):
            print(f"Image {full_image_name} already exists. Skipping build.")
            continue

        try:
            docker_client_main = docker.from_env()
            docker_client_main.ping()
            print("Docker client connected.")

            test_container_main = run_image_get_id(image_name="swebase:latest", detach=True, command=["sleep", "infinity"])

            if test_container_main is None:
                exit(-1)

            start_dynamic_main = time.time()
            committed_image, dynamic_result_main = reward_correctness_dynamic_env(
                container=test_container_main,
                client=docker_client_main,
                patch=test_patch_content_main,
                instance=test_instance_dict_main,
                process_id="main_test_proc",
            )
            end_dynamic_main = time.time()

            print(f"\n--- Dynamic Env Test Result (Refactored) ---")
            print(f"Instance ID: {instance_id_to_test_main}")
            print(f"Evaluation Result (Dynamic Env): {dynamic_result_main}")
            print(f"Time taken for dynamic evaluation: {end_dynamic_main - start_dynamic_main:.2f} seconds")

            if dynamic_result_main == 0.0 and committed_image != None:
                print(f"Dynamic evaluation failed for instance {instance_id_to_test_main}.")
                client = docker.from_env()
                print(f"Attempting to delete image: {committed_image}")
                image = client.images.get(committed_image)
                image.remove(force=False)
            
            stop_and_remove_docker_container(test_container_main.id)

        except Exception as main_e_test:
            print(f"\n--- Error during dynamic env test in __main__ (Refactored) ---")
            traceback.print_exc()
