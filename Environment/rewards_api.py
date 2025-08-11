from swebench.harness.constants import (
    APPLY_PATCH_FAIL,
    APPLY_PATCH_PASS,
    DOCKER_PATCH,
    DOCKER_USER,
    DOCKER_WORKDIR,
    INSTANCE_IMAGE_BUILD_DIR,
    KEY_MODEL,
    KEY_PREDICTION,
    LOG_REPORT,
    LOG_INSTANCE,
    LOG_TEST_OUTPUT,
    RUN_EVALUATION_LOG_DIR,
    UTF8,
    SWEbenchInstance
)
from swebench.harness.docker_utils import (
    cleanup_container,
    copy_to_container,
    exec_run_with_timeout,
    remove_image,
)
from swebench.harness.docker_build import (
    BuildImageError,
    build_container,
    close_logger,
    setup_logger
)
from swebench.harness.grading import get_eval_report
from swebench.harness.test_spec.test_spec import make_test_spec, TestSpec
from swebench.harness.utils import EvaluationError
from pathlib import Path, PurePosixPath
import traceback

import asyncio

import docker
from datasets import load_dataset
from verl import DataProto
import torch
import json

import time

GIT_APPLY_CMDS = [
    "git apply --verbose",
    "git apply --verbose --reject",
    "patch --batch --fuzz=5 -p1 -i",
]


def split_binary_tensor(tensor: torch.Tensor) -> list:
    assert tensor.dim() == 1    
    if len(tensor) == 0:
        return []
    changes = torch.where(tensor[:-1] != tensor[1:])[0] + 1
    changes = changes.tolist()
    split_indices = [0] + changes + [len(tensor)]
    segments = []
    for i in range(len(split_indices)-1):
        start = split_indices[i]
        end = split_indices[i+1]
        segments.append(len(tensor[start:end]))
    return segments

def run_instance(
    test_spec: TestSpec,
    pred: dict,
    rm_image: bool,
    force_rebuild: bool,
    client: docker.DockerClient,
    run_id: str,
    timeout: int | None = None,
    rewrite_reports: bool = False,
):
    """
    Run a single instance with the given prediction.

    Args:
        test_spec (TestSpec): TestSpec instance
        pred (dict): Prediction w/ model_name_or_path, model_patch, instance_id
        rm_image (bool): Whether to remove the image after running
        force_rebuild (bool): Whether to force rebuild the image
        client (docker.DockerClient): Docker client
        run_id (str): Run ID
        timeout (int): Timeout for running tests
        rewrite_reports (bool): True if eval run is just to reformat existing report
    """
    # Set up logging directory
    instance_id = test_spec.instance_id
    model_name_or_path = pred.get(KEY_MODEL, "None").replace("/", "__")
    log_dir = RUN_EVALUATION_LOG_DIR / run_id / model_name_or_path / instance_id

    # Set up report file
    report_path = log_dir / LOG_REPORT
    if rewrite_reports:
        test_output_path = log_dir / LOG_TEST_OUTPUT
        if not test_output_path.exists():
            raise ValueError(f"Test output file {test_output_path} does not exist")
        report = get_eval_report(
            test_spec=test_spec,
            prediction=pred,
            test_log_path=test_output_path,
            include_tests_status=True,
        )
        # Write report to report.json
        with open(report_path, "w") as f:
            f.write(json.dumps(report, indent=4))
        return instance_id, report
    # if report_path.exists():
    #     return instance_id, json.loads(report_path.read_text())

    if not test_spec.is_remote_image:
        # Link the image build dir in the log dir
        build_dir = INSTANCE_IMAGE_BUILD_DIR / test_spec.custom_instance_image_key.replace(
            ":", "__"
        )
        image_build_link = log_dir / "image_build_dir"
        if not image_build_link.exists():
            try:
                # link the image build dir in the log dir
                image_build_link.symlink_to(
                    build_dir.absolute(), target_is_directory=True
                )
            except:
                # some error, idk why
                pass

    # Set up logger
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / LOG_INSTANCE
    logger = setup_logger(instance_id, log_file)

    # Run the instance
    container = None
    try:
        # Build + start instance container (instance image should already be built)
        container = build_container(
            test_spec, client, run_id, logger, rm_image, force_rebuild
        )
        container.start()
        logger.info(f"Container for {instance_id} started: {container.id}")

        # Copy model prediction as patch file to container
        patch_file = Path(log_dir / "patch.diff")
        patch_file.write_text(pred[KEY_PREDICTION] or "")
        logger.info(
            f"Intermediate patch for {instance_id} written to {patch_file}, now applying to container..."
        )
        copy_to_container(container, patch_file, PurePosixPath(DOCKER_PATCH))

        # Attempt to apply patch to container (TODO: FIX THIS)
        applied_patch = False
        for git_apply_cmd in GIT_APPLY_CMDS:
            val = container.exec_run(
                f"{git_apply_cmd} {DOCKER_PATCH}",
                workdir=DOCKER_WORKDIR,
                user=DOCKER_USER,
            )
            if val.exit_code == 0:
                logger.info(f"{APPLY_PATCH_PASS}:\n{val.output.decode(UTF8)}")
                applied_patch = True
                break
            else:
                logger.info(f"Failed to apply patch to container: {git_apply_cmd}")
        if not applied_patch:
            logger.info(f"{APPLY_PATCH_FAIL}:\n{val.output.decode(UTF8)}")
            raise EvaluationError(
                instance_id,
                f"{APPLY_PATCH_FAIL}:\n{val.output.decode(UTF8)}",
                logger,
            )

        # Get git diff before running eval script
        git_diff_output_before = (
            container.exec_run(
                "git -c core.fileMode=false diff", workdir=DOCKER_WORKDIR
            )
            .output.decode(UTF8)
            .strip()
        )
        logger.info(f"Git diff before:\n{git_diff_output_before}")

        eval_file = Path(log_dir / "eval.sh")
        eval_file.write_text(test_spec.eval_script)
        logger.info(
            f"Eval script for {instance_id} written to {eval_file}; copying to container..."
        )
        copy_to_container(container, eval_file, PurePosixPath("/eval.sh"))

        # Run eval script, write output to logs
        test_output, timed_out, total_runtime = exec_run_with_timeout(
            container, "/bin/bash /eval.sh", timeout
        )
        test_output_path = log_dir / LOG_TEST_OUTPUT
        logger.info(f"Test runtime: {total_runtime:_.2f} seconds")
        with open(test_output_path, "w") as f:
            f.write(test_output)
            logger.info(f"Test output for {instance_id} written to {test_output_path}")
            if timed_out:
                f.write(f"\n\nTimeout error: {timeout} seconds exceeded.")
                raise EvaluationError(
                    instance_id,
                    f"Test timed out after {timeout} seconds.",
                    logger,
                )

        # Get git diff after running eval script (ignore permission changes)
        git_diff_output_after = (
            container.exec_run(
                "git -c core.fileMode=false diff", workdir=DOCKER_WORKDIR
            )
            .output.decode(UTF8)
            .strip()
        )

        # Check if git diff changed after running eval script
        logger.info(f"Git diff after:\n{git_diff_output_after}")
        if git_diff_output_after != git_diff_output_before:
            logger.info("Git diff changed after running eval script")

        # Get report from test output
        logger.info(f"Grading answer for {instance_id}...")
        report = get_eval_report(
            test_spec=test_spec,
            prediction=pred,
            test_log_path=test_output_path,
            include_tests_status=True,
        )
        logger.info(
            f"report: {report}\n"
            f"Result for {instance_id}: resolved: {report[instance_id]['resolved']}"
        )

        # Write report to report.json
        with open(report_path, "w") as f:
            f.write(json.dumps(report, indent=4))
        return instance_id, report
    except EvaluationError as e:
        error_msg = traceback.format_exc()
        logger.info(error_msg)
        print(e)
    except BuildImageError as e:
        error_msg = traceback.format_exc()
        logger.info(error_msg)
        print(e)
    except Exception as e:
        error_msg = (
            f"Error in evaluating model for {instance_id}: {e}\n"
            f"{traceback.format_exc()}\n"
            f"Check ({logger.log_file}) for more information."
        )
        logger.error(error_msg)
    finally:
        # Remove instance container + image, close logger
        cleanup_container(client, container, logger)
        if rm_image:
            remove_image(client, test_spec.custom_instance_image_key, logger)
        close_logger(logger)
    return

async def verification_swebench(rollout):
    start = time.time()
    last_step = rollout.stepwise[-1]

    if last_step.action is None:
        return -2
    
    if last_step.status.failure_parsing == False \
        and last_step.status.failure_tool_usage == False \
        and last_step.status.finished == True \
        and last_step.action.name == 'submit':
        patch = last_step.tool_response
    else:
        return -2

    print("patch len: {}".format(len(patch)))
    if len(patch) == 0:
        return -1

    try:
        client = docker.from_env()
        instance = SWEbenchInstance(**rollout.env.meta)
        test_spec = make_test_spec(
            instance, namespace="swebench", instance_image_tag="latest"
        )
    except Exception as e:
        print('Error in loading test spec:', e)
        return 0

    tags = sum([image.tags for image in client.images.list(all=True)], [])
    if test_spec.custom_instance_image_key not in tags:
        raise FileNotFoundError(
            f"Image {test_spec.custom_instance_image_key} not found in local docker images."
        )
    
    pred = {
        "model_name_or_path": "default",
        "model_patch": patch,
        "instance_id": test_spec.instance_id
    }
    try:
        print("[Swebench Outcome Reward] Running instance...")
        # --- Offload the blocking run_instance call ---
        instance_id, report = await asyncio.to_thread(
            run_instance, # The function to run in a thread
            test_spec=test_spec,
            pred=pred,
            client=client, # Pass necessary arguments
            rm_image=False,
            force_rebuild=False,
            run_id="default",
            timeout=1800,
            rewrite_reports=False
        )
    except Exception as e:
        return 0
    duration = time.time() - start
    print("[Swebench Outcome Reward] Instance run time: {:.2f} seconds".format(duration))
    if instance_id == None or report == None:
        return 0
    if "tests_status" not in report[instance_id].keys():
        return 0
    status = report[instance_id]['tests_status']
    for _, value in status.items():
        if len(value['failure']) > 0:
            return 0
    return 10

async def sub_reward_correctness_swebench(rollouts):
    start = time.time()
    tasks = []
    for rollout in rollouts:
        task = asyncio.create_task(verification_swebench(rollout=rollout))
        tasks.append(task)
    rewards = await asyncio.gather(*tasks)
    print("[Swebench Outcome Reward] All instances run time: {:.2f} seconds".format(time.time() - start))
    return rewards

def reward_correctness_swebench(batch: DataProto):
    reward_tensors = torch.zeros_like(batch.batch['response_mask'], dtype=torch.float)
    rewards = asyncio.run(sub_reward_correctness_swebench(batch.non_tensor_batch['rollouts']))
    for i in range(reward_tensors.shape[0]):
        split_tensor_indices = split_binary_tensor(batch.batch['response_mask'][i])
        last_response_position = reward_tensors.shape[1] - split_tensor_indices[-1] - 1
        reward_tensors[i, last_response_position] = rewards[i]
    return reward_tensors, rewards

def reward_formatting_swe(batch: DataProto, rewards: list):
    reward_tensors = torch.zeros_like(batch.batch['response_mask'], dtype=torch.float)
    for i in range(reward_tensors.shape[0]):
        if rewards[i] <= -1:
            continue
        split_tensor_indices = split_binary_tensor(batch.batch['response_mask'][i])
        stepwise_response = batch.non_tensor_batch["rollouts"][i].stepwise
        for idx in range(len(stepwise_response)):
            if stepwise_response[idx].status.failure_parsing == False:
                reward_tensors[i, sum(split_tensor_indices[:2*idx+1])-1] = 1
            else:
                reward_tensors[i, sum(split_tensor_indices[:2*idx+1])-1] = 0
    return reward_tensors

def reward_action_swe(batch: DataProto, rewards: list):
    reward_tensors = torch.zeros_like(batch.batch['response_mask'], dtype=torch.float)
    for i in range(reward_tensors.shape[0]):
        if rewards[i] <= -1:
            continue
        split_tensor_indices = split_binary_tensor(batch.batch['response_mask'][i])
        stepwise_response = batch.non_tensor_batch["rollouts"][i].stepwise
        for idx in range(len(stepwise_response)):
            if stepwise_response[idx].status.failure_tool_usage == False and stepwise_response[idx].status.failure_parsing == False:
                reward_tensors[i, sum(split_tensor_indices[:2*idx+1])-1] = 1
            else:
                reward_tensors[i, sum(split_tensor_indices[:2*idx+1])-1] = 0
    return reward_tensors

def reward_action_penalty_swe(batch: DataProto, rewards: list):
    reward_tensors = torch.zeros_like(batch.batch['response_mask'], dtype=torch.float)
    for i in range(reward_tensors.shape[0]):
        if rewards[i] <= -1:
            continue
        split_tensor_indices = split_binary_tensor(batch.batch['response_mask'][i])
        stepwise_response = batch.non_tensor_batch["rollouts"][i].stepwise
        for idx in range(len(stepwise_response)):
            if stepwise_response[idx].action == None:
                reward_tensors[i, sum(split_tensor_indices[:2*idx+1])-1] = 0
            elif stepwise_response[idx].action.name == "websearch":
                reward_tensors[i, sum(split_tensor_indices[:2*idx+1])-1] = 0.1
            else:
                reward_tensors[i, sum(split_tensor_indices[:2*idx+1])-1] = 0.2

    return reward_tensors

def reward_swe(batch: DataProto):
    import time
    start = time.time()
    print("[Reward] outcome started.")

    reward1, rewards = reward_correctness_swebench(batch)
    time1 = time.time()
    print("[Reward] Outcome Finished. Duration: {:.2f}".format(time1-start))
    print("[Reward] Outcome: {}".format(torch.sum(reward1, dim=-1)))

    reward2 = reward_formatting_swe(batch, rewards)
    time2 = time.time()
    print("[Reward] Formatting Finished. Duration: {:.2f}".format(time2-time1))
    print("[Reward] Formatting: {}".format(torch.sum(reward2, dim=-1)))

    reward3 = reward_action_swe(batch, rewards)
    time3 = time.time()
    print("[Reward] Action Finished. Duration: {:.2f}".format(time3-time2))
    print("[Reward] Action: {}".format(torch.sum(reward3, dim=-1)))

    reward4 = reward_action_penalty_swe(batch, rewards)
    time4 = time.time()
    print("[Reward] Action Penalty Finished. Duration: {:.2f}".format(time4-time3))

    reward = reward1 + reward2 + reward3 + reward4
    return reward


def filter_date(data):
    from datetime import datetime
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


if __name__ == "__main__":
    dataset = load_dataset("path_to_SWE-bench_Extra", split="train")
    dataset = dataset.filter(filter_date)

    item = dataset[1]

    docker_name = f"swebench/sweb.eval.x86_64.{item['instance_id'].lower().replace('/', '_').replace('.', '_')}"

    client = docker.from_env()
    # if docker_name not in sum([image.tags for image in client.images.list(all=True)], []):
    #     print(f"Image {docker_name} not found in local docker images.")
    #     continue

    patch = item['patch']

    import time
    start = time.time()
    reward1 = reward_correctness_swebench(patch, node_id="1", rank_id="1", process_id="1", instance=item, run_id="node1-thread1")
    # reward2 = reward_correctness_swebench(instance['test_patch'], instance, "node1-thread2")
    print("Time: {}".format(time.time()-start))
    print(reward1)
