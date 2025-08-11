import docker
import shlex
import time
import traceback
from pathlib import Path
import os
import io
import tarfile
import subprocess

# Imports that might be needed from swebench
from swebench.harness.test_spec.test_spec import TestSpec # For type hinting

def get_repo_url(repo_name: str) -> str:
    if not repo_name.startswith("http"):
        return f"https://github.com/{repo_name}.git"
    return repo_name

def archive_directory_contents(host_path: str) -> io.BytesIO:
    fh = io.BytesIO()
    with tarfile.open(fileobj=fh, mode='w:gz') as tar:
        for item in os.listdir(host_path):
            full_item_path = os.path.join(host_path, item)
            tar.add(full_item_path, arcname=item)
    fh.seek(0)
    return fh

def _log_command_exec(log_file_path: Path, 
                      cmd_str: str, 
                      exit_code: int, 
                      output: str | None = None, 
                      cmd_output_val: str | None = None, 
                      workdir: str | None = None, 
                      env_name: str | None = None, 
                      context_msg: str = ""
                      ):
    
    log_message = cmd_output_val if cmd_output_val is not None else output
    if log_message is None:
        log_message = "[No specific message or output captured]"
    
    detailed_output_str = ""
    if output is not None and output != log_message:
        detailed_output_str = f"--- Detailed Output ---\n{str(output).strip()}\n"

    try:
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*15} CMD START: {context_msg or cmd_str} {'='*15}\n")
            if context_msg and context_msg != cmd_str:
                    f.write(f"RAW_CMD: {cmd_str}\n")
            f.write(f"WORKDIR: {workdir or 'N/A'}\n")
            if env_name:
                f.write(f"IN_ENV: {env_name}\n")
            f.write(f"EXIT_CODE: {exit_code}\n")
            f.write(f"--- MESSAGE ---\n{str(log_message).strip()}\n")
            if detailed_output_str:
                f.write(detailed_output_str)
            f.write(f"{'='*15} CMD END {'='*15}\n")
    except Exception as e_log:
        print(f"[CRITICAL_LOGGING_ERROR] Failed to write to log file {log_file_path}: {e_log}")
        print(f"[ORIGINAL_LOG_ATTEMPT] CONTEXT: {context_msg}, CMD: {cmd_str}, EXIT_CODE: {exit_code}, MSG: {log_message}")

def run_in_container(
        client: docker.DockerClient, 
        container: docker.models.containers.Container, 
        cmd, 
        workdir=None,
        check=True, 
        timeout=300, 
        env_vars=None
    ):
    cmd_str_for_log = ' '.join(shlex.quote(str(c)) for c in cmd) if isinstance(cmd, list) else cmd
    try:
        container.reload()
        if container.status != 'running':
             raise RuntimeError(f"Container '{container.name}' is not running (status: {container.status}). Cannot execute command.")
    except docker.errors.NotFound:
         raise RuntimeError(f"Container '{container.name}' not found. Cannot execute command.")
    except Exception as e:
         raise RuntimeError(f"Error checking container status: {e}")

    output = ""
    exit_code = -1 
    exec_id = None
    op_start_time = time.time()

    try:
        exec_instance = client.api.exec_create(container.id, cmd=cmd, workdir=workdir, tty=False, environment=env_vars)
        exec_id = exec_instance['Id']
        exec_output_stream = client.api.exec_start(exec_id, stream=True, demux=False)

        for line in exec_output_stream:
             if time.time() - op_start_time > timeout:
                  timeout_message = f"\n[RUN_IN_CONTAINER_TIMEOUT] Command '{cmd_str_for_log}' exceeded timeout ({timeout}s) during output streaming.\n"
                  output += timeout_message
                  raise TimeoutError(f"Command execution timed out after {timeout} seconds for: {cmd_str_for_log}")
             line_str = line.decode('utf-8', errors='replace')
             output += line_str
        inspect_info = client.api.exec_inspect(exec_id)
        exit_code = inspect_info['ExitCode']
    except TimeoutError:
        if "[RUN_IN_CONTAINER_TIMEOUT]" not in output:
            output += f"\n[RUN_IN_CONTAINER_TIMEOUT] Command '{cmd_str_for_log}' timed out after {timeout} seconds (inspected).\n"
        exit_code = 137 
        if check:
            raise 
    except Exception as e:
        current_output_addition = f"\n[RUN_IN_CONTAINER_EXCEPTION] Command '{cmd_str_for_log}' failed: {type(e).__name__}: {e}\n{traceback.format_exc()}\n"
        output += current_output_addition
        if exec_id:
            try:
                inspect_info = client.api.exec_inspect(exec_id)
                exit_code = inspect_info['ExitCode'] if inspect_info['ExitCode'] is not None else -1
            except Exception:
                exit_code = -1
        else:
            exit_code = -1
        if check:
            raise RuntimeError(f"Command failed with exit code {exit_code}: {cmd_str_for_log}\nOutput:\n{output}") from e
    if check and exit_code != 0:
        raise RuntimeError(f"Command failed with exit code {exit_code}: {cmd_str_for_log}\nOutput:\n{output}")
    return output, exit_code

def copy_str_to_container(
        client: docker.DockerClient, 
        container: docker.models.containers.Container,
        content: str, 
        container_path: str,
        log_file_path_for_copy: Path # To log internal ops of copy
    ):
    try:
        # Create the directory for the target file in the container if it doesn't exist
        container_dir = os.path.dirname(container_path)
        if container_dir and container_dir != '/':
            # Use a direct call to run_in_container for this utility operation
            # Logging for this specific mkdir can be basic or use _log_command_exec if refined
            mkdir_output, mkdir_ec = run_in_container(
                client=client, 
                container=container, 
                cmd=["mkdir", "-p", container_dir], 
                check=False
            )
            if mkdir_ec != 0:
                # Log this failure
                _log_command_exec(
                    log_file_path=log_file_path_for_copy, 
                    cmd_str=f"mkdir -p {container_dir}", 
                    exit_code=mkdir_ec, 
                    output=mkdir_output, 
                    context_msg="[copy_str_to_container] Failed to create dir"
                )
                raise RuntimeError(f"[copy_str_to_container] Failed to create directory {container_dir} in container. Output: {mkdir_output}")

        # Using /bin/sh -c ensures redirection works.
        # Using echo -n prevents adding an extra newline at the end of the file.
        echo_cmd_str = f"echo -n {shlex.quote(content)} > {shlex.quote(container_path)}"
        cmd_list = ["/bin/sh", "-c", echo_cmd_str]
        
        copy_output, copy_ec = run_in_container(
            client=client, 
            container=container, 
            cmd=cmd_list, 
            check=True, 
            timeout=60
        ) # check=True
        # Log success/failure if needed, though run_in_container would raise on failure if check=True
        _log_command_exec(
            log_file_path=log_file_path_for_copy, 
            cmd_str=echo_cmd_str, 
            exit_code=copy_ec, 
            output=copy_output, 
            context_msg=f"[copy_str_to_container] Copied to {container_path}"
        )

    except Exception as e:
        # Log the exception
        _log_command_exec(
            log_file_path=log_file_path_for_copy, 
            cmd_str=f"copy_str_to_container to {container_path}", 
            exit_code=-1, 
            output=str(e), 
            context_msg="[copy_str_to_container] EXCEPTION"
        )
        raise # Re-throw the exception to be handled by the caller

def find_test_command(eval_script_list: list[str]) -> tuple[str | None, list[str], list[str]]:
    test_command = None
    pre_test_commands = []
    post_test_commands = []
    found_test = False
    test_keywords = ["pytest", "python -m unittest", "python setup.py test", "tox", "nosetests"]
    for cmd in eval_script_list:
        if not found_test:
            is_test_cmd = False
            for keyword in test_keywords:
                 if keyword in cmd.split() or f" {keyword}" in cmd:
                    is_test_cmd = True
                    break
            if is_test_cmd and ": '>>>>> Start Test Output'" not in cmd:
                test_command = cmd
                found_test = True
            else:
                pre_test_commands.append(cmd)
        else:
            post_test_commands.append(cmd)
    pre_test_commands = [c for c in pre_test_commands if ": '>>>>>" not in c]
    post_test_commands = [c for c in post_test_commands if ": '>>>>>" not in c]
    return test_command, pre_test_commands, post_test_commands

def _commit_container_to_image(
    container: docker.models.containers.Container,
    instance_id: str,
    log_file_path: Path, # Pass the specific log file path
    # subprocess_module and traceback_module are standard imports, can be used directly
):
    committed_image_name = None
    if container and hasattr(container, 'id'):
        try:
            new_image_name_base = f"swebench/sweb.eval.x86_64.{instance_id.lower().replace('/', '_').replace('.', '_')}"
            new_image_name_base = new_image_name_base.replace("__", "_1776_")  # Ensure double underscores are replaced
            new_image_tag = "latest" # Consider making tag more unique, e.g., with a timestamp or run_id
            full_image_name = f"{new_image_name_base}:{new_image_tag}"
            
            _log_command_exec(
                log_file_path=log_file_path,
                cmd_str=f"# Attempting to commit container {container.id} to image {full_image_name}",
                exit_code=0,
                cmd_output_val=f"Preparing to commit container {container.id} to {full_image_name}",
            )
            
            commit_cmd_list = ["docker", "commit", container.id, full_image_name]
            process = subprocess.run(
                commit_cmd_list, 
                capture_output=True, 
                text=True, 
                check=False
            )

            if process.returncode == 0:
                log_output = f"Successfully committed image: {full_image_name}\nCommit ID (Image ID): {process.stdout.strip()}"
                _log_command_exec(
                    log_file_path=log_file_path, 
                    cmd_str=" ".join(commit_cmd_list), 
                    exit_code=process.returncode, 
                    output=log_output, 
                    cmd_output_val=log_output
                )
                # print(f"INFO: Successfully committed container {container.id} to image {full_image_name}")
                committed_image_name = full_image_name
            else:
                log_output = (
                    f"Failed to commit image: {full_image_name}\n"
                    f"Stdout: {process.stdout.strip()}\n"
                    f"Stderr: {process.stderr.strip()}"
                )
                _log_command_exec(
                    log_file_path=log_file_path, 
                    cmd_str=" ".join(commit_cmd_list), 
                    exit_code=process.returncode, 
                    output=log_output, 
                    cmd_output_val=log_output
                )
                # print(f"ERROR: Failed to commit container {container.id} to image {full_image_name}. RC: {process.returncode}")
        except Exception as e:
            error_msg = f"Exception during container commit for {instance_id}: {e}\nTraceback: {traceback.format_exc()}"
            _log_command_exec(
                log_file_path=log_file_path, 
                cmd_str=f"# Exception during container commit for {instance_id}", 
                exit_code=1, 
                output=error_msg, 
                cmd_output_val=error_msg
            )
            # print(f"ERROR: {error_msg}")
    else:
        no_commit_msg = f"# Skipping container commit for {instance_id} as container object or ID is not available."
        _log_command_exec(
            log_file_path=log_file_path, 
            cmd_str=no_commit_msg, 
            exit_code=0, 
            cmd_output_val=no_commit_msg
        )
        # print(f"INFO: {no_commit_msg}")
    return committed_image_name

def _install_swe_rex(
    docker_client: docker.DockerClient,
    container: docker.models.containers.Container,
    local_swe_rex_repo_path: str | None,
    workflow_repo_path: str, # Base path like /testbed
    target_dir_name: str, # Specific subdir name for SWE-ReX, e.g., "SWE-ReX_Install_Dir"
    conda_env_name: str,
    proxy_vars: list[str] | None,
    log_path: Path,
):
    """
    Handles the installation of SWE-ReX from a local path into the container.
    """
    _log_command_exec(
        log_file_path=log_path, 
        cmd_str="SWE-ReX Installation Phase", 
        exit_code=0,
        cmd_output_val="Starting SWE-ReX installation phase.", 
        workdir="/", 
        context_msg="SWE_REX_PHASE_START"
    )
    
    container_swe_rex_full_path = os.path.join(workflow_repo_path, target_dir_name)

    if local_swe_rex_repo_path and os.path.isdir(local_swe_rex_repo_path):
        _log_command_exec(
            log_file_path=log_path,
            cmd_str=f"SWE-ReX Setup: Attempt copy from {local_swe_rex_repo_path} to {container_swe_rex_full_path}",
            exit_code=0, 
            cmd_output_val="Starting local copy of SWE-ReX...",
            workdir="/",
            context_msg="SWE_REX_LOCAL_COPY_ATTEMPT"
        )
        swe_rex_tar_stream = None
        try:
            # 1. Ensure target directory exists in container
            mkdir_swe_rex_target_cmd = ["mkdir", "-p", container_swe_rex_full_path]
            out_mkdir_swerex, ec_mkdir_swerex = run_in_container(
                client=docker_client, 
                container=container, 
                cmd=mkdir_swe_rex_target_cmd, 
                check=False, 
                timeout=30
            )
            _log_command_exec(
                log_file_path=log_path, 
                cmd_str=' '.join(shlex.quote(str(c)) for c in mkdir_swe_rex_target_cmd), 
                exit_code=ec_mkdir_swerex, 
                output=out_mkdir_swerex, 
                context_msg=f"Create SWE-ReX target dir {container_swe_rex_full_path}"
            )
            
            if ec_mkdir_swerex != 0:
                _log_command_exec(
                    log_file_path=log_path, 
                    cmd_str="SWE-ReX Setup", 
                    exit_code=ec_mkdir_swerex, 
                    cmd_output_val=f"Failed to create SWE-ReX target directory {container_swe_rex_full_path}. Aborting SWE-ReX setup.", 
                    workdir="/", 
                    context_msg="SWE_REX_MKDIR_FAIL"
                )
                # Critical failure, raise to stop further processing if dir creation is essential
                raise RuntimeError(f"Failed to create SWE-ReX target directory {container_swe_rex_full_path} in container.")
            
            # 2. Archive and copy
            swe_rex_tar_stream = archive_directory_contents(local_swe_rex_repo_path)
            container.put_archive(path=container_swe_rex_full_path, data=swe_rex_tar_stream)
            _log_command_exec(
                log_file_path=log_path,
                cmd_str=f"SWE-ReX Local Copy: {local_swe_rex_repo_path} to {container_swe_rex_full_path}",
                exit_code=0, 
                cmd_output_val=f"Successfully copied SWE-ReX archive to {container_swe_rex_full_path}.",
                workdir=container_swe_rex_full_path,
                context_msg="SWE_REX_LOCAL_COPY_SUCCESS"
            )

            # 3. Install SWE-ReX using pip install .
            pip_install_swerex_cmd = ["conda", "run", "-n", conda_env_name, "pip", "install", "--no-cache-dir", "."] # Added --no-cache-dir
            cmd_str_pip_install_log = ' '.join(shlex.quote(str(c)) for c in pip_install_swerex_cmd)
            
            out_pip_swerex, ec_pip_swerex = run_in_container(
                client=docker_client,
                container=container,
                cmd=pip_install_swerex_cmd,
                workdir=container_swe_rex_full_path,
                check=True, # Will raise RuntimeError on non-zero exit code
                timeout=300,
                env_vars=proxy_vars
            )
            _log_command_exec(
                log_file_path=log_path,
                cmd_str=cmd_str_pip_install_log,
                exit_code=ec_pip_swerex, 
                output=out_pip_swerex,
                workdir=container_swe_rex_full_path,
                env_name=conda_env_name,
                context_msg="SWE_REX_PIP_INSTALL_EXEC"
            )
            _log_command_exec(
                log_file_path=log_path, 
                cmd_str="SWE-ReX Installation", 
                exit_code=0, 
                cmd_output_val="SWE-ReX installed successfully from local copy.", 
                context_msg="SWE_REX_INSTALL_COMPLETE_LOCAL"
            )

            # 4. Delete SWE-ReX
            delete_swerex_cmd = ["rm", "-rf", container_swe_rex_full_path]
            cmd_str_delete_log = ' '.join(shlex.quote(str(c)) for c in pip_install_swerex_cmd)
            out_delete_swerex, ec_delete_swerex = run_in_container(
                client=docker_client,
                container=container,
                cmd=delete_swerex_cmd,
                check=True, # Will raise RuntimeError on non-zero exit code
                timeout=300,
                env_vars=proxy_vars
            )
            _log_command_exec(
                log_file_path=log_path,
                cmd_str=cmd_str_delete_log,
                exit_code=ec_delete_swerex, 
                output=out_delete_swerex,
                workdir=container_swe_rex_full_path,
                env_name=conda_env_name,
                context_msg="SWE_REX_DELETE_EXEC"
            )
        except Exception as e_swerex_local:
            _log_command_exec(
                log_file_path=log_path,
                cmd_str="SWE-ReX Local Installation Error",
                exit_code=-1, 
                output=f"Error during SWE-ReX local installation: {e_swerex_local}\\n{traceback.format_exc()}",
                workdir=container_swe_rex_full_path if 'container_swe_rex_full_path' in locals() else workflow_repo_path,
                context_msg="SWE_REX_LOCAL_INSTALL_EXCEPTION"
                )
            raise # Re-throw the caught exception (could be from run_in_container or other steps)
        finally:
            if swe_rex_tar_stream:
                swe_rex_tar_stream.close()
    else:
        if not local_swe_rex_repo_path:
            skip_reason = "local_swe_rex_repo_path not provided"
        else:
         
            skip_reason = f"local_swe_rex_repo_path '{local_swe_rex_repo_path}' is not a valid directory"
        _log_command_exec(
            log_file_path=log_path,
            cmd_str="SWE-ReX Installation Skipped",
            exit_code=0,
            cmd_output_val=f"Skipping SWE-ReX installation. Reason: {skip_reason}.",
            workdir="/",
            context_msg="SWE_REX_SKIPPED_NO_LOCAL_PATH"
        )
    
    _log_command_exec(
        log_file_path=log_path, 
        cmd_str="SWE-ReX Installation Phase", 
        exit_code=0, 
        cmd_output_val="SWE-ReX installation phase finished.", 
        workdir="/", 
        context_msg="SWE_REX_PHASE_END"
    )

def build_and_evaluate_instance(
    docker_client: docker.DockerClient,
    base_container: docker.models.containers.Container,
    process_id_str: str,
    local_repo_cache_base: str,
    local_swe_rex_repo_path: str | None,
    http_proxy_url: str | None,
    cmd_logs_base_dir: Path, # Base directory for logs
    instance: dict, # Parsed Instance object
    test_spec: TestSpec,            # Parsed TestSpec object
    eval_timeout_seconds: int = 1800
) -> tuple[str | None, float]:
    """
    Sets up the environment in the container, runs scripts, applies patch,
    executes tests, commits the image, and returns image tag and result.
    """
    instance_id = instance["instance_id"]# Or instance_data.get("instance_id")
    
    # Ensure cmd_logs_base_dir exists
    cmd_logs_base_dir.mkdir(parents=True, exist_ok=True)
    instance_log_file_name = f"cmd_log_{instance_id.replace('/', '_').replace('.', '_')}_{process_id_str}.txt"
    instance_command_log_path = cmd_logs_base_dir / instance_log_file_name
    
    if instance_command_log_path.exists():
        instance_command_log_path.unlink()

    # --- Start of moved logic from reward_correctness_dynamic_env ---
    env_name = "testbed" # Standardized environment name

    if hasattr(test_spec, 'python_version') and test_spec.python_version:
        python_version_for_env = test_spec.python_version
    else:
        python_version_for_env = '3.9'

    repo_name = test_spec.repo
    base_commit = instance["base_commit"]
    
    repo_url = get_repo_url(repo_name) # Uses helper
    repo_dir_name = repo_name.replace('/', '__') # For local cache path
    
    WORKFLOW_REPO_PATH = "/testbed" # Standardized repo path in container
    workdir_repo = WORKFLOW_REPO_PATH
    
    local_repo_full_path_on_host = os.path.join(local_repo_cache_base, repo_dir_name)
    patch_path_container = f"/tmp/patch_{process_id_str}.diff"
    
    overall_result = 0.0
    committed_image_tag: str | None = None
    env_created = False # To track if conda env was created for cleanup
    start_time = time.time()
    
    if http_proxy_url:
        proxy_environment = [f"HTTP_PROXY={http_proxy_url}", f"HTTPS_PROXY={http_proxy_url}"] 
    else:
        proxy_environment = None

    # --- Nested execute_script_list function (copied and adapted) ---
    def execute_script_list(script_list, workdir=None, 
                            current_env_name=None, 
                            fail_fast=True, 
                            skip_clone_target_path: str | None = None, 
                            script_list_name="GenericList"):
        # This function uses run_in_container, _log_command_exec, copy_str_to_container which are defined in this file's scope.
        # It also needs client (docker_client), container (base_container), instance_command_log_path, start_time, eval_timeout_seconds, proxy_environment
        effective_conda_env = current_env_name
        for idx, cmd_str_orig in enumerate(script_list):
            cmd_str_stripped = cmd_str_orig.strip()
            context_log_msg = f"{script_list_name}[{idx}]: {cmd_str_orig[:100]}{'...' if len(cmd_str_orig)>100 else ''}"
            if skip_clone_target_path and "git clone" in cmd_str_stripped:
                try:
                    cmd_parts_clone = shlex.split(cmd_str_stripped)
                    if cmd_parts_clone[0] == "git" and cmd_parts_clone[1] == "clone":
                        clone_target_in_script = cmd_parts_clone[-1]
                        abs_clone_target_in_script = os.path.abspath(os.path.join(workdir or "/", clone_target_in_script))
                        if abs_clone_target_in_script == os.path.abspath(skip_clone_target_path):
                            _log_command_exec(
                                log_file_path=instance_command_log_path, 
                                cmd_str=cmd_str_orig, 
                                exit_code=0, 
                                cmd_output_val="Skipped redundant git clone.", 
                                workdir=workdir, 
                                context_msg=f"{script_list_name}[{idx}] SKIPPED CLONE"
                            )
                            continue
                except Exception as e_shlex_clone:
                    _log_command_exec(
                        log_file_path=instance_command_log_path, 
                        cmd_str=cmd_str_orig, 
                        exit_code=-1, 
                        output=f"Clone skip parsing error: {e_shlex_clone}", 
                        workdir=workdir, 
                        context_msg=f"{script_list_name}[{idx}] CLONE SKIP PARSE ERROR"
                    )
            
            if "<<" in cmd_str_stripped and ">" in cmd_str_stripped: 
                try:
                    parts_h = cmd_str_orig.split('>', 1)
                    command_part_h = parts_h[0].strip()
                    rest_h = parts_h[1]
                    delimiter_h = command_part_h.split()[-1].strip("'\"")
                    target_file_part_h = rest_h.split('\n', 1)[0].strip()
                    content_part_h = rest_h.split('\n', 1)[1].rsplit(delimiter_h, 1)[0]
                    target_file_container_h = ""
                    if target_file_part_h.startswith("$HOME"):
                        # To get HOME, we might need to run a command. Let's assume /root or a common path for now.
                        # For a more robust way, it might require an actual `echo $HOME` if scripts rely on it heavily.
                        # This part may need refinement if $HOME is critical and variable.
                        home_dir_out_h, _ = run_in_container(
                            client=docker_client, 
                            container=base_container, 
                            cmd=["pwd"], 
                            workdir="/", 
                            env_vars=proxy_environment, 
                            timeout=30, 
                            check=False
                        ) # Use docker_client, base_container
                        home_dir_h = "/root" if "root" in home_dir_out_h else "/home/user" # Simplified guess
                        target_file_container_h = target_file_part_h.replace("$HOME", home_dir_h.strip())

                    elif not target_file_part_h.startswith('/'):
                        target_file_container_h = os.path.abspath(os.path.join(workdir or ".", target_file_part_h))
                    else:
                        target_file_container_h = target_file_part_h
                    # copy_str_to_container needs: client, container, content, path, log_path
                    copy_str_to_container(
                        client=docker_client, 
                        container=base_container, 
                        content=content_part_h, 
                        container_path=target_file_container_h, 
                        log_file_path_for_copy=instance_command_log_path
                    ) 
                    _log_command_exec(
                        log_file_path=instance_command_log_path, 
                        cmd_str=cmd_str_orig, 
                        exit_code=0, 
                        cmd_output_val=f"Heredoc content copied to {target_file_container_h}",
                        workdir=workdir, 
                        context_msg=f"{script_list_name}[{idx}] HEREDOC HANDLED"
                    )
                    continue
                except Exception as e_heredoc:
                    _log_command_exec(
                        log_file_path=instance_command_log_path, 
                        cmd_str=cmd_str_orig, 
                        exit_code=-1, 
                        output=f"Heredoc handling error: {e_heredoc}", 
                        workdir=workdir, 
                        context_msg=f"{script_list_name}[{idx}] HEREDOC ERROR"
                    )
                    if fail_fast: 
                        raise
                    continue

            base_exec_shell = ["/bin/bash", "-e", "-c"]
            exec_cmd_list_final = []
            log_env_name_for_cmd = None

            if effective_conda_env and script_list_name != "EnvScriptList":
                activated_cmd_str = f"source /opt/miniconda3/etc/profile.d/conda.sh && conda activate {effective_conda_env} && {cmd_str_orig}"
                exec_cmd_list_final = base_exec_shell + [activated_cmd_str]
                log_env_name_for_cmd = effective_conda_env
            else:
                exec_cmd_list_final = base_exec_shell + [cmd_str_orig]
            
            cmd_to_log_str = ' '.join(shlex.quote(str(c)) for c in exec_cmd_list_final)
            op_elapsed_time = time.time() - start_time
            op_remaining_timeout = eval_timeout_seconds - op_elapsed_time # Use eval_timeout_seconds
            op_cmd_timeout_val = max(60, min(300, int(op_remaining_timeout - 30))) # Ensure int for safety
            
            cmd_output, exit_c = "", -1
            try:
                current_check_policy = fail_fast 
                # Use docker_client, base_container
                cmd_output, exit_c = run_in_container(
                    client=docker_client, 
                    container=base_container, 
                    cmd=exec_cmd_list_final, 
                    workdir=workdir, 
                    check=current_check_policy, 
                    timeout=op_cmd_timeout_val, 
                    env_vars=proxy_environment
                )
                _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str=cmd_to_log_str, 
                    exit_code=exit_c, 
                    output=cmd_output, 
                    workdir=workdir, 
                    env_name=log_env_name_for_cmd, 
                    context_msg=context_log_msg
                )
                if fail_fast and exit_c != 0:
                    raise RuntimeError(f"Command failed with exit code {exit_c} (fail_fast enforce): {cmd_to_log_str}")
            except RuntimeError as e_rt:
                # Ensure exit_c is set if run_in_container raised before setting it
                if hasattr(e_rt, 'args') and e_rt.args and isinstance(e_rt.args[0], str) and "exit code" in e_rt.args[0]:
                    try: 
                        # A bit fragile, depends on run_in_container's error message format
                        msg_parts = e_rt.args[0].split(':')
                        code_part = msg_parts[0].split()[-1]
                        exit_c = int(code_part)
                    except (IndexError, ValueError):
                        exit_c = -99 # Fallback if parsing fails
                else:
                    exit_c = -99 # Fallback if not found in message

                _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str=cmd_to_log_str, 
                    exit_code=exit_c, 
                    output=str(e_rt), 
                    workdir=workdir, 
                    env_name=log_env_name_for_cmd, 
                    context_msg=context_log_msg + " RUNTIME_ERROR"
                )
                if fail_fast: 
                    raise 
            except TimeoutError as e_to:
                exit_c = 137 # Standard timeout exit code
                _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str=cmd_to_log_str, 
                    exit_code=exit_c, 
                    output=str(e_to), 
                    workdir=workdir, 
                    env_name=log_env_name_for_cmd, 
                    context_msg=context_log_msg + " TIMEOUT_ERROR"
                )
                if fail_fast: 
                    raise
            except Exception as e_gen:
                 exit_c = -98 # Generic error
                 _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str=cmd_to_log_str, 
                    exit_code=exit_c, 
                    output=str(e_gen), 
                    workdir=workdir, 
                    env_name=log_env_name_for_cmd, 
                    context_msg=context_log_msg + " GENERIC_ERROR"
                )
                 if fail_fast: 
                    raise
    # --- End of execute_script_list ---

    try:
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str=f"Initial setup for {instance_id}", 
            exit_code=0, 
            cmd_output_val="Starting...", 
            context_msg="INSTANCE_START"
        )
        
        # --- Ensuring "testbed" Conda env ---
        cmd_list_rm_env = ["conda", "env", "remove", "-n", env_name, "-y"]
        cmd_out_rm, ec_rm = run_in_container(
            client=docker_client, 
            container=base_container, 
            cmd=cmd_list_rm_env, 
            check=False, 
            timeout=120, 
            env_vars=proxy_environment
        )
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str=' '.join(shlex.quote(str(c)) for c in cmd_list_rm_env), 
            exit_code=ec_rm, 
            output=cmd_out_rm, 
            workdir="/", 
            context_msg="Remove old testbed env"
        )

        # cmd_list_create_env = ["conda", "create", "-n", env_name, f"python={python_version_for_env}", "-y"]
        # cmd_out_create, ec_create = run_in_container(
        #     client=docker_client, 
        #     container=base_container, 
        #     cmd=cmd_list_create_env, 
        #     check=True, 
        #     timeout=180, 
        #     env_vars=proxy_environment
        # )
        # _log_command_exec(
        #     log_file_path=instance_command_log_path, 
        #     cmd_str=' '.join(shlex.quote(str(c)) for c in cmd_list_create_env), 
        #     exit_code=ec_create, 
        #     output=cmd_out_create, 
        #     workdir="/", 
        #     context_msg="Create testbed env"
        # )
        # env_created = True
        
        # --- Ensuring workflow repo path is clean ---
        cmd_list_mkdir_workflow = ["mkdir", "-p", WORKFLOW_REPO_PATH]
        cmd_out_mkdir_wf, ec_mkdir_wf = run_in_container(
            client=docker_client, 
            container=base_container, 
            cmd=cmd_list_mkdir_workflow, 
            check=False, 
            timeout=30
        ) # Should be check=True or handle error
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str=' '.join(shlex.quote(str(c)) for c in cmd_list_mkdir_workflow), 
            exit_code=ec_mkdir_wf, 
            output=cmd_out_mkdir_wf, 
            context_msg=f"Ensure {WORKFLOW_REPO_PATH} exists"
        )
        if ec_mkdir_wf != 0: 
            raise RuntimeError(f"Failed to create workflow directory {WORKFLOW_REPO_PATH}")

        shell_cmd_clear_workflow = f"cd {WORKFLOW_REPO_PATH} && rm -rf ./* .[!.]*" # Be careful with rm -rf
        cmd_list_clear_wf = ["/bin/sh", "-c", shell_cmd_clear_workflow]
        cmd_out_clear_wf, ec_clear_wf = run_in_container(
            client=docker_client, 
            container=base_container, 
            cmd=cmd_list_clear_wf, 
            check=False, 
            timeout=60
        ) # check=False is risky for rm -rf
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str=shell_cmd_clear_workflow, 
            exit_code=ec_clear_wf, 
            output=cmd_out_clear_wf, 
            workdir=WORKFLOW_REPO_PATH, 
            context_msg=f"Clear contents of {WORKFLOW_REPO_PATH}"
        )
        # Not checking ec_clear_wf, could hide issues.

        # --- Preparing Repository --- 
        copied_from_local = False
        if local_repo_cache_base and os.path.isdir(local_repo_full_path_on_host):
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=f"Attempt copy from {local_repo_full_path_on_host}", 
                exit_code=0, 
                cmd_output_val="Starting local copy...", 
                workdir=WORKFLOW_REPO_PATH, 
                context_msg="LOCAL_COPY_START"
            )
            tar_contents_stream = None
            try:
                tar_contents_stream = archive_directory_contents(local_repo_full_path_on_host)
                base_container.put_archive(path=WORKFLOW_REPO_PATH, data=tar_contents_stream)


                test_git_cmd = ["test", "-d", f"{WORKFLOW_REPO_PATH}/.git"]
                test_git_out, test_git_ec = run_in_container(
                    client=docker_client, 
                    container=base_container, 
                    cmd=test_git_cmd, 
                    check=False, 
                    timeout=30
                )
                _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str=' '.join(shlex.quote(str(c)) for c in test_git_cmd), 
                    exit_code=test_git_ec, 
                    output=test_git_out, 
                    workdir=WORKFLOW_REPO_PATH, 
                    context_msg="Verify Local Copy"
                )
                if test_git_ec == 0:
                    copied_from_local = True
                    _log_command_exec(
                        log_file_path=instance_command_log_path, 
                        cmd_str=f"Local copy to {WORKFLOW_REPO_PATH}", 
                        exit_code=0, 
                        cmd_output_val="Success", 
                        workdir=WORKFLOW_REPO_PATH, 
                        context_msg="LOCAL_COPY_SUCCESS"
                    )
                else:
                    _log_command_exec(
                        log_file_path=instance_command_log_path, 
                        cmd_str=f"Local copy to {WORKFLOW_REPO_PATH}", 
                        exit_code=test_git_ec, 
                        cmd_output_val=f"Verification failed (exit: {test_git_ec})", workdir=WORKFLOW_REPO_PATH, 
                        context_msg="LOCAL_COPY_VERIFY_FAIL"
                    )
            except Exception as e_copy_local:
                _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str=f"Local copy to {WORKFLOW_REPO_PATH}", 
                    exit_code=-1, 
                    output=str(e_copy_local), 
                    workdir=WORKFLOW_REPO_PATH, 
                    context_msg="LOCAL_COPY_EXCEPTION"
                )
            finally:
                if tar_contents_stream:
                    tar_contents_stream.close()
        
        if not copied_from_local:
            git_cmd_list_clone = ["git", "clone", "--no-filter", repo_url, WORKFLOW_REPO_PATH] # Ensure repo_url is defined
            cmd_out_clone, ec_clone = run_in_container(
                client=docker_client, 
                container=base_container, 
                cmd=git_cmd_list_clone, 
                workdir="/", 
                timeout=300, 
                env_vars=proxy_environment
            )
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=' '.join(shlex.quote(str(c)) for c in git_cmd_list_clone), 
                exit_code=ec_clone, 
                output=cmd_out_clone, 
                workdir="/", 
                context_msg="Git Clone"
            )
            # If clone fails (ec_clone !=0 and check=True in run_in_container), it would raise. If check=False, need to handle failure. Assume check=True for critical ops.

        git_ops_to_log = [
            (["git", "config", "--global", "--add", "safe.directory", workdir_repo], "/", True, 120, "Set safe directory"),
            (["git", "reset", "--hard"], workdir_repo, False, 60, "Git reset hard"), # check=False can hide issues
            (["git", "clean", "-fdx"], workdir_repo, False, 60, "Git clean fdx"), # check=False can hide issues
            # (["git", "fetch", "--all"], workdir_repo, True, 180, "Git fetch all"), 
            (["git", "checkout", base_commit], workdir_repo, True, 60, f"Git checkout {base_commit}")
        ]
        for git_cmd_list, git_workdir, git_check, git_timeout, git_msg in git_ops_to_log:
            cmd_out_git_op, ec_git_op = run_in_container(
                client=docker_client, 
                container=base_container, 
                cmd=git_cmd_list, 
                workdir=git_workdir, 
                check=git_check, 
                timeout=git_timeout, 
                env_vars=proxy_environment
            )
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=' '.join(shlex.quote(str(c)) for c in git_cmd_list), 
                exit_code=ec_git_op, 
                output=cmd_out_git_op, 
                workdir=git_workdir, 
                context_msg=git_msg
            )
            if git_check and ec_git_op != 0: # Redundant if run_in_container with check=True raises, but good for clarity
                raise RuntimeError(f"Git operation '{git_msg}' failed with exit code {ec_git_op}")

        # --- Execute TestSpec script lists ---
        # execute_script_list needs: script_list, workdir, current_env_name, fail_fast, skip_clone_target_path, script_list_name
        execute_script_list(
            script_list=test_spec.env_script_list, 
            workdir=workdir_repo, 
            current_env_name=env_name, 
            fail_fast=False, 
            script_list_name="EnvScriptList"
        )
        env_created = True
        execute_script_list(
            script_list=test_spec.repo_script_list, 
            workdir=workdir_repo, 
            current_env_name=env_name, 
            fail_fast=False, 
            skip_clone_target_path=WORKFLOW_REPO_PATH, 
            script_list_name="RepoScriptList"
        )
        
        # --- Environment State Check Post Repo Setup ---
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str="--- Environment State Check Post Repo Setup ---", 
            exit_code=0, 
            cmd_output_val="Starting simplified checks...", 
            workdir=workdir_repo, context_msg="ENV_STATE_CHECK_START"
        )
        py_ver_cmd = ["conda", "run", "-n", env_name, "python", "--version"]
        py_ver_out, py_ver_ec = run_in_container(
            client=docker_client, 
            container=base_container, 
            cmd=py_ver_cmd, 
            workdir=workdir_repo, 
            check=False, 
            env_vars=proxy_environment
        )
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str=' '.join(shlex.quote(str(c)) for c in py_ver_cmd), 
            exit_code=py_ver_ec, 
            output=py_ver_out, 
            workdir=workdir_repo, 
            env_name=env_name, 
            context_msg=f"Python Version in {env_name}"
        )
        conda_info_cmd = ["conda", "run", "-n", env_name, "conda", "info"]
        conda_info_out, conda_info_ec = run_in_container(
            client=docker_client, 
            container=base_container, 
            cmd=conda_info_cmd, 
            workdir=workdir_repo, 
            check=False, 
            env_vars=proxy_environment
        )
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str=' '.join(shlex.quote(str(c)) for c in conda_info_cmd), 
            exit_code=conda_info_ec, 
            output=conda_info_out, 
            workdir=workdir_repo, 
            env_name=env_name, 
            context_msg=f"Conda Info in {env_name}"
        )
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str="--- Environment State Check Post Repo Setup ---", 
            exit_code=0, 
            cmd_output_val="Simplified checks complete.", 
            workdir=workdir_repo, 
            context_msg="ENV_STATE_CHECK_END"
        )

        # --- Install SWE-ReX ---
        _install_swe_rex(
            docker_client=docker_client,
            container=base_container,
            local_swe_rex_repo_path=local_swe_rex_repo_path,
            workflow_repo_path=WORKFLOW_REPO_PATH,
            target_dir_name="SWE-ReX", # Consistent with previous logic
            conda_env_name=env_name,
            proxy_vars=proxy_environment,
            log_path=instance_command_log_path
        )

        # --- Commit container state to image ---
        committed_image_tag = _commit_container_to_image(
            container=base_container, # use base_container
            instance_id=instance_id,
            log_file_path=instance_command_log_path
        )
        # Note: committed_image_tag could be None if commit fails
        patch_content = instance['patch']

        # Timeout check before patch
        if time.time() - start_time > eval_timeout_seconds: 
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str="Timeout Check", 
                exit_code=0, 
                cmd_output_val="Timeout occurred before patch application", 
                context_msg="TIMEOUT_PRE_PATCH"
            )
            raise TimeoutError("Timeout occurred before patch application")

        # --- Apply Patch ---
        if patch_content: # Use patch_content
            # copy_str_to_container needs: client, container, content, path, log_path
            copy_str_to_container(
                client=docker_client, 
                container=base_container, 
                content=patch_content, 
                container_path=patch_path_container, 
                log_file_path_for_copy=instance_command_log_path
            )
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=f"Copy patch to {patch_path_container}", 
                exit_code=0, 
                cmd_output_val="Content not logged for patch", 
                context_msg="Patch Copied"
            ) # cmd_output_val changed
            
            patch_cmd_list = ["git", "apply", "--ignore-whitespace", patch_path_container]
            cmd_out_patch, patch_exit_code = run_in_container(
                client=docker_client, 
                container=base_container, 
                cmd=patch_cmd_list, 
                workdir=workdir_repo, 
                check=False, 
                timeout=60, 
                env_vars=proxy_environment
            )
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=' '.join(shlex.quote(str(c)) for c in patch_cmd_list), 
                exit_code=patch_exit_code, 
                output=cmd_out_patch, 
                workdir=workdir_repo, 
                context_msg="Apply Patch"
            )
            
            if patch_exit_code not in [0,1]: 
                 _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str="Patch Application", 
                    exit_code=patch_exit_code, 
                    cmd_output_val=f"Patch failed severely (exit code {patch_exit_code})",
                    workdir=workdir_repo, 
                    context_msg="PATCH_FAIL_SEVERE"
                )
                 raise RuntimeError(f"Model patch failed with exit code {patch_exit_code}. Output: {cmd_out_patch}")
            elif patch_exit_code == 1:
                 _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str="Patch Application", 
                    exit_code=1, 
                    cmd_output_val="Patch applied with conflicts/already applied (exit code 1)", 
                    workdir=workdir_repo, 
                    context_msg="PATCH_CONFLICTS"
                )
            else: # patch_exit_code == 0
                 _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str="Patch Application", 
                    exit_code=0, 
                    cmd_output_val="Patch applied successfully", 
                    workdir=workdir_repo, 
                    context_msg="PATCH_SUCCESS"
                )
            
            rm_cmd_list_patch_file = ["rm", patch_path_container]
            cmd_out_rm_patch, ec_rm_patch = run_in_container(
                client=docker_client, 
                container=base_container, 
                cmd=rm_cmd_list_patch_file, 
                timeout=30, 
                check=False
            )
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=' '.join(shlex.quote(str(c)) for c in rm_cmd_list_patch_file), 
                exit_code=ec_rm_patch, 
                output=cmd_out_rm_patch, 
                context_msg="Remove Patch File"
            )
        else:
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str="Patch Application", 
                exit_code=0, 
                cmd_output_val="No model patch provided.", 
                context_msg="NO_PATCH"
            )

        # Timeout check before eval
        if time.time() - start_time > eval_timeout_seconds: 
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str="Timeout Check", 
                exit_code=0, 
                cmd_output_val="Timeout occurred before evaluation script execution", 
                context_msg="TIMEOUT_PRE_EVAL"
            )
            raise TimeoutError("Timeout occurred before evaluation script execution")


        # --- Run Evaluation Scripts ---
        # find_test_command needs: eval_script_list (from test_spec)
        test_command_str, pre_commands, post_commands = find_test_command(test_spec.eval_script_list)
        
        execute_script_list(
            script_list=pre_commands, 
            workdir=workdir_repo, 
            current_env_name=env_name, 
            fail_fast=False, 
            script_list_name="PreTestCommands"
        )
        
        test_exit_code_final = -1 
        if test_command_str:
            # Calculate remaining time for the test command itself
            elapsed_for_test_cmd = time.time() - start_time
            remaining_for_test_cmd = eval_timeout_seconds - elapsed_for_test_cmd
            test_timeout_val = max(120, min(600, int(remaining_for_test_cmd - 60))) # Ensure int, add buffer

            if test_timeout_val <=0:
                _log_command_exec(
                    log_file_path=instance_command_log_path, 
                    cmd_str=test_command_str, 
                    exit_code=137, # Use 137 for timeout
                    output="Timeout: Not enough time remaining for test command.", 
                    workdir=workdir_repo, 
                    env_name=env_name, 
                    context_msg="Main Test Command TIMEOUT_PRE_EXEC"
                )
                raise TimeoutError("Not enough time remaining to execute main test command.")


            test_cmd_list_eval = ["conda", "run", "-n", env_name, "/bin/bash", "-e", "-c", test_command_str]
            cmd_out_test, test_exit_code_final = run_in_container(
                client=docker_client, 
                container=base_container, 
                cmd=test_cmd_list_eval, 
                workdir=workdir_repo, 
                check=False, 
                timeout=test_timeout_val, 
                env_vars=proxy_environment
            )
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=test_command_str, 
                exit_code=test_exit_code_final, 
                output=cmd_out_test, 
                workdir=workdir_repo, 
                env_name=env_name, 
                context_msg="Main Test Command"
            )
            
            if test_exit_code_final == 0:
                overall_result = 1.0
            else:
                overall_result = 0.0 # Any non-zero exit code means failure
        else:
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str="find_test_command", 
                exit_code=0, 
                cmd_output_val="No test command identified in eval_script_list. Evaluation considered failed.", 
                context_msg="Test Identification"
            )
            overall_result = 0.0 # If no test command, assume failure or incomplete setup

        execute_script_list(
            script_list=post_commands, 
            workdir=workdir_repo, 
            current_env_name=env_name, 
            fail_fast=False, 
            script_list_name="PostTestCommands"
        )

    except TimeoutError as e_timeout:
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str="Overall Process", 
            exit_code=137, 
            output=f"Timeout: {e_timeout}", 
            context_msg="INSTANCE TIMEOUT"
        )
        overall_result = 0.0
    except Exception as e_main:
        # Try to get a more specific exit code if it's a RuntimeError from run_in_container
        # This is complex as the original exception might be wrapped.
        # For now, a generic error code for overall process failure.
        final_ec_for_log = -97
        if isinstance(e_main, RuntimeError) and hasattr(e_main, 'args') and e_main.args:
            err_msg_str = str(e_main.args[0])
            if "exit code" in err_msg_str: # from our run_in_container or execute_script_list
                 # Attempt to parse out the exit code if it's from a command failure
                try:
                    parts = err_msg_str.split("exit code ")
                    if len(parts) > 1:
                        code_str = parts[1].split()[0]
                        final_ec_for_log = int(code_str)
                except:
                    pass # Keep -97 if parsing fails
        
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str="Overall Process", 
            exit_code=final_ec_for_log, 
            output=f"Error: {e_main}\n{traceback.format_exc()}", 
            context_msg="INSTANCE ERROR"
        )
        overall_result = 0.0
    finally:
        cleanup_timeout_val = max(30, min(120, int(eval_timeout_seconds - (time.time() - start_time)))) # Ensure int

        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str="Cleanup Phase", 
            exit_code=0, 
            cmd_output_val="Starting cleanup actions...", 
            context_msg="CLEANUP_START"
        )
        
        # Git reset/clean in WORKFLOW_REPO_PATH
        if 'workdir_repo' in locals() and workdir_repo: # Check if workdir_repo was defined
            git_reset_cmd_cleanup = ["git", "reset", "--hard", "HEAD"]
            # Use a fraction of remaining cleanup_timeout_val
            cmd_out_reset_clean, ec_reset_clean = run_in_container(
                client=docker_client, 
                container=base_container, 
                cmd=git_reset_cmd_cleanup, 
                workdir=workdir_repo, 
                check=False, 
                timeout=max(15, cleanup_timeout_val // 2), 
                env_vars=proxy_environment
            )
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=' '.join(shlex.quote(str(c)) for c in git_reset_cmd_cleanup),
                exit_code=ec_reset_clean, 
                output=cmd_out_reset_clean, 
                workdir=workdir_repo, 
                context_msg="Git Reset HEAD Cleanup"
            )
            
            git_clean_cmd_cleanup = ["git", "clean", "-fdx"]
            cmd_out_clean_fdx, ec_clean_fdx = run_in_container(
                client=docker_client, 
                container=base_container, 
                cmd=git_clean_cmd_cleanup, 
                workdir=workdir_repo, 
                check=False, 
                timeout=max(15, cleanup_timeout_val // 2), 
                env_vars=proxy_environment
            )
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=' '.join(shlex.quote(str(c)) for c in git_clean_cmd_cleanup), 
                exit_code=ec_clean_fdx, 
                output=cmd_out_clean_fdx, 
                workdir=workdir_repo, 
                context_msg="Git Clean Cleanup"
            )

        # Remove Conda environment if created
        if env_created: # Check if env_created was set to True
            conda_remove_cmd_cleanup = ["conda", "env", "remove", "-n", env_name, "-y"]
            cmd_out_rm_env_clean, ec_rm_env_clean = run_in_container(
                client=docker_client, 
                container=base_container, 
                cmd=conda_remove_cmd_cleanup, 
                check=False, 
                timeout=max(30,cleanup_timeout_val), 
                env_vars=proxy_environment
            ) # Give full remaining for this
            _log_command_exec(
                log_file_path=instance_command_log_path, 
                cmd_str=' '.join(shlex.quote(str(c)) for c in conda_remove_cmd_cleanup), 
                exit_code=ec_rm_env_clean, 
                output=cmd_out_rm_env_clean, 
                context_msg=f"Remove Conda Env {env_name} Cleanup"
            )
        
        _log_command_exec(
            log_file_path=instance_command_log_path, 
            cmd_str="Instance Processing Complete", 
            exit_code=0, 
            cmd_output_val=f"Final Result: {overall_result}, Committed Image: {committed_image_tag or 'None'}", 
            context_msg="INSTANCE_END"
        )

    return committed_image_tag, overall_result 
