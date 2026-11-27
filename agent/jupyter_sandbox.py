import queue
import re
import time
from jupyter_client import KernelManager


class JupyterSandbox:
    def __init__(self, timeout=6000, kernel_name="ir"):
        self.kernel_name = kernel_name
        self.timeout = timeout
        self.km = None
        self.kc = None

    def __enter__(self):
        self.start_session()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_session()

    def _get_kernel_process(self, kernel_manager):
        if hasattr(kernel_manager, "kernel") and kernel_manager.kernel:
            return kernel_manager.kernel
        if hasattr(kernel_manager, "provisioner") and kernel_manager.provisioner:
            if hasattr(kernel_manager.provisioner, "process"):
                return kernel_manager.provisioner.process
        return None

    def start_session(self):
        print(f"Starting Jupyter kernel '{self.kernel_name}'...")
        self.km = KernelManager(kernel_name=self.kernel_name)

        try:
            self.km.start_kernel()
        except Exception as e:
            raise Exception(f"Failed to launch kernel process: {e}")

        time.sleep(1)

        process = self._get_kernel_process(self.km)

        if process and process.poll() is not None:
            error_log = "Could not read stderr."
            if process.stderr:
                try:
                    error_log = process.stderr.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
            print("Kernel process died immediately!")
            print("=" * 20 + " KERNEL STDERR " + "=" * 20)
            print(error_log)
            print("=" * 50)
            self.close_session()
            raise RuntimeError(f"Kernel died on startup. Log: {error_log[:200]}...")

        self.kc = self.km.client()
        self.kc.start_channels()

        try:
            self.kc.wait_for_ready(timeout=60)
            print("Local kernel ready.")
        except RuntimeError:
            if process and process.poll() is not None:
                error_log = "Unknown error"
                if process.stderr:
                    error_log = process.stderr.read().decode("utf-8", errors="replace")
                print("Kernel died while waiting for readiness!")
                print("=" * 20 + " KERNEL STDERR " + "=" * 20)
                print(error_log)
                print("=" * 50)

            self.close_session()
            raise Exception("Failed to start local kernel: Timeout (Kernel might have crashed).")

    def execute_code(self, code):
        if not self.kc:
            raise Exception("No active session.")

        msg_id = self.kc.execute(code)
        outputs = []
        images = []

        while True:
            try:
                msg = self.kc.get_iopub_msg(timeout=self.timeout)
            except queue.Empty:
                print(f"[Sandbox Warning] Local kernel timed out after {self.timeout}s.")
                self.restart_session()
                raise TimeoutError(
                    "Local kernel execution timed out and shut down.\n[Sandbox] Kernel restarted."
                )

            if msg["parent_header"].get("msg_id") != msg_id:
                continue

            msg_type = msg["msg_type"]
            content = msg["content"]

            if msg_type == "stream":
                outputs.append(content["text"])
            elif msg_type in ("execute_result", "display_data"):
                data = content["data"]
                if "text/plain" in data:
                    outputs.append(data["text/plain"])
                if "image/png" in data:
                    images.append(data["image/png"])
                    outputs.append("\n[Graphics: Image captured]")
            elif msg_type == "error":
                traceback_list = content.get("traceback", [])
                traceback_str = "\n".join(traceback_list)
                ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
                clean_traceback = ansi_escape.sub("", traceback_str)
                error_msg = f"{content['ename']}: {content['evalue']}\nTraceback:\n{clean_traceback}"
                outputs.append(f"[Error] {error_msg}")
            elif msg_type == "status":
                if content["execution_state"] == "idle":
                    break

        return "".join(outputs), images

    def close_session(self):
        if self.kc:
            try:
                self.kc.stop_channels()
            except Exception:
                pass
            self.kc = None

        if self.km:
            try:
                self.km.shutdown_kernel(now=True)
                print("Local kernel shut down.")
            except Exception as e:
                print(f"Error shutting down kernel: {e}")
            self.km = None

    def restart_session(self):
        print("[Sandbox] Restarting kernel...")
        self.close_session()
        try:
            self.start_session()
            print("[Sandbox] Kernel restarted.")
        except Exception as e:
            print(f"[Sandbox] Kernel restart failed: {e}")
            raise
