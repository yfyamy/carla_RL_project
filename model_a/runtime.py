"""Launch and clean up an isolated CARLA server using Studio's tested launcher."""

from contextlib import contextmanager
import socket
import subprocess
from time import monotonic, sleep

import carla
from server_launch import launch_server, server_executable, server_exit_message

from . import WORKSPACE


@contextmanager
def server(port, town, renderer, quality, folder):
    simulator = WORKSPACE / "WindowsNoEditor"
    binary = server_executable(simulator)
    for candidate in range(port, port + 4):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", candidate))
    stdout = folder / f"server_{port}_stdout.log"
    log = folder / f"server_{port}.log"
    command = [str(binary), f"/Game/Carla/Maps/{town}", f"-{renderer}", f"-quality-level={quality}",
               f"-carla-port={port}", f"-abslog={log.resolve()}"]
    with stdout.open("wb") as output:
        process = launch_server(command, cwd=simulator, stdout=output, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            print(f"CARLA worker {process.pid} starting on {port}", flush=True)
            deadline = monotonic() + 100
            last_error = None
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(server_exit_message(f"CARLA worker {port}", process.returncode))
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.3):
                        pass
                    client = carla.Client("127.0.0.1", port, 2)
                    client.set_timeout(5.)
                    if client.get_world().get_snapshot().frame > 0:
                        break
                except (OSError, RuntimeError) as error:
                    last_error = error
                sleep(.3)
            else:
                raise TimeoutError(f"CARLA port {port} never became ready. Last error {last_error!r}. Logs at {folder}")
            client.set_timeout(25.)
            active = client.get_world().get_map().name.rsplit("/", 1)[-1]
            if active != town:
                client.load_world(town)
                active = client.get_world().get_map().name.rsplit("/", 1)[-1]
                if active != town:
                    raise RuntimeError(f"Expected {town}, CARLA loaded {active}")
            print(f"CARLA {client.get_server_version()} ready on {port} in {active}", flush=True)
            yield client, process.pid
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=15)
