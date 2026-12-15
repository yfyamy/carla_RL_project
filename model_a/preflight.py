"""Small live diagnostic for the simulator executable and RGB stream."""

from pathlib import Path
from queue import Empty, Queue
import sys
from time import perf_counter

from .runtime import server


def main():
    folder = Path(sys.argv[1]).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 28130
    with server(port, "Town01_Opt", "dx12", "Epic", folder) as (client, _):
        world = client.get_world()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = .05
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
        for key, value in dict(image_size_x=160, image_size_y=96, sensor_tick=.2, fov=90).items():
            blueprint.set_attribute(key, str(value))
        camera = world.spawn_actor(blueprint, world.get_map().get_spawn_points()[0])
        queue = Queue()
        try:
            camera.listen(queue.put)
            images = []
            for _ in range(24):
                frame = world.tick(10)
                batch = [queue.get_nowait() for _ in range(queue.qsize())]
                images.extend(batch)
                print("world", frame, "RGB", [image.frame for image in batch], flush=True)
                recent = [image.frame for image in images[-3:]]
                if len(recent) == 3 and recent[2] - recent[1] == recent[1] - recent[0] == 4:
                    if frame > recent[2] and (frame - recent[2]) % 4 == 0:
                        started = perf_counter()
                        try:
                            sample = queue.get(timeout=1.5)
                        except Empty:
                            print("Exact-frame probe timed out on", frame, flush=True)
                        else:
                            print("Exact-frame probe", frame, sample.frame, perf_counter() - started, flush=True)
                            images.append(sample)
            image = images[-1] if images else queue.get(timeout=2)
            print("RGB capture verified", image.frame, image.width, image.height, flush=True)
        finally:
            camera.stop()
            camera.destroy()


if __name__ == "__main__":
    main()
